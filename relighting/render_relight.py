"""Pictures, a video and the web viewer's data from a train_relight.py run.

    python render_relight.py runs/seedling_relight -baked ../experiments/gaussian_splatting/seedling.ply

Writes to <run>/views/: before_after.jpg (photo, baked splat, unlit, re-lit with the estimated
light), lamps.jpg (one row per lamp), lamp_orbit.mp4 (specimen still, lamp circling, then the
specimen turning under a fixed lamp), light.jpg (the estimated light), relight.bin (web viewer), splat_unlit.ply (albedo only).
"""
import argparse
import json
import math
import os
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from relight_core import lamp, load_model, load_ply, shade, to_srgb, trim_rim
import turntable as tt                                          # from ../gaussian_splatting
from render_views import label, raster_fn, to_u8
from splat_core import Gaussians, project, rot_y
from train_relight import export_unlit

LAMPS = [("front", [(0, 25, 2.2, (1, 1, 1))]),
         ("left", [(-80, 20, 3.0, (1, 1, 1))]),
         ("right", [(80, 20, 3.0, (1, 1, 1))]),
         ("above", [(0, 85, 3.5, (1, 1, 1))]),
         ("behind", [(180, 25, 5.0, (1, 1, 1))]),
         ("warm left + blue right", [(-75, 20, 2.6, (1.0, 0.62, 0.3)), (100, 10, 2.6, (0.25, 0.45, 1.0))])]


class Renderer:
    def __init__(self, run, scale, trim=True):
        self.g, self.light, self.rig, self.ck = load_model(run)
        if trim:
            print("outline splats removed:", trim_rim(self.g, self.ck["solid"]))
        self.dirs, self.scale, self.R = self.light.dirs, scale, raster_fn()

    @torch.no_grad()
    def __call__(self, spin, elev=0.0, mode="unlit", light_cam=None, bg=(1, 1, 1), g=None):
        """mode: unlit | scan (estimated light, fixed to the rig) | lamp (light_cam, fixed to the
        camera's side of the turntable) | baked (g is a plain splat)."""
        rig, g = self.rig, g or self.g
        H, W = round(rig.H * self.scale), round(rig.W * self.scale)
        th = torch.tensor(math.radians(spin))
        Wm, t, fx, fy, cx, cy, ctr = rig.view(th, torch.tensor(math.radians(elev)), self.scale)
        m2d, conic, rad, z, rgb, op, valid = project(g, Wm, t, fx, fy, cx, cy, ctr)
        gloss = self.light.log_gloss.exp().clamp(4, 60)
        if mode == "unlit":
            rgb = to_srgb(g.albedo())
        elif mode == "scan":
            rgb = to_srgb(shade(g, self.light.in_object_frame(rig.view(th)[0]), self.dirs, ctr, gloss))
        elif mode == "lamp":
            rgb = to_srgb(shade(g, light_cam(self.dirs @ rot_y(th).T), self.dirs, ctr, gloss))
        bg = torch.tensor(bg, dtype=torch.float32) if not torch.is_tensor(bg) else bg
        img, _, _ = self.R(m2d, conic, rad, z, rgb, op, valid, H, W, bg)
        return img.clamp(0, 1)


def lamps(spec, ambient=0.12):
    return lambda d: sum(lamp(d, az, el, p, c) for az, el, p, c in spec) + ambient


def montage(rows, path):
    a = np.vstack([np.hstack([np.asarray(im) for im in r]) for r in rows])
    Image.fromarray(a).save(path, quality=90)


def light_picture(light, path, h=180):
    """Latitude-longitude map of the estimated light; the middle is the camera's own position."""
    w = 2 * h
    v, u = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    th, ph = v * np.pi, (u - 0.5) * 2 * np.pi
    d = np.stack([np.sin(th) * np.sin(ph), -np.cos(th), -np.sin(th) * np.cos(ph)], -1).reshape(-1, 3)
    k = torch.exp(40 * (torch.tensor(d, dtype=torch.float32) @ light.dirs.T - 1))
    e = (k / k.sum(1, keepdim=True)) @ light.radiance().detach()
    im = Image.fromarray((to_srgb(e / e.max()).view(h, w, 3).numpy() * 255).astype(np.uint8)).resize((3 * w, 3 * h))
    label(im, "estimated light, seen from the specimen (middle = towards the camera)").save(path, quality=90)


def export_web(R, path):
    """Little-endian: uint32 header length, JSON header, then the arrays in header order."""
    g, light, rig = R.g, R.light, R.rig
    n = g.n
    u8 = lambda x: (x.clamp(0, 1) * 255 + 0.5).to(torch.uint8).numpy()
    cov = g.covariances().detach()
    order = [("pos", g.means.detach().numpy().astype("<f4")),
             ("cov", torch.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2],
                                  cov[:, 2, 2]], 1).numpy().astype("<f4")),
             ("normal", F.normalize(g.normal.detach(), dim=1).numpy().astype("<f4")),
             ("albedo", u8(to_srgb(g.albedo().detach()))),
             ("opacity", u8(torch.sigmoid(g.opacity_logit.detach()))),
             ("spec", u8(torch.sigmoid(g.spec_logit.detach()))),
             ("trans", u8(torch.sigmoid(g.trans_logit.detach()))),
             ("vis", u8(g.vis))]
    head = dict(n=n, m=light.dirs.shape[0], dirs=light.dirs.flatten().tolist(),
                light=light.radiance().detach().flatten().tolist(),
                gloss=light.log_gloss.exp().clamp(4, 60).item(), tilt=rig.tilt.item(), elev=rig.elev.item(),
                f_over_h=rig.f / rig.H, dist=rig.D,
                arrays=[[k, str(v.dtype), int(v.size)] for k, v in order])
    h = json.dumps(head).encode()
    h += b" " * (-(len(h) + 4) % 4)
    with open(path, "wb") as f:
        f.write(np.uint32(len(h)).tobytes() + h)
        for _, v in order:
            f.write(v.tobytes())


def baked_splat(path):
    d = load_ply(path)
    g = Gaussians(d["means"], d["rgb"], sh_degree=3)
    for n in ("log_scales", "quats", "opacity_logit"):
        getattr(g, n).data.copy_(d[n])
    g.sh_rest.data.copy_(d["sh_rest"])
    g.active_sh = 3
    return g


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("-baked", default=None, help="plain splat .ply of the same scan, for before_after.jpg")
    p.add_argument("--scale", type=float, default=1.5)
    p.add_argument("--spins", type=float, nargs="+", default=[20, 80, 140, 200, 260, 320])
    p.add_argument("--no_video", action="store_true")
    a = p.parse_args()
    R = Renderer(a.run, a.scale)
    out = os.path.join(a.run, "views")
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(a.run, "meta.json")))
    light_picture(R.light, os.path.join(out, "light.jpg"))
    export_web(R, os.path.join(out, "relight.bin"))
    export_unlit(R.g, os.path.join(out, "splat_unlit.ply"))
    pic = lambda im, txt: label(Image.fromarray(to_u8(im)), txt)

    files = tt.list_frames(meta["folder"])
    files = files[::-1] if meta["reverse"] else files
    step = 360 / meta["per_turn_refined"]
    size = (round(R.rig.W * a.scale), round(R.rig.H * a.scale))
    rows = [[label(Image.open(files[round(s / step)]).convert("RGB").resize(size, Image.LANCZOS), f"photo, spin {s:.0f}") for s in a.spins]]
    if a.baked:
        old = baked_splat(a.baked)
        rows.append([pic(R(s, mode="baked", g=old), "before: light baked in") for s in a.spins])
    rows.append([pic(R(s, mode="unlit"), "light removed") for s in a.spins])
    rows.append([pic(R(s, mode="scan"), "re-lit with estimated light") for s in a.spins])
    montage(rows, os.path.join(out, "before_after.jpg"))

    bg = (0.09, 0.10, 0.11)
    montage([[pic(R(s, 0, "lamp", lamps(spec), bg), name) for s in a.spins] for name, spec in LAMPS],
            os.path.join(out, "lamps.jpg"))
    if a.no_video:
        return
    W, H = size[0] // 2 * 2, size[1] // 2 * 2
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * W}x{H}",
                           "-r", "24", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", os.path.join(out, "lamp_orbit.mp4")],
                          stdin=subprocess.PIPE)
    T = 120
    for i in range(2 * T):
        q = i % T / T * 360
        if i < T:                                    # lamp circles a still specimen, both faces
            f = [R(s, 10, "lamp", lamps([(q, 25, 3.0, (1, 1, 1))]), bg) for s in (80, 260)]
        else:                                        # specimen turns: light removed | fixed lamp
            f = [R(80 + q, 10, "unlit", bg=bg), R(80 + q, 10, "lamp", lamps([(-60, 30, 3.0, (1, 1, 1))]), bg)]
        ff.stdin.write(np.hstack([to_u8(x)[:H, :W] for x in f]).tobytes())
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
