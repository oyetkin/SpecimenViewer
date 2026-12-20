"""Render new viewpoints from a trained turntable splat.

    python render_views.py runs/purple_flower                     # angle grid + orbit video
    python render_views.py runs/led --elevations -20 0 20 35 --azimuths 0 45 90 135 --bg white

Outputs in <run>/views/: grid.jpg (rows = camera elevation, columns = spin angle),
one PNG per view, orbit.mp4 (camera circles the specimen while bobbing up and down) and
compare.jpg (real frames next to renders from the same angle, plus in-between angles).
"""
import argparse
import math
import os
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from splat_core import Gaussians, project, rasterize
import turntable as tt


def load(run):
    ck = torch.load(os.path.join(run, "model.pt"), map_location="cpu", weights_only=False)
    sd = ck["gaussians"]
    n = sd["means"].shape[0]
    g = Gaussians(torch.zeros(n, 3), torch.zeros(n, 3), sh_degree=ck["sh_degree"])
    g.load_state_dict(sd)
    g.active_sh = ck["active_sh"]
    rig = tt.TurntableRig(**ck["rig_args"])
    rig.load_state_dict(ck["rig"])
    return g, rig, ck


def raster_fn():
    try:
        from splat_core import _ext, rasterize_cpu
        _ext()
        return rasterize_cpu
    except Exception:
        return rasterize


@torch.no_grad()
def render(g, rig, theta_deg, elev_deg, scale, bg, R=None):
    R = R or raster_fn()
    H, W = round(rig.H * scale), round(rig.W * scale)
    Wm, t, fx, fy, cx, cy, ctr = rig.view(torch.tensor(math.radians(theta_deg)), torch.tensor(math.radians(elev_deg)), scale)
    m2d, conic, rad, z, rgb, op, valid = project(g, Wm, t, fx, fy, cx, cy, ctr)
    if not torch.is_tensor(bg):
        bg = torch.tensor(bg, dtype=torch.float32)
    img, acc, _ = R(m2d, conic, rad, z, rgb, op, valid, H, W, bg)
    return img.clamp(0, 1), acc


def to_u8(img):
    return (img.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 16], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--elevations", type=float, nargs="+", default=[-15, 0, 15, 30])
    p.add_argument("--azimuths", type=float, nargs="+", default=[0, 60, 120, 180, 240, 300])
    p.add_argument("--scale", type=float, default=2.0, help="relative to the training resolution")
    p.add_argument("--bg", default="white", help="white | black | gray")
    p.add_argument("--orbit_frames", type=int, default=144)
    p.add_argument("--orbit_bob", type=float, default=20.0, help="elevation swing of the orbit, degrees")
    p.add_argument("--frames", default=None, help="scan folder, for compare.jpg (default: from meta.json)")
    a = p.parse_args()

    g, rig, ck = load(a.run)
    out = os.path.join(a.run, "views")
    os.makedirs(out, exist_ok=True)
    bg = {"white": [1.0, 1.0, 1.0], "black": [0.0, 0.0, 0.0], "gray": [0.5, 0.5, 0.5]}[a.bg]
    R = raster_fn()

    # 1) grid of elevations x spin angles
    tiles = []
    for e in a.elevations:
        row = []
        for az in a.azimuths:
            img, _ = render(g, rig, az, e, a.scale, bg, R)
            im = Image.fromarray(to_u8(img))
            im.save(os.path.join(out, f"view_e{e:+03.0f}_a{az:03.0f}.png"))
            row.append(label(im, f"elev {e:+.0f}  spin {az:.0f}"))
        tiles.append(row)
    tw, th = tiles[0][0].size
    grid = Image.new("RGB", (tw * len(a.azimuths), th * len(a.elevations)), (255, 255, 255))
    for r, row in enumerate(tiles):
        for c, im in enumerate(row):
            grid.paste(im, (c * tw, r * th))
    grid.save(os.path.join(out, "grid.jpg"), quality=90)

    # 2) real frames vs renders at the same spin angle, and a render half a step in between
    import json
    meta = json.load(open(os.path.join(a.run, "meta.json")))
    folder = a.frames or meta["folder"]
    if os.path.isdir(folder):
        files = tt.list_frames(folder)
        if meta.get("reverse"):
            files = files[::-1]
        step = math.degrees(math.exp(rig.log_step.item()))
        bgscan = (ck["bg0"] + F.interpolate(ck["bg_global"], size=ck["bg0"].shape[1:], mode="bilinear",
                                            align_corners=False)[0]).clamp(0, 1)
        bgscan = F.interpolate(bgscan[None], scale_factor=a.scale, mode="bilinear", align_corners=False)[0]
        cols = []
        ho = meta.get("holdout", 8) or 8
        n4 = len(files) // 4
        for k in [ho // 2 + ho * round(q * n4 / ho) for q in range(4)]:    # frames held out of training
            real = Image.open(files[k]).convert("RGB").resize((tw, th), Image.BOX)
            ren, _ = render(g, rig, k * step, 0, a.scale, bgscan, R)
            mid, _ = render(g, rig, (k + 0.5) * step + 7.5, 0, a.scale, bgscan, R)
            cols.append([label(real, f"held-out photo {k + 1}"), label(Image.fromarray(to_u8(ren)), "splat, same angle"),
                         label(Image.fromarray(to_u8(mid)), "splat, +7.5 deg")])
        cmp_ = Image.new("RGB", (tw * len(cols), th * 3))
        for c, col in enumerate(cols):
            for r, im in enumerate(col):
                cmp_.paste(im, (c * tw, r * th))
        cmp_.save(os.path.join(out, "compare.jpg"), quality=90)

    # 3) orbit video
    if a.orbit_frames:
        fd = os.path.join(out, "orbit_frames")
        os.makedirs(fd, exist_ok=True)
        for i in range(a.orbit_frames):
            u = i / a.orbit_frames
            img, _ = render(g, rig, 360 * u, a.orbit_bob * math.sin(2 * math.pi * u), a.scale, bg, R)
            Image.fromarray(to_u8(img)).save(os.path.join(fd, f"{i:04d}.png"))
        mp4 = os.path.join(out, "orbit.mp4")
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(fd, "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", mp4], check=True)
            for f in os.listdir(fd):
                os.remove(os.path.join(fd, f))
            os.rmdir(fd)
        except Exception as e:
            print("ffmpeg failed, PNG frames kept in", fd, e)
    print("wrote", out)


if __name__ == "__main__":
    main()
