"""Free-viewpoint renders of a trained SDF: views the turntable never photographed.

    python render_sdf.py runs/purple_flower [--frames 120] [--stride 2]

Writes views/grid.jpg (rows: camera elevation, columns: spin angle; colour and shaded geometry),
views/orbit.mp4 (spin with rising and
falling camera)."""
import argparse
import math
import os
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw

import sdf_core as sc
import turntable as tt
from sdf_core import ray_box  # noqa: F401  (re-export for notebooks)


def load(run):
    ck = torch.load(os.path.join(run, "model.pt"), weights_only=False)
    st = ck["state"]
    model = sc.SDFGrid(st["sdf"][0, 0].numpy(), ck["bmin"], ck["bmax"])
    model.feat = torch.nn.Parameter(st["feat"])
    model.load_state_dict(st)
    model.eval()
    rig = tt.TurntableRig(ck["H"], ck["W"], ck["N"], ck["per_turn"], ck["fov"])
    rig.load_state_dict(ck["rig"])
    return model, rig, ck


def orbit_rays(rig, theta, elev, center, H, W, dist_scale=1.0, stride=1):
    """Camera orbiting the specimen centre: spin theta about the turntable axis, then raise the
    camera by elev (radians) above the photographed height. Same lens as the scan."""
    th = torch.as_tensor(theta, dtype=torch.float32)
    e = rig.elev.detach() + torch.as_tensor(elev, dtype=torch.float32)
    Wm = tt.rot_z(rig.tilt.detach()) @ tt.rot_x(e) @ tt.rot_y(th)
    D = rig.D * dist_scale
    f = rig.f
    c = torch.as_tensor(center, dtype=torch.float32)
    ys, xs = torch.meshgrid(torch.arange(0, H, stride), torch.arange(0, W, stride), indexing="ij")
    ys, xs = ys.reshape(-1).float(), xs.reshape(-1).float()
    dc = torch.stack([(xs + 0.5 - W / 2) / f, (ys + 0.5 - H / 2) / f, torch.ones_like(xs)], -1)
    d = dc @ Wm
    d = d / d.norm(dim=-1, keepdim=True)
    o = (c - Wm.T @ torch.tensor([0.0, 0.0, D])).expand_as(d)
    return o, d, (len(range(0, H, stride)), len(range(0, W, stride)))


@torch.no_grad()
def render(model, o, d, hw, samples, bg=(1.0, 1.0, 1.0), mode="rgb", chunk=8192):
    out = []
    for i in range(0, len(o), chunk):
        rgb, acc, depth, nrm = model.render(o[i:i + chunk], d[i:i + chunk], samples, jitter=False)
        if mode == "shade":
            n = nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-6)
            # light from the camera, raised a little (world y points down)
            light = -d[i:i + chunk] + torch.tensor([0.0, -0.6, 0.0])
            light = light / light.norm(dim=-1, keepdim=True)
            lam = (n * light).sum(-1).clamp(min=0) * 0.8 + 0.2
            rgb = lam[:, None] * torch.tensor([0.82, 0.80, 0.76]) * acc[:, None]
        out.append(rgb + (1 - acc[:, None]) * torch.tensor(bg))
    return (torch.cat(out).view(*hw, 3).clamp(0, 1) * 255).byte().numpy()


def specimen_centre(model):
    """Middle of the solid's vertical extent, on the turntable axis."""
    sd = model.sdf.data[0, 0]
    rows = ((sd < 0).sum((0, 2)) > 0).nonzero()
    v = model.voxel()
    y0 = float(model.bmin[1] + rows.min() * v[1])
    y1 = float(model.bmin[1] + rows.max() * v[1])
    return torch.tensor([0.0, 0.5 * (y0 + y1), 0.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--stride", type=int, default=2, help="render at 1/stride of the photo size")
    ap.add_argument("--frames", type=int, default=120, help="orbit video length")
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--crop", type=float, nargs=2, default=None, metavar=("RADIUS", "FLOOR_Y"),
                    help="cut the mount to a cylinder and floor (rig units; default: automatic)")
    ap.add_argument("--no_crop", action="store_true")
    ap.add_argument("--zoom", type=float, default=0.85, help="<1 moves the camera closer")
    a = ap.parse_args()
    model, rig, ck = load(a.run)
    H, W = ck["H"], ck["W"]
    S = a.samples or ck["samples"]
    out = os.path.join(a.run, "views")
    os.makedirs(out, exist_ok=True)
    print("removed", model.remove_floaters(), "floating pieces")
    crop = None if a.no_crop else (tuple(a.crop) if a.crop else model.auto_crop())
    if crop:
        model.bake_crop(*crop)
        print(f"crop: radius {crop[0]:.3f}, floor y {crop[1]:.3f}  (--crop R Y to change, --no_crop for none)")
    e0 = math.sin(float(rig.elev.detach()))
    model.view_band = (e0 - 0.05, e0 + 0.05)
    c = specimen_centre(model)
    print("centre", c.numpy())
    bg = (0.93, 0.93, 0.93)

    # grid of new viewpoints
    elevs = [-30, 0, 30, 60, 85]
    spins = [0, 60, 120, 180, 240, 300]
    tiles = []
    for e in elevs:
        row = []
        for s in spins:
            o, d, hw = orbit_rays(rig, math.radians(s), math.radians(e), c, H, W, a.zoom, a.stride)
            row.append((render(model, o, d, hw, S, bg), render(model, o, d, hw, S, bg, mode="shade")))
        tiles.append(row)
        print("elevation", e, "done", flush=True)
    h, w = tiles[0][0][0].shape[:2]
    for name, j in (("grid.jpg", 0), ("grid_shaded.jpg", 1)):
        im = Image.new("RGB", (w * len(spins) + 70, h * len(elevs)), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        for r, row in enumerate(tiles):
            dr.text((6, r * h + h // 2), f"{elevs[r]:+d} deg", fill=(0, 0, 0))
            for col, t in enumerate(row):
                im.paste(Image.fromarray(t[j]), (70 + col * w, r * h))
        im.save(os.path.join(out, name), quality=90)

    # orbit video: one turn, camera bobbing between -20 and +50 degrees
    tmp = os.path.join(out, "_frames")
    os.makedirs(tmp, exist_ok=True)
    for i in range(a.frames):
        u = i / a.frames
        e = 15 + 35 * math.sin(2 * math.pi * u)
        o, d, hw = orbit_rays(rig, 2 * math.pi * u, math.radians(e), c, H, W, a.zoom, a.stride)
        Image.fromarray(render(model, o, d, hw, S, bg)).save(os.path.join(tmp, f"{i:04d}.jpg"), quality=93)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(tmp, "%04d.jpg"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(out, "orbit.mp4")], check=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print("wrote", out)


if __name__ == "__main__":
    main()
