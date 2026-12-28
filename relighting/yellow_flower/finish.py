"""From the trained splat to pictures, the web viewer's data and a plain .ply.

    python finish.py            # after train_yellow.py; a few minutes

For every splat 128 directions are tried with a bundle of rays each: how much of a lamp there reaches the splat.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from train_yellow import HERE, UNIT, WORK, Flower, Rays, load_scene, orbit, pick_rasterizer, project, quat_z, to_linear, to_srgb, frame_quat
from relight_core import C0, C1, lamp, sphere_dirs
from splat_core import save_ply
from scene import B

SITE = os.path.join(HERE, "../../experiments/gaussian_splatting")
IMG = os.path.join(HERE, "images")
TINT = torch.tensor([1.0, 0.72, 0.30])                          # what a petal does to light on its way through
TRANS = torch.tensor([0.55, 0.45, 0.12, 0.6])                   # petals, florets, green parts, down
BOUNCE = 0.6
FILL = [1.0, 0.87, 0.7]                                           # light from all sides is warm among petals: keeps their shade from going olive
DARK = (0.09, 0.10, 0.11)


def load():
    q = torch.load(os.path.join(WORK, "model.pt"), weights_only=False)
    S = load_scene()
    h = S["hairs"]                                              # the white down: one needle a hair
    rng = np.random.default_rng(0)
    h = h[rng.permutation(len(h))[:2600]]
    d = h[:, 2] - h[:, 0]
    long = np.linalg.norm(d, axis=1)
    side = np.cross(d, rng.normal(size=d.shape)); side /= np.linalg.norm(side, axis=1, keepdims=True)
    n = len(h)
    out = h.mean(1) * [1, 0, 1] / (np.linalg.norm(h.mean(1) * [1, 0, 1], axis=1, keepdims=True) + 1e-6)
    side = np.where((side * out).sum(1, keepdims=True) < 0, -side, side)
    grey = torch.tensor([0.88, 0.89, 0.82]).repeat(n, 1)
    add = dict(means=torch.tensor(h.mean(1)), quats=torch.tensor(frame_quat(side, d)), top=grey, low=grey.clone(),
               log_scales=torch.tensor(np.log(np.c_[np.full(n, 0.010 / UNIT), long * 0.33, np.full(n, 0.010 / UNIT)]), dtype=torch.float32),
               opacity_logit=torch.full((n, 1), -0.4), kind=torch.full((n,), 3))
    q = {k: torch.cat([v, add[k].to(v.dtype)]) for k, v in q.items()}
    g = Flower(q["means"], torch.zeros_like(q["means"]), sh_degree=0)
    for k in Flower.NAMES:
        setattr(g, k, torch.nn.Parameter(q[k], requires_grad=False))
    g.kind, g.normal = q["kind"], quat_z(q["quats"]).detach()
    g.trans = TRANS[g.kind][:, None]
    return g, S


def reach(rays, p, n, sheet, dirs, spread=0.0, bundle=1, seed=0):
    """[points, dirs] share of rays that get away. Petals are a sheet: light on the far side starts from the far side."""
    rng, vis = np.random.default_rng(seed), np.zeros((len(p), len(dirs)), np.float32)
    for j, d in enumerate(dirs):
        s = np.where(sheet, np.sign(n @ d), 1)[:, None]
        for _ in range(bundle):
            e = d + spread * rng.normal(size=p.shape) if spread else np.broadcast_to(d, p.shape)
            e = e / np.linalg.norm(e, axis=1, keepdims=True)
            vis[:, j] += ~rays.blocked(p + n * s * 0.006 + e * 0.004, e)
    return vis / bundle


def shade(g, vis, light, dirs, ctr, shadows=1.0, m4=None, mean=None):
    """Colour in display space: albedo x (light from this side + tint x light through the petal)."""
    up = g.side(ctr)
    alb = to_linear(g.top * up + g.low * (1 - up)).clamp(0, 1)
    n = g.normal * (2 * up - 1)
    m4 = 4.0 / len(dirs) if m4 is None else m4
    v = 1 - shadows * (1 - vis)
    c = n @ dirs.T
    front, back = c.clamp(min=0), (-c).clamp(min=0)
    here, there = (v * front) @ light * m4, (v * back) @ light * m4
    # what stands in the way is itself lit and yellow, and passes some of that on
    glow = BOUNCE * alb * (light.mean(0) if mean is None else mean) * m4 * ((1 - v) * front).sum(1, keepdim=True)
    return film(alb * ((1 - 0.4 * g.trans) * here + g.trans * TINT * there + glow))


def film(x):
    """Bright yellow must not run into lemon when its red is full: the brightest channel bends towards 1, the others keep in step."""
    top = x.max(1, keepdim=True).values.clamp(min=1e-6)
    bent = torch.where(top < 0.6, top, 0.6 + 0.4 * (1 - torch.exp(-(top - 0.6) / 0.4)))
    return to_srgb(x * bent / top)


def lamps_at(dirs, spec, fill):
    return sum(lamp(dirs, a, e, p, c, sharp=30.0) for a, e, p, c in spec) + fill * torch.tensor(FILL)


def text(im, s, size=17):
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    w = d.textlength(s, font=f)
    d.rectangle([0, 0, w + 12, size + 8], fill=(0, 0, 0))
    d.text((6, 3), s, fill=(255, 255, 255), font=f)
    return im


class Show:
    def __init__(self, g, vis, dirs, raster):
        self.g, self.vis, self.dirs, self.raster = g, vis, dirs, raster

    def __call__(self, spin, elev, size=460, light=None, zoom=1.0, dy=0.0, dist=6.0, shadows=1.0, bg=DARK, cam=None, rgb=None):
        if cam is None:
            R, t = orbit(spin, elev, dist)
            f, cx, cy, W, H = 2.255 * size * zoom, size / 2, size / 2 + dy * size, size, size
        else:
            R, t, f, cx, cy, W, H = cam
        R, t = torch.tensor(np.array(R), dtype=torch.float32), torch.tensor(np.array(t), dtype=torch.float32)
        ctr = -R.T @ t
        g = self.g
        m2d, conic, rad, z, _, op, ok = project(g, R, t, f, f, cx, cy, ctr)
        if rgb is None:
            rgb = g.paint(ctr) if light is None else shade(g, self.vis, light, self.dirs, ctr, shadows)
        x = self.raster(m2d, conic, rad, z, rgb, op, ok, H, W, torch.tensor(bg))[0]
        return Image.fromarray((x.clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8))


def turn(L, dirs, spin):
    """A lamp given in the room (azimuth 0 = from the viewer) seen by a flower turned by spin."""
    a = math.radians(spin)
    Ry = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]], dtype=torch.float32)
    return L(dirs @ Ry.T)


def app_scale():
    """Units of ../../multimodal_vr_app for one of ours."""
    sys.path.insert(0, os.path.join(HERE, "../../multimodal_vr_app/tools"))
    from bake_yellow import units
    return round(float(units(B.Frame())[1] * UNIT), 6)


def export(g, vis, dirs, sun_light, path):
    u8 = lambda x: (x.clamp(0, 1) * 255 + 0.5).to(torch.uint8).numpy()
    cov = g.covariances().detach()
    order = [("pos", g.means.detach().numpy().astype("<f4")),
             ("cov", torch.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], 1).numpy().astype("<f4")),
             ("normal", g.normal.numpy().astype("<f4")), ("albedo", u8(g.top)), ("albedo_back", u8(g.low)), ("opacity", u8(torch.sigmoid(g.opacity_logit))),
             ("spec", np.zeros(g.n, np.uint8)), ("trans", u8(g.trans)), ("vis", (np.round(vis.numpy() * 15) * 17).astype(np.uint8))]
    head = dict(n=g.n, m=len(dirs), dirs=[round(x, 5) for x in dirs.flatten().tolist()], object_light=[round(x, 4) for x in sun_light.flatten().tolist()],
                gloss=20.0, tilt=0.0, elev=0.0, f_over_h=2.255, dist=6.0, app=app_scale(), tint=TINT.tolist(), bounce=BOUNCE, film=True, fill=FILL, title="Yellow flower, relightable splat", scan_label="Sun of the photographs",
                view=dict(spin=0, elev=52, zoom=1.0), lamp=dict(az=-50, el=45, power=2.6, fill=0.35), min_elev=-90, max_elev=90,
                credit="Original flower scan by Bünyamin Emre Efe", arrays=[[k, str(v.dtype), int(v.size)] for k, v in order])
    h = json.dumps(head).encode()
    h += b" " * (-(len(h) + 4) % 4)
    import gzip
    raw = np.uint32(len(h)).tobytes() + h + b"".join(v.tobytes() for _, v in order)
    with open(path, "wb") as f:
        f.write(gzip.compress(raw, 9, mtime=0))
    print(path, len(raw) >> 10, "KB raw,", os.path.getsize(path) >> 10, "KB packed")


def plain_ply(g, path):
    """The unlit flower for any splat viewer. The two sides of a petal differ a little: that goes into the first band of view dependence."""
    q = Flower(g.means.data, torch.zeros(g.n, 3), sh_degree=1)
    for k in ("log_scales", "quats", "opacity_logit"):
        setattr(q, k, torch.nn.Parameter(getattr(g, k).data))
    mid, half, n = (g.top + g.low) / 2, (g.top - g.low) / 2 * 1.3, g.normal
    q.sh_dc = torch.nn.Parameter(((mid - 0.5) / C0)[:, None])
    q.sh_rest = torch.nn.Parameter(torch.stack([half * n[:, 1:2], -half * n[:, 2:3], half * n[:, :1]], 1) / C1)
    save_ply(q, path)


def main():
    os.makedirs(IMG, exist_ok=True)
    torch.set_grad_enabled(False)
    g, S = load()
    rays, dirs, raster = Rays(S), sphere_dirs(), pick_rasterizer()
    p, n = g.means.numpy(), g.normal.numpy()
    sheet = (g.kind == 0).numpy()
    keep = os.path.join(WORK, "vis.pt")
    vis = torch.load(keep) if "--same_light_table" in sys.argv else torch.tensor(reach(rays, p, n, sheet, dirs.numpy(), 0.13, 8))
    if "--same_light_table" not in sys.argv:
        vis[g.kind == 3] = 0.35 + 0.65 * vis[g.kind == 3]
        torch.save(vis, keep)
    print(g.n, "splats; light reaching them on average", vis.mean().item(), flush=True)
    show = Show(g, vis, dirs, raster)

    # the sun of the photos, found on the paper by the Blender model: strength against the sky's
    sun = torch.tensor(S["to_sun"], dtype=torch.float32)
    k = torch.exp(60 * (dirs @ sun - 1))
    lt = json.load(open(os.path.join(B.HERE, "fit/light.json")))
    # In the shade of a flower light has met other petals first. Its colour is set so that shaded petals match the photo (the sky's own blue gives olive).
    SUN, SKY = 2.9 * torch.tensor(lt["sun_color"]), 0.33 * torch.tensor([0.62, 0.42, 0.25])
    sun_light = (k / k.sum())[:, None] * len(dirs) / 4 * SUN + SKY
    export(g, vis, dirs, sun_light, os.path.join(SITE, "yellow_flower_relight.bin"))
    plain_ply(g, os.path.join(SITE, "yellow_flower_unlit.ply"))

    # against the photos: one sharp sun
    from cameras import load as photos
    ims, _ = photos()
    one = torch.tensor(reach(rays, p, n, sheet, sun.numpy()[None], 0.005, 8))
    row, ref = [], 8 * 17 + 8
    cam = lambda i: (S["cam_R"][i], -S["cam_R"][i] @ S["cam_c"][i], float(S["f"]), 383.5, 511.5, 768, 1024)
    ctr = torch.tensor(S["cam_c"][ref])
    m = 4.0 / len(dirs)
    both = shade(g, torch.cat([vis, one], 1), torch.cat([SKY[None].repeat(len(dirs), 1), SUN[None] / m]), torch.cat([dirs, sun[None]]), ctr, m4=m, mean=SKY + 0.25 * SUN)
    box = (40, 200, 720, 880)
    a = [text(Image.fromarray(ims[ref]).crop(box), "Photograph"),
         text(show(0, 0, cam=cam(ref)).crop(box), "Splat, light removed"),
         text(show(0, 0, cam=cam(ref), rgb=both).crop(box), "Splat, lit again by the same sun"),
         text(show(0, 0, cam=cam(ref), light=lamps_at(dirs, [(-40, 60, 1.6, (1, 1, 1))], 0.45), shadows=0.6).crop(box), "Splat, soft lamp")]
    hstack(a).save(os.path.join(IMG, "before_after.jpg"), quality=90)
    views = [(0, 90), (0, 50), (40, 25), (150, 5), (250, -35)]
    rows = [[text(show(s, e, dy=0.0 if e > 60 else -0.06), "Light removed" if j == 0 else "") if j == 0 else show(s, e, dy=0.0 if e > 60 else -0.06) for j, (s, e) in enumerate(views)]]
    for name, spec, fill in (("Lamp from the left", [(-75, 30, 3.2, (1, 1, 1))], 0.22), ("Lamp from the right", [(75, 30, 3.2, (1, 1, 1))], 0.22),
                             ("From above", [(0, 88, 3.0, (1, 1, 1))], 0.2), ("From behind", [(180, 20, 4.0, (1, 1, 1))], 0.2),
                             ("Warm left, blue right", [(-75, 20, 3.0, (1.0, 0.55, 0.25)), (100, 10, 3.0, (0.25, 0.45, 1.0))], 0.12)):
        L = lambda d, spec=spec, fill=fill: lamps_at(d, spec, fill)
        r = [show(s, e, dy=0.0 if e > 60 else -0.06, light=turn(L, dirs, s)) for s, e in views]
        text(r[0], name)
        rows.append(r)
    vstack([hstack(r, 0) for r in rows], 0).save(os.path.join(IMG, "lamps.jpg"), quality=88)

    if "--no_video" in sys.argv:
        return
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1200x600", "-r", "24", "-i", "-",
                           "-pix_fmt", "yuv420p", "-crf", "20", os.path.join(IMG, "lamp_orbit.mp4")], stdin=subprocess.PIPE)
    for i in range(240):
        q = i % 120 * 3.0
        if i < 120:                                             # a lamp goes round the still flower
            L = lambda d: lamps_at(d, [(q, 28, 3.2, (1, 1, 1))], 0.2)
            f = [show(0, e, 600, L(dirs), dy=-0.04) for e in (55, 12)]
        else:                                                   # the flower turns: no light, fixed lamp
            f = [show(q, 35, 600, dy=-0.06), show(q, 35, 600, turn(lambda d: lamps_at(d, [(-60, 35, 3.2, (1, 1, 1))], 0.25), dirs, q), dy=-0.06)]
        ff.stdin.write(np.asarray(hstack(f, 0)).tobytes())
    ff.stdin.close()
    ff.wait()


def hstack(a, gap=6):
    im = Image.new("RGB", (sum(x.width for x in a) + gap * (len(a) - 1), a[0].height), "white")
    x = 0
    for q in a:
        im.paste(q, (x, 0)); x += q.width + gap
    return im


def vstack(a, gap=6):
    im = Image.new("RGB", (a[0].width, sum(x.height for x in a) + gap * (len(a) - 1)), "white")
    y = 0
    for q in a:
        im.paste(q, (0, y)); y += q.height + gap
    return im


if __name__ == "__main__":
    main()
