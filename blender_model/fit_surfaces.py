"""Fit clean, named flower surfaces (petals, sepals, tube, stamens, putty) to a turntable scan.

    python fit_surfaces.py --out fit/purple_flower.npz

Instead of extracting one fused mesh, every flower part is a smooth B-spline patch. The starting
control points come from landmarks read by eye off twelve frames (petal tips, sepal tips, anthers,
stem; see PETALS/SEPALS below) and are refined by gradient descent against the photographs: each
patch is covered with flat Gaussians that lie in its surface and is drawn with the CPU rasterizer
of ../gaussian_splatting, so the photo error moves the control points directly.

Colour = albedo(part, side, u, v) * light(normal in the camera frame). The lamp is fixed next to
the camera while the specimen turns, so the turntable itself separates paint from light; the
albedo maps go to Blender, where real lamps replace the fitted light.

Units: rig units of turntable.py (image height = 2 at the axis), y down, camera looks along +z.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "gaussian_splatting")]
from splat_core import rasterize_cpu, ssim                      # noqa: E402
import turntable as tt                                          # noqa: E402
from surfaces import patch_basis, tube_cp, unit                 # noqa: E402

RIM = 0.12                      # share of a leaf's width and length that borrows its paint from further in
U = 0.1                         # landmark numbers below are in tenths of a rig unit
THROAT = np.array([-0.7, 0.5, 0.0])
BASE = np.array([1.1, 4.2, 1.0])
STEM_END = np.array([1.25, 6.2, 1.6])
# name: tip, full width
PETALS = {"petal_1": ([-1.5, -3.6, -3.8], 3.2), "petal_2": ([2.3, -3.3, -0.4], 3.0),
          "petal_3": ([0.0, -4.2, 1.5], 2.8), "petal_4": ([-5.3, -2.8, 3.3], 3.2),
          "petal_5": ([-6.1, 1.0, -2.3], 3.0)}
# name: tip, azimuth of the blade around the flower axis (deg), bulge from the axis, full width
SEPALS = {"sepal_1": ([-2.0, 0.6, -2.8], -123, 1.6, 2.6), "sepal_2": ([1.5, -0.6, -0.9], -43, 1.4, 2.2),
          "sepal_3": ([0.7, -1.1, 1.4], 60, 1.4, 2.2), "sepal_4": ([-4.1, 0.4, 1.3], 168, 1.9, 2.8)}
ANTHERS = {"a": [-2.9, -1.5, 0.6], "b": [-2.6, -1.1, -1.5]}


def leaf_cp(b, m, t, side, inward, width, base_width, nu, nv, cup):
    """Control grid of a leaf: quadratic centre line through m, rounded outline, cupped inward."""
    c = 2 * m - (b + t) / 2
    cp = np.zeros((nu, nv, 3))
    for j, v in enumerate(np.linspace(0, 1, nv)):
        p = (1 - v) ** 2 * b + 2 * v * (1 - v) * c + v * v * t
        w = base_width * (1 - v) ** 2 + width * 1.15 * (4 * v * (1 - v)) ** 0.6
        w = max(w, 0.7 * width * (v > 0.5))                         # round_tip closes the end
        for i, u in enumerate(np.linspace(-1, 1, nu)):
            cp[i, j] = p + side * u * w / 2 + inward * cup * u * u * math.sin(math.pi * v)
    return cp


def putty_cp(mesh_path, nu, nv, rmax=0.86):
    """Height field over a polar grid, started from the top of the putty in the SDF mesh."""
    import trimesh
    m = trimesh.load(mesh_path)
    v = np.asarray(m.vertices)
    c = np.asarray(m.visual.vertex_colors)[:, :3].astype(float)
    teal = (c[:, 2] > c[:, 0] * 1.08) & (c[:, 1] > c[:, 0] * 1.08) & (v[:, 1] > 0.4 - 1)
    # the mesh file is y up; the rig is y down
    y = -v[:, 1]
    keep = teal & (y > 0.42)
    x, y, z = v[keep, 0], y[keep], -v[keep, 2]
    r, ph = np.hypot(x, z), np.arctan2(z, x) % (2 * math.pi)
    rr = np.linspace(0.02, rmax, nv)
    cp = np.zeros((nu, nv, 3))
    for i in range(nu):
        p = 2 * math.pi * i / nu
        for j in range(nv):
            dph = (ph - p + math.pi) % (2 * math.pi) - math.pi
            near = (np.abs(r - rr[j]) < 0.04) & (np.abs(dph) * max(rr[j], 0.08) < 0.05)
            h = np.percentile(y[near], 10) if near.sum() > 20 else np.nan
            cp[i, j] = [rr[j] * math.cos(p), h, rr[j] * math.sin(p)]
    guess = 0.47 + 0.6 * np.clip(rr - 0.15, 0, None) + 3.0 * np.clip(rr - 0.5, 0, None) ** 1.5
    h = cp[:, :, 1]
    print(f"putty: {np.isnan(h).mean():.0%} of the height grid filled by the guess")
    cp[:, :, 1] = np.where(np.isnan(h), guess[None], np.clip(h, guess - 0.12, guess + 0.25))
    return cp


class Model(torch.nn.Module):
    def __init__(self, parts, res):
        super().__init__()
        self.kind = {n: p["kind"] for n, p in parts.items()}
        self.periodic = {n: p["periodic"] for n, p in parts.items()}
        self.names = list(parts)
        self.cp = torch.nn.ParameterDict({n: torch.nn.Parameter(torch.tensor(p["cp"], dtype=torch.float32))
                                          for n, p in parts.items()})
        self.cp0 = {n: self.cp[n].detach().clone() for n in parts}
        self.flip = {}
        self.outside = {}
        for n, p in parts.items():
            self.outside[n] = np.asarray(p["outside"], np.float32)
        self.tex = torch.nn.ParameterDict({n: torch.nn.Parameter(torch.zeros(2, 3, 12, 16) +
                                           torch.logit(torch.tensor(p["colour"]).float()).view(1, 3, 1, 1))
                                           for n, p in parts.items()})
        self.kinds = sorted(set(self.kind.values()))
        self.light = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.zeros(9)) for k in self.kinds})
        self.light_part = torch.nn.ParameterDict({n: torch.nn.Parameter(torch.zeros(9)) for n in parts})
        self.set_res(res)

    def set_res(self, res):
        self.B = {}
        self.res = {}
        for n in self.names:
            nu, nv = self.cp[n].shape[:2]
            k = self.kind[n]
            s = {"petal": 1.0, "sepal": 0.85, "putty": 1.6, "tube": 0.6, "stamen": 0.3, "stem": 0.4}[k]
            mu, mv = max(8, int(res * s)), max(8, int(res * s * (0.7 if k == "putty" else 1.2)))
            per = self.periodic[n]
            us = (np.arange(mu) + 0.5) / mu if not per else np.arange(mu) / mu
            vs = (np.arange(mv) + 0.5) / mv
            self.B[n] = [torch.tensor(a, dtype=torch.float32) for a in patch_basis(nu, nv, us, vs, per)]
            self.res[n] = (mu, mv)
            if n not in self.flip:
                p, pu, pv = self.surface(n)
                nrm = torch.cross(pu, pv, dim=-1)
                if self.periodic[n] and k != "putty":
                    out = p - p.mean(0, keepdim=True)
                else:
                    out = torch.tensor(self.outside[n]).expand_as(p)
                self.flip[n] = -1.0 if (nrm * out).sum() < 0 else 1.0
            tex = self.tex[n].data
            if tex.shape[-2:] != (mu, mv):
                self.tex[n] = torch.nn.Parameter(F.interpolate(tex, (mu, mv), mode="bilinear", align_corners=False))

    def surface(self, n):
        bu, du, su, bv, dv = self.B[n]
        c = torch.einsum("bj,ijk->ibk", bv, self.cp[n])
        cv = torch.einsum("bj,ijk->ibk", dv, self.cp[n])
        p = torch.einsum("abi,ibk->abk", bu, c)
        pu = torch.einsum("abi,ibk->abk", du, c)
        pv = torch.einsum("abi,ibk->abk", bu, cv) + torch.einsum("abi,ibk->abk", su, c)
        return p, pu, pv

    def paint(self, n):
        """Paint map with the rim of every petal and sepal copied from the paint a little further in.
        Otherwise a petal that is too large hides its surplus rim by painting it in the backdrop's
        grey, which from above looks like a thick translucent edge. Copied paint clashes with the
        backdrop instead, so the photo error pulls the edge in to the real outline."""
        t = self.tex[n]
        if self.kind[n] not in ("petal", "sepal"):
            return t
        mu, mv = t.shape[-2:]
        iu = torch.arange(mu).clamp(round(RIM * mu), mu - 1 - round(RIM * mu))
        iv = torch.arange(mv).clamp(max=mv - 1 - round(RIM * mv))
        return t[:, :, iu][:, :, :, iv]

    def shade(self, part, n):
        """Irradiance as order-2 spherical harmonics of the camera-frame normal (softplus): one light
        per kind of part plus a small correction per part for the shadows its neighbours cast."""
        l = self.light[self.kind[part]] + self.light_part[part]
        x, y, z = n[:, 0], n[:, 1], n[:, 2]
        s = (l[0] + l[1] * x + l[2] * y + l[3] * z + l[4] * x * y + l[5] * x * z + l[6] * y * z
             + l[7] * (x * x - y * y) + l[8] * (3 * z * z - 1))
        return F.softplus(s + 0.5413)                                       # 1 at l = 0

    def render(self, rig, k, H, W, bg, scale):
        Wm, t, fx, fy, cx, cy, _ = rig.view(rig.theta(torch.tensor(float(k))), scale=scale)
        P, C, COV = [], [], []
        for n in self.names:
            p, pu, pv = self.surface(n)
            mu, mv = self.res[n]
            p, pu, pv = p.reshape(-1, 3), pu.reshape(-1, 3), pv.reshape(-1, 3)
            nrm = F.normalize(torch.cross(pu, pv, dim=-1), dim=-1, eps=1e-9) * self.flip[n]
            X = p @ Wm.T + t
            nc = nrm @ Wm.T
            outward = (nc * X).sum(1) < 0                                   # outer side faces the camera
            nc = torch.where(outward[:, None], nc, -nc)
            tex = torch.sigmoid(self.paint(n)).flatten(2)                     # [side, 3, m]; side 0 = outer
            col = torch.where(outward[None], tex[0], tex[1]).T
            C.append(col * self.shade(n, nc)[:, None])
            a, b = pu * (0.55 / mu), pv * (0.55 / mv)
            cov = a[:, :, None] * a[:, None] + b[:, :, None] * b[:, None]
            COV.append(cov + 1e-7 * torch.eye(3))
            P.append(X)
        X, C, cov = torch.cat(P), torch.cat(C), torch.cat(COV)
        cov = Wm @ cov @ Wm.T
        z = X[:, 2]
        J = torch.zeros(len(X), 2, 3)
        J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * X[:, 0] / z**2
        J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * X[:, 1] / z**2
        c2 = J @ cov @ J.transpose(1, 2) + 0.15 * torch.eye(2)
        a, b, c = c2[:, 0, 0], c2[:, 0, 1], c2[:, 1, 1]
        det = (a * c - b * b).clamp(min=1e-9)
        conic = torch.stack([c / det, -b / det, a / det], -1)
        mid = 0.5 * (a + c)
        rad = torch.ceil(3 * torch.sqrt(mid + torch.sqrt((mid * mid - det).clamp(min=1e-6)))).detach()
        uv = torch.stack([fx * X[:, 0] / z + cx, fy * X[:, 1] / z + cy], -1)
        img, acc, _ = rasterize_cpu(uv, conic, rad, z, C, torch.full((len(X),), 0.93), z > 0.2, H, W, bg)
        return img, acc

    def regular(self, w_prior, w_smooth):
        r = 0.0
        for n in self.names:
            c, c0 = self.cp[n], self.cp0[n]
            w = w_smooth * (4.0 if self.kind[n] == "putty" else 1.0)
            if self.periodic[n]:
                d2u = torch.roll(c, -1, 0) - 2 * c + torch.roll(c, 1, 0)
                e = torch.roll(c0, -1, 0) - 2 * c0 + torch.roll(c0, 1, 0)
                d2u = d2u - e
            else:
                d2u = c[2:] - 2 * c[1:-1] + c[:-2]
            d2v = c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]
            r = r + w * (d2u**2).sum(-1).mean() + w * (d2v**2).sum(-1).mean()
            r = r + w_prior * ((c - c0) ** 2).sum(-1).mean() * (4 if self.kind[n] in ("stamen", "stem", "tube") else 1)
            t = self.tex[n]
            r = r + 2e-4 * ((t[:, :, 1:] - t[:, :, :-1]) ** 2).mean() + 2e-4 * ((t[..., 1:] - t[..., :-1]) ** 2).mean()
            r = r + 2e-3 * (self.light_part[n] ** 2).mean()
            r = r + 2e-5 * ((t - t.mean((2, 3), keepdim=True)) ** 2).mean()
        for k in self.kinds:                                               # mean light 1 fixes the albedo scale
            r = r + 1e-3 * (self.light[k][1:] ** 2).mean() + 0.05 * self.light[k][0] ** 2
        return r


def make_parts(mesh_path):
    parts = {}
    flower_axis = unit(THROAT - BASE)
    add = lambda n, kind, cp, col, outside=(0, 0, 0), per=False: parts.__setitem__(
        n, dict(kind=kind, cp=np.asarray(cp) * (1.0 if kind == "putty" else U), colour=col, outside=outside, periodic=per))
    for n, (tip, w) in PETALS.items():
        tip = np.array(tip)
        out = tip - THROAT
        out[1] = 0
        out = unit(out)
        b = THROAT + out * 0.95 + np.array([0, 0.1, 0])
        m = (b + tip) / 2 + out * 0.45 + np.array([0, 0.45, 0])
        side = unit(np.cross([0, 1.0, 0], out))
        nrm = unit(np.cross(side, tip - b))
        inward = nrm if nrm @ (flower_axis - out) > 0 else -nrm
        add(n, "petal", leaf_cp(b, m, tip, side, inward, w, 1.3, 9, 10, 0.35), [0.42, 0.42, 0.68], -inward)
    for n, (tip, az, bulge, w) in SEPALS.items():
        out = np.array([math.cos(math.radians(az)), 0, math.sin(math.radians(az))])
        b = BASE + out * 0.45
        m = (BASE + THROAT) / 2 + out * bulge
        side = unit(np.cross([0, 1.0, 0], out))
        add(n, "sepal", leaf_cp(b, m, np.array(tip), side, -out, w, 0.9, 10, 11, 0.35), [0.42, 0.5, 0.15], out)
    ax = lambda s: BASE + (THROAT - BASE) * s
    add("tube", "tube", tube_cp([ax(s) for s in (0.1, 0.4, 0.65, 0.85, 1.0)], [0.6, 0.95, 1.0, 1.05, 1.1], 10),
        [0.65, 0.68, 0.4], per=True)
    add("stem", "stem", tube_cp([STEM_END + (BASE - STEM_END) * s for s in (0, 0.33, 0.66, 1.0, 1.25)],
                                [0.22, 0.24, 0.35, 0.6, 0.7], 8), [0.45, 0.5, 0.2], per=True)
    for a, tip in ANTHERS.items():
        tip = np.array(tip)
        out = tip - THROAT
        out[1] = 0
        b = THROAT + unit(out) * 0.8 + np.array([0, -0.1, 0])
        m = (b + tip) / 2 + unit(out) * 0.25
        path = [(1 - s) ** 2 * b + 2 * s * (1 - s) * m + s * s * (tip + [0, 0.35, 0]) for s in np.linspace(0, 1, 5)]
        add(f"filament_{a}", "stamen", tube_cp(path, [0.2, 0.2, 0.18, 0.15, 0.1], 6), [0.75, 0.75, 0.75], per=True)
        s = unit(np.cross([0, 1.0, 0], out))
        path = [tip + s * q * 0.42 + np.array([0, 0.25 * q * q, 0]) for q in np.linspace(-1, 1, 5)]
        add(f"anther_{a}", "stamen", tube_cp(path, [0.08, 0.24, 0.27, 0.24, 0.08], 6), [0.72, 0.72, 0.55], per=True)
    add("putty", "putty", putty_cp(mesh_path, 110, 30), [0.35, 0.5, 0.5], (0, -1, 0), per=True)
    return parts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default=os.path.join(HERE, "../examples/360_scan_purple_flower"))
    p.add_argument("--rig", default=os.path.join(HERE, "../gaussian_splatting/results/purple_flower_meta.json"))
    p.add_argument("--sdf", default=os.path.join(HERE, "../sdf_mesh/results/purple_flower"))
    p.add_argument("--out", default=os.path.join(HERE, "fit/purple_flower.npz"))
    p.add_argument("--stages", default="4:300:28,2:900:44,1:500:88", help="downscale:steps:samples per patch side")
    p.add_argument("--init", help="continue from an earlier fit (.npz)")
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--prior", type=float, default=0.02)
    p.add_argument("--preview", default="/tmp/fit")
    a = p.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    from PIL import Image
    os.makedirs(a.preview, exist_ok=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    frames, _ = tt.load_frames(a.folder, 1.0, reverse=True)
    N, H0, W0 = frames.shape[:3]
    meta = json.load(open(a.rig))
    aperture, _, sil = tt.estimate_background(frames)
    plate = np.asarray(Image.open(os.path.join(a.sdf, "background_plate.png")).convert("RGB").resize((W0, H0)))
    rig = tt.TurntableRig(H0, W0, N, meta["per_turn_refined"], tilt_deg=meta["tilt_deg"])
    rig.axis_x.data.fill_(meta["axis_x"])
    rig.elev.data.fill_(math.radians(meta["elev_deg"]))
    import cv2                                                  # silhouettes run ~2 px wide: core = certainly flower
    core = np.stack([cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) for m in sil])
    sharp = tt.sharpness_weights(frames)
    model = Model(make_parts(os.path.join(a.sdf, "mesh.ply")), 28)
    if a.init:
        old = dict(np.load(a.init))
        r = json.loads(str(old["rig"]))
        rig.axis_x.data.fill_(r["axis_x"])
        rig.tilt.data.fill_(math.radians(r["tilt_deg"]))
        rig.elev.data.fill_(math.radians(r["elev_deg"]))
        rig.log_step.data.fill_(math.log(2 * math.pi / r["per_turn_refined"]))
        for n in model.names:
            model.cp[n].data = torch.tensor(old[f"{n}/cp"])
            model.cp0[n] = model.cp[n].detach().clone()
            t = torch.logit(torch.tensor(old[f"{n}/albedo"]).float().div(255).clamp(0.01, 0.99))
            model.tex[n] = torch.nn.Parameter(t)
        for k in model.kinds:
            model.light[k].data = torch.tensor(old[f"light/{k}"])
        model.set_res(28)
    train = [k for k in range(N) if k % a.holdout]
    test = [k for k in range(N) if k % a.holdout == 0]
    small = lambda x, d: x if d == 1 else F.avg_pool2d(x, d)
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()

    def batch(k, d):
        gt = small(T(frames[k]).permute(2, 0, 1)[None] / 255, d)[0]
        w = small((T(sharp[k].astype(np.float32)) * 0.7 + 0.3)[None, None] * T(aperture)[None, None], d)[0, 0]
        s = small(T(np.stack([sil[k], core[k]]))[None], d)[0]
        return gt, w, s

    w_smooth = lambda x: 0.8 * 0.03 ** min(1.0, 1.5 * x)        # stiff surfaces first, then let ripples form
    t0 = time.time()
    for si, st in enumerate(a.stages.split(",")):
        d, steps, res = map(int, st.split(":"))
        model.set_res(res)
        bg = small(T(plate).permute(2, 0, 1)[None] / 255, d)[0].contiguous()
        H, W = bg.shape[1:]
        lr = [2.5e-3, 1.5e-3, 5e-4][min(si, 2)]
        opt = torch.optim.Adam([
            {"params": model.cp.parameters(), "lr": lr}, {"params": model.tex.parameters(), "lr": 0.03},
            {"params": [*model.light.parameters(), *model.light_part.parameters()], "lr": 0.01},
            {"params": [rig.axis_x, rig.tilt, rig.elev], "lr": 1e-4}, {"params": [rig.log_step], "lr": 1e-5}])
        lr0 = [g["lr"] for g in opt.param_groups]
        order = []
        for it in range(steps):
            f = 0.2 ** (it / steps)
            for g, l in zip(opt.param_groups, lr0):
                g["lr"] = l * f
            if not order:
                order = list(rng.permutation(train))
            k = int(order.pop())
            gt, w, s = batch(k, d)
            img, acc = model.render(rig, k, H, W, bg, 1 / d)
            l1 = ((img - gt).abs().mean(0) * w).sum() / w.sum()
            ls = 1 - (ssim(img[None], gt[None])[0].mean(0) * w).sum() / w.sum()
            la = (F.relu(s[1] - acc) + F.relu(acc - s[0])).mul(w > 0).mean()
            loss = 0.8 * l1 + 0.2 * ls + (0.3 if si == 0 else 0.1) * la + model.regular(a.prior * [1, 0.1, 0.02][min(si, 2)], [2.0, w_smooth(it / steps), 0.02][min(si, 2)])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 50 == 0 or it == steps - 1:
                print(f"1/{d} it {it:4d} l1 {l1.item():.4f} sil {la.item():.4f} elev {math.degrees(rig.elev.item()):+.2f} "
                      f"tilt {math.degrees(rig.tilt.item()):+.2f} {time.time() - t0:.0f}s", flush=True)
        with torch.no_grad():
            tiles, mse = [], []
            ap = small(T(aperture)[None, None], d)[0, 0] > 0.99
            for k in test:
                gt, _, _ = batch(k, d)
                img, _ = model.render(rig, k, H, W, bg, 1 / d)
                mse.append(((img.clamp(0, 1) - gt) ** 2)[:, ap].mean().item())
                if k % 32 == 0:
                    tiles.append(torch.cat([gt, img.clamp(0, 1)], 1))
            psnr = float(np.mean([-10 * math.log10(m) for m in mse]))
            print(f"stage 1/{d}: held-out PSNR {psnr:.2f} dB")
            Image.fromarray((torch.cat(tiles, 2).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(
                os.path.join(a.preview, f"stage{si}.png"))
    out = {"names": np.array(model.names), "rig": np.array(json.dumps({
        "axis_x": rig.axis_x.item(), "tilt_deg": math.degrees(rig.tilt.item()), "elev_deg": math.degrees(rig.elev.item()),
        "per_turn_refined": 2 * math.pi / math.exp(rig.log_step.item()), "frames": N, "size": [W0, H0], "fov_deg": 11.0,
        "reverse": True, "heldout_psnr": psnr}))}
    for n in model.names:
        out[f"{n}/cp"] = model.cp[n].detach().numpy()
        out[f"{n}/albedo"] = (torch.sigmoid(model.paint(n)).detach().numpy() * 255 + 0.5).astype(np.uint8)
        out[f"{n}/info"] = np.array(json.dumps({"kind": model.kind[n], "periodic": model.periodic[n], "flip": model.flip[n]}))
    for k in model.kinds:
        out[f"light/{k}"] = model.light[k].detach().numpy()
    np.savez_compressed(a.out, **out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
