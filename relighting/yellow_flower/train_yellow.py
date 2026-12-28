"""Train the relightable splat of the yellow flower on pictures without light.

    python train_yellow.py [--iters 2500]        # work/flower.npz -> work/model.pt (about half an hour on 4 CPU cores)

Targets: the de-lit flower from places in the photo raster and from 260 directions all round. Colour of the petals comes
from the photos (delight.py), shape and everything below the petals from the Blender model.
A petal is a single layer of flat splats with one colour for each side, so that the two sides never fight.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from scene import UNIT, WORK, B, Rays, load_scene, orbit                     # noqa: E402
from relight_core import Gaussians, sphere_dirs, to_linear, to_srgb          # noqa: E402
from splat_core import project, ssim                                         # noqa: E402
from train import pick_rasterizer                                            # noqa: E402

SPACING = {0: (0.145, 0.42), 1: (0.12, 0.17), 2: (0.17, 0.30)}               # mm between splats: across, along


def sphere_views(n):
    """n directions, evenly all round (spin, elevation)."""
    i = np.arange(n) + 0.5
    e = np.clip(np.degrees(np.arcsin(1 - 2 * i / n)), -80, 90)
    return np.c_[np.degrees(np.pi * (1 + 5**0.5) * i) % 360, e]


def sample(S, rays, rng):
    """Points on every surface that can be seen from outside, with normal, colours and direction of the veins."""
    v, tri, kind, area = S["v"], S["tri"], S["kind"], S["area"] * UNIT**2
    P, N, A, D, K, G = [], [], [], [], [], []
    look = sphere_dirs(96).numpy()
    for k, (a, b) in SPACING.items():
        w = np.where(kind == k, area, 0)
        n = int(w.sum() / (a * b) * 1.35)
        # evenly spread: a sorted run through the triangles, which lie next to each other in the mesh
        t = np.searchsorted(np.cumsum(w), (np.arange(n) + rng.random(n)) / n * w.sum()).clip(0, len(w) - 1)
        r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
        bc = np.c_[1 - r1, r1 * (1 - r2), r1 * r2][..., None]
        mix = lambda q: (q[tri[t]] * bc).sum(1)
        p, nr = mix(v), mix(S["n"])
        nr /= np.linalg.norm(nr, axis=1, keepdims=True)
        open_ = np.zeros(n)
        for d in look:
            s = np.sign(nr @ d)[:, None]
            if k > 0:
                s = np.abs(s)
            open_ += ~rays.blocked(p + 0.004 * nr * s, np.broadcast_to(d, p.shape)) * ((nr @ d > 0) | (k == 0))
        g = open_ > 2
        if k == 0:                                              # veins run from the middle outwards
            along = p * [1, 0, 1]
        elif k == 1:
            along = np.tile([0, -1.0, 0], (n, 1)) + 0.3 * p * [1, 0, 1]
        else:
            along = np.tile([0.0, -1.0, 0], (n, 1)) + p * [1, 0, 1]
        for q, x in zip((P, N, A, D, K, G), (p, nr, mix(S["top"]), mix(S["low"]), np.full(n, k), along)):
            q.append(x[g])
        print("part", k, n, "points,", int(g.sum()), "can be seen", flush=True)
    return [np.concatenate(q).astype(np.float32) for q in (P, N, A, D, K, G)]


def frame_quat(n, along):
    """Rotation with z = normal, y = along the veins, as a quaternion (w, x, y, z)."""
    y = along - (along * n).sum(1, keepdims=True) * n
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-9
    x = np.cross(y, n)
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(np.stack([x, y, n], -1)).as_quat()
    return q[:, [3, 0, 1, 2]].astype(np.float32)


class Flower(Gaussians):
    NAMES = ["means", "log_scales", "quats", "opacity_logit", "top", "low"]

    def side(self, ctr):
        """1 where the upper side faces the eye."""
        R = quat_z(self.quats)
        return ((R * (ctr - self.means)).sum(1, keepdim=True) > 0).float()

    def paint(self, ctr):
        s = self.side(ctr).detach()
        return self.top * s + self.low * (1 - s)


def quat_z(q):
    w, x, y, z = F.normalize(q, dim=1).unbind(1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)


def make(P, N, A, D, K, G):
    g = Flower(torch.tensor(P), torch.zeros(len(P), 3), sh_degree=0)
    s = np.array([[0.62 * SPACING[int(k)][0], 0.62 * SPACING[int(k)][1], 0.02 if k == 0 else 0.035] for k in range(3)])[K.astype(int)] / UNIT
    g.log_scales.data = torch.tensor(np.log(s), dtype=torch.float32)
    g.quats.data = torch.tensor(frame_quat(N, G))
    g.opacity_logit.data.fill_(1.5)
    g.top = torch.nn.Parameter(to_srgb(torch.tensor(A)))        # display values: that is what the pictures are compared in
    g.low = torch.nn.Parameter(to_srgb(torch.tensor(D)))
    g.kind = torch.tensor(K.astype(int))
    return g


def views(S, name, W=512, n=260):
    f, out = 2.255 * W, []
    for j, (s, e) in enumerate(sphere_views(n)):
        d = 6.0 if j % 3 else 3.4                               # one in three from close by
        R, t = orbit(s, e, d)
        if d < 5:                                               # look at the head, now left, now right of the middle
            t = t + [0.35 * math.sin(j), 0.35 * math.cos(1.7 * j), 0]
        out.append((R, t, f, W / 2, W / 2, W, W))
    k = 0.75
    for i in range(0, len(S["cam_c"]), 6):                      # the places of the photos
        R = S["cam_R"][i]
        out.append((R, -R @ S["cam_c"][i], float(S["f"]) * k, 384 * k, 512 * k, int(768 * k), int(1024 * k)))
    with ProcessPoolExecutor(4, initializer=begin, initargs=(name,)) as pool:
        return out, list(pool.map(shoot, out, chunksize=8))


def begin(name):
    global RAYS
    RAYS = Rays(load_scene(name))


def shoot(v):
    im, a = RAYS.picture(*v, ss=3)
    return (im * 255 + 0.5).astype(np.uint8), (a * 255 + 0.5).astype(np.uint8)


def draw(g, v, raster, rgb, bg):
    R, t, f, cx, cy, W, H = v
    R, t = torch.tensor(R, dtype=torch.float32), torch.tensor(t, dtype=torch.float32)
    ctr = -R.T @ t
    m2d, conic, rad, z, _, op, ok = project(g, R, t, f, f, cx, cy, ctr)
    return raster(m2d, conic, rad, z, rgb(ctr), op, ok, H, W, bg)[:2]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--iters", type=int, default=2500)
    a.add_argument("--sunlit", action="store_true", help="the flower with fine relief (sun.py --save), for the sun that moves: model_sunlit.pt")
    a = a.parse_args()
    name = "sunlit_flower" if a.sunlit else "flower"
    if a.sunlit:                                                # finer: the folds and shadow edges are what counts here
        SPACING.update({0: (0.115, 0.32), 1: (0.11, 0.15), 2: (0.15, 0.24)})
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    raster, S = pick_rasterizer(), load_scene(name)
    rays = Rays(S)
    g = make(*sample(S, rays, rng))
    t0 = time.time()
    vs, pics = views(S, name)
    print(f"{g.n} splats, {len(vs)} pictures in {time.time() - t0:.0f} s", flush=True)
    test = list(range(4, len(vs), 10))
    ids = [i for i in range(len(vs)) if i not in set(test)]
    lr = dict(means=1e-4, log_scales=6e-3, quats=1e-3, opacity_logit=3e-2, top=2e-3, low=2e-3)
    opt = torch.optim.Adam([{"params": [getattr(g, n)], "lr": lr[n], "name": n} for n in g.NAMES], eps=1e-15)
    start = {n: getattr(g, n).data.clone() for n in ("means", "log_scales", "quats")}

    def score():
        with torch.no_grad():
            q = {"all round": [], "photo places": []}
            for i in test:
                im, al = pics[i]
                gt = torch.tensor(im / 255.0, dtype=torch.float32).permute(2, 0, 1)
                A = torch.tensor(al / 255.0, dtype=torch.float32)
                x, _ = draw(g, vs[i], raster, g.paint, torch.zeros(3))
                on = A > 0
                q["all round" if i < 260 else "photo places"].append(float(-10 * torch.log10((((x - gt) ** 2) * on).sum() / (3 * on.sum()))))
            return {k: round(float(np.mean(v)), 2) for k, v in q.items()}
    first, order, log = score(), [], []
    print("before training, held-out dB on the flower:", first, flush=True)
    t0 = time.time()
    for it in range(1, a.iters + 1):
        frac = it / a.iters
        for gr in opt.param_groups:
            gr["lr"] = lr[gr["name"]] * 0.05**frac
        order = order or list(rng.permutation(ids))
        i = int(order.pop())
        im, al = pics[i]
        bg = torch.rand(3)
        A = torch.tensor(al / 255.0, dtype=torch.float32)
        gt = torch.tensor(im / 255.0, dtype=torch.float32).permute(2, 0, 1) + (1 - A) * bg[:, None, None]
        x, _ = draw(g, vs[i], raster, g.paint, bg)
        # only the part of the picture with the flower in it
        ys, xs = np.nonzero(al)
        y0, y1, x0, x1 = max(ys.min() - 12, 0), ys.max() + 12, max(xs.min() - 12, 0), xs.max() + 12
        p, q = x[:, y0:y1, x0:x1], gt[:, y0:y1, x0:x1]
        big = F.relu(g.log_scales - start["log_scales"] - 0.45)
        thick = F.relu(g.log_scales[:, 2] - start["log_scales"][:, 2])
        loss = 0.8 * (p - q).abs().mean() + 0.2 * (1 - ssim(p[None], q[None])).mean() + 0.02 * big.mean() + 0.02 * thick.mean() \
            + 20 * ((g.means - start["means"]) ** 2).sum(1).mean() + 0.02 * ((g.quats - start["quats"]) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 250 == 0:
            print(f"it {it} loss {loss.item():.4f}  {(time.time() - t0) / it:.2f} s/it", flush=True)
    with torch.no_grad():
        keep = torch.sigmoid(g.opacity_logit[:, 0]) > 0.03
        for n in g.NAMES:
            setattr(g, n, torch.nn.Parameter(getattr(g, n).data[keep]))
        g.kind = g.kind[keep]
        g.sh_dc, g.sh_rest = torch.nn.Parameter(torch.zeros(g.n, 1, 3)), torch.nn.Parameter(torch.zeros(g.n, 0, 3))
    last = score()
    print("after training:", last, g.n, "splats")
    torch.save({n: getattr(g, n).data for n in g.NAMES} | {"kind": g.kind}, os.path.join(WORK, "model_sunlit.pt" if a.sunlit else "model.pt"))
    json.dump(dict(splats=g.n, iters=a.iters, pictures=len(vs), held_out=len(test), db_before_training=first, db_held_out=last,
                   seconds=round(time.time() - t0)), open(os.path.join(HERE, "meta_sunlit.json" if a.sunlit else "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
