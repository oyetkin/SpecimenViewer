"""Grooves and folds of the petals from shading: with the sun 18 degrees high, every small slope shows as light or dark.

    python fit_relief.py [--show /tmp/relief.png]       # writes fit/relief.npz (about a minute)

A relief is added to every petal so that its lit parts get the brightness of the middle photo, taking the paint to be
even over a petal. The broad shape stays what parallax and the cast shadows gave.
"""
import argparse
import os

import numpy as np
import torch

import build_scene as B
from cameras import C, F, HERE, REF, load
from petals import ON_TOP, T, inverse, patch

RU, RV = 12, 27
SUN_G, SKY_G = 2.38, 0.115                      # light in the green channel: sun, and what shaded petals still get
PAINT_G = 0.45


def blocked(fr, s):
    """petal -> grid of whether another petal or the disc stands between a point and the sun (from the smooth shapes)."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    sc, _ = B.build()
    dep = bpy.context.evaluated_depsgraph_get()
    tree = {}
    for ob in sc.objects:
        if ob.type == "MESH" and ob.name not in ("Paper", "Clear block with tape"):
            me, M = ob.data, ob.matrix_basis
            tree[ob.name] = BVHTree.FromPolygons([M @ v.co for v in me.vertices], [tuple(q.vertices) for q in me.polygons])
    to_sun = Vector(-fr.sun)
    out = {}
    for p in T:
        P, *_ = B.petal_grid(fr, s, p, 60, 25)
        g = np.zeros(P.shape[:2], bool)
        for i, j in np.ndindex(*g.shape):
            o = Vector(P[i, j]) + to_sun * 0.15
            g[i, j] = any(t.ray_cast(o, to_sun)[0] is not None for n, t in tree.items() if n != f"Petal {p}")
        out[p] = g
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--show")
    a = a.parse_args()
    import cv2
    ims, _ = load()
    ref = B.linear(cv2.GaussianBlur(ims[REF][..., 1].astype(np.float32), (0, 0), 0.7) / 255)
    s = np.load(os.path.join(HERE, "fit/shape.npz"))
    fr = B.Frame()
    paper, sun = torch.tensor(fr.paper), torch.tensor(-s["sun"])
    shade = blocked(fr, s)
    mu, mv = 140, 60
    u, v = np.linspace(0.02, 0.995, mu), np.linspace(0.01, 0.99, mv)
    Bu, Bv = torch.tensor(B.bern(RU, u)), torch.tensor(B.bern(RV, v))
    Lu, Lv = B.bern(B.NU, u), B.bern(B.NV, v)
    # projection onto the broad shapes: these are known already and may hardly change
    Pu, Pv = torch.tensor(np.linalg.pinv(Lu)), torch.tensor(np.linalg.pinv(Lv))
    save, vis = {}, {}
    for p in T:
        px = patch((s[f"{p}/left"], s[f"{p}/right"]), u[:, None].repeat(mv, 1), v[None].repeat(mu, 0))
        I = cv2.remap(ref.astype(np.float32), px[..., 0].astype(np.float32), px[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        sh = cv2.resize(shade[p].astype(np.float32), (mv, mu), interpolation=cv2.INTER_LINEAR)
        near = cv2.dilate((sh > 0.02).astype(np.uint8), np.ones((9, 5), np.uint8)) > 0
        w = np.where(near & (I < 0.24), 0.0, 1.0)               # in another petal's shadow: says nothing
        w[u < 0.14] = 0                                         # florets and their shadow
        for up, low in ON_TOP:                                  # hidden under a neighbour
            if low == p:
                m = np.isfinite(inverse((s[f"{up}/left"], s[f"{up}/right"]), B.W, B.H)[..., 0]).astype(np.uint8)
                m = cv2.dilate(m, np.ones((5, 5), np.uint8))
                w[m[np.round(px[..., 1]).astype(int), np.round(px[..., 0]).astype(int)] > 0] = 0
        w[:, :1] = w[:, -1:] = 0
        r = np.concatenate([(px - C) / F, np.ones((mu, mv, 1))], -1)
        z = 1 / (r @ fr.paper)
        h0 = Lu @ s[f"{p}/k"].reshape(B.NU, B.NV) @ Lv.T
        r, z, h0, I, w = [torch.tensor(np.asarray(q, float)) for q in (r, z, h0, I, w)]
        R = torch.zeros(RU, RV, dtype=torch.double, requires_grad=True)
        la = torch.zeros(1, dtype=torch.double, requires_grad=True)
        ls = torch.zeros(1, dtype=torch.double, requires_grad=True)
        sharp = [6.0]
        # stereo and shadow say how well the broad shape is known: least for petals that run up and down the picture
        broad = {"09": 0.005, "10": 0.010, "11": 0.004, "12": 0.006, "01": 0.006, "02": 0.004}.get(p, 0.0022)

        def shading():
            h = h0 + Bu @ (R * 0.003) @ Bv.T
            X = r * ((1 - h) * z)[..., None]
            du = X[2:, 1:-1] - X[:-2, 1:-1]
            dv = X[1:-1, 2:] - X[1:-1, :-2]
            n = torch.linalg.cross(du, dv)
            n = n / n.norm(dim=-1, keepdim=True)
            n = n * torch.sign((n * -paper).sum(-1, keepdim=True))
            nl = (n * sun).sum(-1)
            lit = torch.nn.functional.softplus(nl * sharp[0]) / sharp[0]
            back = torch.nn.functional.softplus(-nl * sharp[0]) / sharp[0]
            return SKY_G * torch.exp(ls) + SUN_G * PAINT_G * torch.exp(la) * (lit + 0.30 * back), nl

        # spots that are lit in the photo: the petal's own rim must stay below the line from there to the sun
        gi, gj = [q.ravel() for q in np.meshgrid(np.arange(8, mu - 4, 3), np.arange(2, mv - 2, 3), indexing="ij")]
        ok = (I[gi, gj] > 0.36).numpy() & (w[gi, gj] > 0).numpy()
        gi, gj = gi[ok], gj[ok]
        inv = inverse((s[f"{p}/left"], s[f"{p}/right"]), B.W, B.H)
        steps = np.arange(1, 25) * 0.005                        # along the sunbeam, in camera heights
        rim = {}

        def beams():
            with torch.no_grad():
                h = (h0 + Bu @ (R * 0.003) @ Bv.T).numpy()
            X = r.numpy()[gi, gj] * ((1 - h[gi, gj]) * z.numpy()[gi, gj])[:, None]
            Y = X[:, None] + steps[None, :, None] * sun.numpy()
            q = np.round(F * Y[..., :2] / Y[..., 2:] + C).astype(int)
            inside = (q[..., 0] >= 0) & (q[..., 1] >= 0) & (q[..., 0] < B.W) & (q[..., 1] < B.H)
            q[~inside] = 0
            uv = inv[q[..., 1], q[..., 0]]
            a, b = np.nonzero(inside & np.isfinite(uv[..., 0]))
            uu, vv = uv[a, b].T
            iu, iv = np.clip(np.searchsorted(u, uu), 0, mu - 1), np.clip(np.searchsorted(v, vv), 0, mv - 1)
            rise = (1 - Y @ fr.paper)[a, b] - h[gi, gj][a]
            rim.update(at=(gi[a], gj[a]), to=(iu, iv), rise=torch.tensor(rise))

        def own_shadow():
            h = h0 + Bu @ (R * 0.003) @ Bv.T
            over = h[rim["to"]] - h[rim["at"]] - rim["rise"] + 0.0008
            return (torch.relu(over) / 0.001).clamp(max=20).pow(2).sum() / max(len(gi), 1)

        def loss():
            m, _ = shading()
            e = (torch.sqrt(m) - torch.sqrt(I[1:-1, 1:-1])) / 0.03
            data = (w[1:-1, 1:-1] * e**2 / (1 + e**2 / 25)).mean() * 300
            low = Pu @ (Bu @ (R * 0.003) @ Bv.T) @ Pv.T
            reg = (low / broad).pow(2).sum() * 0.3 + (torch.diff(R, 2, 0) / 0.28).pow(2).sum() * 0.3 + (torch.diff(R, 2, 1) / 1.0).pow(2).sum() * 0.3 + 0.25 * R.pow(2).sum()
            return data + reg + 12 * own_shadow() + (la / 0.08) ** 2 + (ls / 0.2) ** 2

        def closure():
            opt.zero_grad()
            q = loss()
            q.backward()
            return q
        with torch.no_grad():
            m0, _ = shading()
        for sharp[0], n in ((6.0, 60), (14.0, 60), (40.0, 80), (40.0, 80)):    # soft first, so that a slope can change sides
            beams()
            opt = torch.optim.LBFGS([R, la, ls], lr=1, max_iter=n, history_size=30, line_search_fn="strong_wolfe")
            opt.step(closure)
        with torch.no_grad():
            m1, nl = shading()
            ok = w[1:-1, 1:-1] > 0
            err = [float((torch.sqrt(q)[ok] - torch.sqrt(I[1:-1, 1:-1])[ok]).abs().mean()) for q in (m0, m1)]
        save[p] = R.detach().numpy() * 0.003
        rel = (Bu @ (R.detach() * 0.003) @ Bv.T).numpy() * fr.mm
        print(p, f"brightness error {err[0]:.3f} -> {err[1]:.3f}, own shadow {float(own_shadow()):.2f}, relief {rel.std():.2f} mm (largest {np.abs(rel).max():.2f}), paint {PAINT_G * float(torch.exp(la.detach())):.2f}, used {float(ok.double().mean()):.0%}")
        vis[p] = [np.sqrt(np.clip(q.numpy(), 0, 1)) for q in (I[1:-1, 1:-1], m0, m1, I[1:-1, 1:-1] * ok)]
    np.savez(os.path.join(HERE, "fit/relief.npz"), **save)
    if a.show:
        from PIL import Image
        rows = [np.concatenate([np.pad(q, 2) for p in T for q in [vis[p][k]]], 1) for k in range(4)]
        Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).resize((1850, 1100)).save(a.show)


if __name__ == "__main__":
    main()
