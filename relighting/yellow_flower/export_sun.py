"""The flower for a live, movable sun: writes multimodal_vr_app/yellow/sun/ (after relief.py and albedo.npz; about a minute).

    python export_sun.py

flower.bin.gz  vertices (place, normal, paint, how open to the sky on either side) and triangles
splat.bin.gz   the trained splats, if train_yellow.py --sunlit has run
petals.webp    all petals side by side. Upper half: normals of the fine relief. Lower half: paint, openness above, openness below
"""
import gzip
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

from petal_textures import REF, TU, TV, WORK, B, T
from build_scene import linear, srgb
from cup import grow, height, normals
from relief import PAINT, SHADE, SUN, frame, unit
from scene import Rays, load_scene, to_view
from sun import sunlit_scene

sys.path.insert(0, os.path.join(B.HERE, "../multimodal_vr_app/tools"))
from bake_yellow import OUT, PIVOT, SHEET, to_app, units  # noqa: E402

TURN = np.array([1, -1, -1.0])
CELL, HIGH = TV + 8, 512                                        # a petal's place in the picture, with four pixels of margin
STEP = (6, 4)                                                   # texels per side of a mesh square; the picture keeps the rest


def openness(rays, P, n, count=96):
    """Share of the sky's light that reaches points (mm) with normals n."""
    rng = np.random.default_rng(1)
    out = np.zeros(len(P))
    o = to_view(P + n * 0.08).astype(np.float32)
    for _ in range(count):
        d = unit(n + unit(rng.normal(size=n.shape)))
        q = rays.scene.run(o, (to_view(d + np.array([0, 0, 9.0]))).astype(np.float32), output=1)
        out += q["primID"] < 0
    return out / count


def evenness(S, rays):
    """From the clean light field's pictures, which stand in soft light, to paint: per colour, the middle over all petals."""
    from cameras import load as photos
    R, t = S["cam_R"][REF], -S["cam_R"][REF] @ S["cam_c"][REF]
    q = dict(S, top=np.where(S["petal"][:, None], S["top"], 0), low=np.zeros_like(S["low"]))
    im, a = Rays(q).picture(R, t, float(S["f"]), 383.5, 511.5, 768, 1024)
    c = np.asarray(Image.open(os.path.join(WORK, "clean_photos", "c08_r08.png")).convert("RGB")) / 255.0
    k = (a > 0.999) & (im[..., 0] > 0.6)
    return np.median(linear(im[k]) / np.maximum(linear(c[k]), 0.002), 0)


def splats(S, s):
    """The trained splats (train_yellow.py --sunlit) for the app: lit there, in every frame."""
    import torch
    from scipy.spatial import cKDTree
    from train_yellow import Flower
    q = torch.load(os.path.join(WORK, "model_sunlit.pt"), weights_only=False)
    g = Flower(q["means"], torch.zeros_like(q["means"]), sh_degree=0)
    for k in Flower.NAMES:
        setattr(g, k, torch.nn.Parameter(q[k], requires_grad=False))
    P, kind, cov, k = g.means.detach().numpy(), q["kind"].numpy(), g.covariances().detach().numpy(), s * 24.0
    # normals: of the relief at that place, finer than the splats' own
    N, at = np.zeros_like(P), np.zeros(len(P), int)
    of = np.zeros(len(S["v"]), int); of[S["tri"].ravel()] = np.repeat(S["kind"], 3)
    for j in range(3):
        own = np.flatnonzero(of == j)
        at[kind == j] = own[cKDTree(S["v"][own]).query(P[kind == j])[1]]
    N = unit(S["n"][at].astype(float))
    # training lets splats sink a little below the surface they stand for, where they would lie in its shadow: back up
    P = P + N * ((S["v"][at] - P) * N).sum(1, keepdims=True).clip(-0.5 / 24, 0.5 / 24)
    rays = Rays(S)
    mm = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], -1)
    base = mm(P * 24.0) - mm(to_view(np.zeros((1, 3))) * 24.0)
    sky = [openness(rays, base, mm(sg * N), 64) for sg in (1, -1)]
    A = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)       # viewer to app
    assert np.abs(to_app(base, s) - P @ A.T * k - (to_app(base[:1], s) - P[:1] @ A.T * k)).max() < 1e-3
    C = A @ cov @ A.T * k * k * 1e4
    u8 = lambda v: np.round(np.clip(v, 0, 1) * 255).astype(np.uint8)
    op = torch.sigmoid(g.opacity_logit).detach().numpy()
    data = [np.array([len(P)], np.uint32), to_app(base, s).astype(np.float32), np.stack([C[:, 0, 0], C[:, 0, 1], C[:, 0, 2], C[:, 1, 1], C[:, 1, 2], C[:, 2, 2]], 1).astype(np.float16),
            u8(np.c_[N @ A.T * 0.5 + 0.5, np.ones(len(P))]), u8(np.c_[g.top.detach().numpy(), op]), u8(np.c_[g.low.detach().numpy(), np.ones(len(P))]),
            np.c_[u8(np.stack(sky, 1)), kind.astype(np.uint8), np.full(len(P), 255, np.uint8)]]
    with open(os.path.join(OUT, "sun/splat.bin.gz"), "wb") as f:
        f.write(gzip.compress(b"".join(q.tobytes() for q in data), 9, mtime=0))
    print(len(P), "splats", os.path.getsize(os.path.join(OUT, "sun/splat.bin.gz")) >> 10, "KB")


def main():
    fr, z, prof = B.Frame(), np.load(os.path.join(WORK, "relief.npz")), np.load(os.path.join(WORK, "albedo.npz"))["profile"]
    fov, s = units(fr)
    S = sunlit_scene()
    rays = Rays(S)
    top, low = np.zeros((HIGH, CELL * len(T), 3), np.uint8), np.zeros((HIGH, CELL * len(T), 3), np.uint8)
    pos, nor, col, uv, tri, n0 = [], [], [], [], [], 0
    for k, p in enumerate(T):
        P = z[f"{p}/P"].astype(float)
        P = P + frame(P)[2] * z[f"{p}/bump"][..., None]
        n, paint = z[f"{p}/n"].astype(float), prof[:, None] + z[f"{p}/veins"]
        P, claw = B.rooted(P)
        n, paint = [np.concatenate([np.repeat(q[:1], claw, 0), q]) for q in (n, paint)]
        H = len(P)
        assert H + 8 <= HIGH
        i, j = [np.unique(np.r_[np.arange(0, m, st), m - 1]) for m, st in ((H, STEP[0]), (TV, STEP[1]))]
        G = P[np.ix_(i, j)]
        gn = frame(G)[2]
        sky = [cv2.resize(openness(rays, G.reshape(-1, 3), (sg * gn).reshape(-1, 3)).reshape(len(i), len(j)).astype(np.float32), (TV, H)) for sg in (1, -1)]
        pad = lambda q: np.pad(q, ((4, HIGH - H - 4), (4, 4), (0, 0)), "edge")
        top[:, k * CELL:(k + 1) * CELL] = pad(np.round((unit(n) * TURN * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8))
        low[:, k * CELL:(k + 1) * CELL] = pad(np.round(np.stack([paint / 2 + 0.5, *sky], -1) * 255).clip(0, 255).astype(np.uint8))
        a, b = [q.ravel() for q in np.meshgrid(np.arange(len(i) - 1), np.arange(len(j) - 1), indexing="ij")]
        w = len(j)
        tri.append(np.concatenate([np.stack([a * w + b, a * w + b + 1, (a + 1) * w + b + 1], 1), np.stack([a * w + b, (a + 1) * w + b + 1, (a + 1) * w + b], 1)]) + n0)
        jj, ii = np.meshgrid(j, i)
        uv.append(np.stack([(jj + 4.5 + k * CELL) / (CELL * len(T)), (ii + 4.5) / HIGH], -1).reshape(-1, 2))
        pos.append(G.reshape(-1, 3)); nor.append(gn.reshape(-1, 3)); col.append(np.ones((G.shape[0] * w, 3)))
        n0 += G.shape[0] * w
    petals = sum(len(q) for q in tri)
    # florets: as in the clean model
    A = load_scene()
    used, inv = np.unique(A["tri"][A["kind"] == 1], return_inverse=True)
    back = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], -1)  # viewer to scene axes
    at = back(A["v"][used] * 24.0)
    shift = (to_view(np.zeros((1, 3)))[0] * 24.0)
    at = at - back(shift[None])
    assert np.abs(to_view(at) - A["v"][used]).max() < 1e-4
    pos.append(at); nor.append(back(A["n"][used])); col.append(A["top"][used]); tri.append(inv.reshape(-1, 3) + n0); n0 += len(used)
    florets = petals + len(tri[-1])
    for name, P, g, wrap, o in grow(height(fr)):                # cup and stem: every other point, normals from all of them
        n, m = P.shape[:2]
        N = normals(P, wrap, o)
        i = np.unique(np.r_[np.arange(0, n, 2), n - 1])
        j = np.arange(0, m, 2) if wrap else np.unique(np.r_[np.arange(0, m, 2), m - 1])
        a, b = [q.ravel() for q in np.meshgrid(np.arange(len(i) - 1), np.arange(len(j) if wrap else len(j) - 1), indexing="ij")]
        w, c = len(j), (b + 1) % len(j)
        tri.append(np.concatenate([np.stack([a * w + b, a * w + c, (a + 1) * w + c], 1), np.stack([a * w + b, (a + 1) * w + c, (a + 1) * w + b], 1)]) + n0)
        for q, v in ((pos, P), (nor, N), (col, g)):
            q.append(v[np.ix_(i, j)].reshape(-1, 3))
        n0 += len(i) * w
    pos, nor, col, tri = [np.concatenate(q) for q in (pos, nor, col, tri)]
    k = len(uv) and sum(len(q) for q in uv)
    sky = np.ones(len(pos)); sky[k:] = openness(rays, pos[k:], unit(nor[k:]), 64)
    uv = np.concatenate(uv + [np.zeros((len(pos) - k, 2))])
    app = to_app(pos, s)
    reach = float(np.abs(app).max())
    data = [np.concatenate([np.round(app / reach * 32767), np.zeros((len(app), 1))], 1).astype(np.int16),
            np.round(np.concatenate([unit(nor) * TURN, sky[:, None]], 1) * 127).astype(np.int8),
            np.round(np.concatenate([srgb(np.clip(col, 0, 1)), np.ones((len(col), 1))], 1) * 255).astype(np.uint8),
            np.round(uv * 65535).astype(np.uint16), tri.astype(np.uint32)]
    out = os.path.join(OUT, "sun")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "flower.bin.gz"), "wb") as f:
        f.write(gzip.compress(b"".join(q.tobytes() for q in data), 9, mtime=0))
    Image.fromarray(np.vstack([top, low])).save(os.path.join(out, "petals.webp"), lossless=True, method=6)
    x0, x1, y0, y1 = SHEET
    edge = to_app(np.array([[x0, y0, 0], [x1, y1, 0]], float), s)
    if os.path.exists(os.path.join(WORK, "model_sunlit.pt")):
        splats(S, s)
    meta = dict(even=evenness(S, rays).round(4).tolist(), vertices=len(pos), triangles=len(tri), petals=petals, florets=florets, reach=reach, unit=float(s), sun=(unit(-fr.sun) * TURN).tolist(),
                SUN=SUN.tolist(), SHADE=SHADE.tolist(), PAINT=PAINT.tolist(), ground=float(PIVOT[2] * s), sheet=[float(v) for v in (edge[0, 0], edge[1, 0], edge[0, 1], edge[1, 1])],
                sky=[float(sky[k:].mean()), float(low[..., 1].mean() / 255)])
    with open(os.path.join(out, "flower.json"), "w") as f:
        json.dump(meta, f)
    print(meta, {n: os.path.getsize(os.path.join(out, n)) for n in os.listdir(out)})


if __name__ == "__main__":
    main()
