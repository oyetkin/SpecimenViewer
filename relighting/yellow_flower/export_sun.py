"""The flower for a live, movable sun: writes multimodal_vr_app/yellow/sun/ (after relief.py and albedo.npz; about a minute).

    python export_sun.py

flower.bin.gz  vertices (place, normal, paint, how open to the sky on either side) and triangles
petals.webp    all petals side by side. Upper half: normals of the fine relief. Lower half: paint, openness above, openness below
"""
import gzip
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

from petal_textures import TU, TV, WORK, B, T
from build_scene import srgb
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
    meta = dict(vertices=len(pos), triangles=len(tri), petals=petals, florets=florets, reach=reach, unit=float(s), sun=(unit(-fr.sun) * TURN).tolist(),
                SUN=SUN.tolist(), SHADE=SHADE.tolist(), PAINT=PAINT.tolist(), ground=float(PIVOT[2] * s), sheet=[float(v) for v in (edge[0, 0], edge[1, 0], edge[0, 1], edge[1, 1])],
                sky=[float(sky[k:].mean()), float(low[..., 1].mean() / 255)])
    with open(os.path.join(out, "flower.json"), "w") as f:
        json.dump(meta, f)
    print(meta, {n: os.path.getsize(os.path.join(out, n)) for n in os.listdir(out)})


if __name__ == "__main__":
    main()
