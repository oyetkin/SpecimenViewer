"""Merge the 288 photos into one clean picture of each petal, laid out flat.

    python petal_textures.py            # writes work/petals.npz (about a minute)

Every petal of the fitted model is a sheet with coordinates u (base to tip) and v (edge to edge). Each photo is looked up
at the places where the sheet should be seen, shifted by the pixel or two that the petal had sagged by then, and the median is kept.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../yellow_flower"))
import build_scene as B                                                      # noqa: E402
from cameras import REF, C, F, load, rot                                     # noqa: E402
from petals import DISC, ON_TOP, T, inverse, yellowness                      # noqa: E402

TU, TV = 448, 128
WORK = os.path.join(HERE, "work")


def petal_points(fr, s, relief, p):
    """Points of the petal's sheet in the camera frame of the middle photo [TU, TV, 3], and in the scene (mm)."""
    P = B.petal_grid(fr, s, p, mu=TU, mv=TV, relief=relief.get(p))[0]
    return ((P + fr.o) / fr.mm) @ fr.A, P


def pixels(X, R, t):
    q = X.reshape(-1, 3) @ R.T + t
    return (F * q[:, :2] / q[:, 2:] + C).reshape(X.shape[:2] + (2,)).astype(np.float32)


def look(im, q, d=(0, 0), how=cv2.INTER_LINEAR):
    return cv2.remap(im, q[..., 0] + np.float32(d[0]), q[..., 1] + np.float32(d[1]), how)


def shift(im, q, g0, w, rounds=4):
    """How far (photo pixels) the petal has moved from where the model puts it: Lucas-Kanade on the whole petal."""
    Ju, Jv = np.gradient(q, axis=0), np.gradient(q, axis=1)
    det = Ju[..., 0] * Jv[..., 1] - Ju[..., 1] * Jv[..., 0]
    det = np.where(np.abs(det) < 1e-3, 1e9, det)
    d = np.zeros(2)
    for _ in range(rounds):
        g = look(im, q, d)[..., 1]
        gu, gv = np.gradient(cv2.GaussianBlur(g, (0, 0), 1.5))
        gx, gy = (gu * Jv[..., 1] - gv * Ju[..., 1]) / det, (gv * Ju[..., 0] - gu * Jv[..., 0]) / det
        e = g0 * ((g * w).sum() / (g0 * w).sum()) - g
        k = w / (1 + (e / 12) ** 2)
        A = [[(k * gx * gx).sum() + 1e-3, (k * gx * gy).sum()], [(k * gx * gy).sum(), (k * gy * gy).sum() + 1e-3]]
        d += np.clip(np.linalg.solve(A, [(k * gx * e).sum(), (k * gy * e).sum()]), -2, 2)
    return d


def main():
    os.makedirs(WORK, exist_ok=True)
    ims, _ = load()
    fl = [i.astype(np.float32) for i in ims]
    fr, s, relief = B.Frame(), np.load(os.path.join(B.HERE, "fit/shape.npz")), B.load_relief()
    R, t = rot(fr.w), fr.t
    covered = {p: np.zeros((B.H, B.W), np.uint8) for p in T}
    for up, low in ON_TOP:
        covered[low] |= np.isfinite(inverse((s[f"{up}/left"], s[f"{up}/right"]), B.W, B.H)[..., 0]).astype(np.uint8)
    out, w = {}, np.outer(np.hanning(TU), np.hanning(TV)).astype(np.float32)
    for p in T:
        X, _ = petal_points(fr, s, relief, p)
        q0 = pixels(X, R[REF], t[REF])
        g0 = look(fl[REF], q0, how=cv2.INTER_CUBIC)[..., 1]
        d, stack = np.zeros((len(ims), 2), np.float32), np.zeros((len(ims), TU, TV, 3), np.uint8)
        for i in range(len(ims)):
            q = pixels(X, R[i], t[i])
            d[i] = shift(fl[i], q, g0, w)
            stack[i] = look(fl[i], q, d[i], cv2.INTER_CUBIC).clip(0, 255)
        tex = np.median(stack, 0).astype(np.float32)
        hidden = look(cv2.dilate(covered[p], np.ones((9, 9), np.uint8)), q0, how=cv2.INTER_NEAREST) > 0
        seen = ~hidden & (yellowness(tex) > 0.93) & (np.hypot(*(q0 - DISC).transpose(2, 0, 1)) > 82)
        seen[:, :5] = seen[:, -5:] = False                      # the rim mixes with what is behind it
        out |= {p: tex, f"{p}/seen": cv2.erode(seen.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, f"{p}/shift": d}
        print(p, "moved by up to", np.abs(d - d[REF]).max(0).round(1), "px; usable", seen.mean().round(2), flush=True)
    np.savez_compressed(os.path.join(WORK, "petals.npz"), **out)


if __name__ == "__main__":
    main()
