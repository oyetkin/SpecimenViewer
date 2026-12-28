"""The fine shape of the petals, read from the sunlight on them.

    python relief.py                    # work/petals.npz, sunlit.npz -> work/relief.npz, work/relief.png (about a minute)

The sun stood only 18 degrees high, so the smallest slope shows as light or dark. For every petal a relief is found that,
lit by that sun, gives the brightness the photos show wherever no shadow fell:

    brightness = paint x (light in the shade + sun x cosine of the angle between surface and sun)

Paint is one yellow for all petals plus a slow change from base to tip. Dark parts are of two kinds. Where nothing stands
in the way of the sun, the petal itself is turned away: the relief has to slope that much. Where another petal or the disc
is in the way it is a cast shadow, and only the faint steps inside it are used.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

from petal_textures import HERE, REF, TU, TV, WORK, B, T, petal_points
from build_scene import linear, srgb
from scene import CAMERA, Rays, calm, load_scene, to_view

cv2.setNumThreads(0)

SUN = np.array([2.12, 2.36, 2.3])                               # strength, against sunlit paper = 1
SHADE = np.array([0.345, 0.214, 0.14])                          # what still reaches a petal in the shade: sky, and light from other petals
PAINT = np.array([0.90, 0.66, 0.0040])


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def frame(P):
    """Tangents (mm per texel) and upward normal of a sheet of points."""
    a, b = np.gradient(P, axis=0), np.gradient(P, axis=1)
    n = unit(np.cross(a, b))
    return a, b, n * np.where(n[..., 2:] < 0, -1, 1)


def raised(P, h):
    return P + frame(P)[2] * h[..., None]


def cast(rays, P, n, l):
    """Is something in the way of the sun, further off than the petal's own folds?"""
    o = to_view(P + n * 0.05).reshape(-1, 3).astype(np.float32)
    d = to_view(l + np.array([0, 0, 9.0])).reshape(1, 3) * 24
    d = np.repeat(d / np.linalg.norm(d), len(o), 0).astype(np.float32)
    q = rays.scene.run(o + d * (1.3 / 24), d, output=1)
    return (q["primID"] >= 0).reshape(P.shape[:2])


def solve(P, l, goal, w, turned, rounds=5):
    H, W = P.shape[:2]
    a, b, n = frame(P)
    la, lb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1) + 1e-4
    la, lb = np.maximum(la, 0.01), np.maximum(lb, 0.004)
    nl, al, bl = n @ l, (a @ l) / la, (b @ l) / lb
    ix = np.arange(H * W).reshape(H, W)
    I = sp.identity(H * W, format="csr")
    d1 = lambda m: sp.diags([-0.5, 0.5], [-1, 1], shape=(m, m)).tolil()

    def diff(m):
        D = d1(m); D[0, 0], D[0, 1], D[-1, -1], D[-1, -2] = -1, 1, 1, -1
        return D.tocsr()
    Du = sp.diags(1 / la.ravel()) @ sp.kron(diff(H), sp.identity(W))
    Dv = sp.diags(1 / lb.ravel()) @ sp.kron(sp.identity(H), diff(W))
    Suu, Svv = sp.kron(sp.diags([1, -2, 1], [0, 1, 2], shape=(H - 2, H)), sp.identity(W)), sp.kron(sp.identity(H), sp.diags([1, -2, 1], [0, 1, 2], shape=(W - 2, W)))
    # stiffness: slopes may change quickly across a petal, slowly along it. In units of slope per texel
    R = [(Suu / 0.045 * 1.3), (Svv / 0.040 * 0.16), Du * 0.02, Dv * 0.03, I * 0.002]
    RR = sum((r.T @ r) for r in R)
    h = np.zeros(H * W)
    for k in range(rounds):
        hu, hv = (Du @ h).reshape(H, W), (Dv @ h).reshape(H, W)
        s = np.sqrt(1 + hu**2 + hv**2)
        now = (nl - hu * al - hv * bl) / s
        ww = np.where(turned, 0.4 * w, w)
        J = sp.diags((ww / s).ravel()) @ (sp.diags(-al.ravel()) @ Du + sp.diags(-bl.ravel()) @ Dv)
        r = (ww * (goal - now)).ravel() + J @ h
        h = spsolve((J.T @ J + RR).tocsc(), J.T @ r)
    hu, hv = (Du @ h).reshape(H, W), (Dv @ h).reshape(H, W)
    s = np.sqrt(1 + hu**2 + hv**2)
    N = unit(n - hu[..., None] * a / la[..., None] - hv[..., None] * b / lb[..., None])
    return h.reshape(H, W).astype(np.float32), N.astype(np.float32), (nl - hu * al - hv * bl) / s


def petal(p):
    z, lit = np.load(os.path.join(WORK, "petals.npz")), np.load(os.path.join(WORK, "sunlit.npz"))
    prof = np.load(os.path.join(WORK, "albedo.npz"))["profile"]
    fr, s, coarse = B.Frame(), np.load(os.path.join(B.HERE, "fit/shape.npz")), B.load_relief()
    CAMERA[0] = np.array(fr.camera(REF))[:3, 3]
    l = -fr.sun
    rays = Rays(load_scene())
    u = 1 - (1 - np.linspace(0, 1, TU)) ** 1.15
    out = {}
    P = calm(petal_points(fr, s, coarse, p)[1], u)
    P = savgol_filter(savgol_filter(P, 81, 3, axis=0), 21, 2, axis=1)            # the fitted outline has small kinks that sunlight would show
    g = linear(z[p][..., 1] / 255).astype(np.float32)
    paint = PAINT[1] * np.exp(prof)[:, None]
    seen, D = z[f"{p}/seen"], lit[f"{p}/shade"] > 0
    n = frame(P)[2]
    c = cast(rays, P, n, l)
    c = cv2.dilate(cv2.morphologyEx(c.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))), np.ones((25, 13), np.uint8)) > 0
    goal = (g / paint - SHADE[1]) / SUN[1]
    rim = cv2.dilate(D.astype(np.uint8), np.ones((9, 7))) - cv2.erode(D.astype(np.uint8), np.ones((7, 5)))
    dark = goal < 0.05
    # one verdict per stretch of petal: patches of both kinds next to each other would leave blotches
    k = (D | dark).astype(np.float32)
    even = lambda q: cv2.GaussianBlur(q, (0, 0), sigmaX=45, sigmaY=38)
    c = even(c * k) > 0.5 * even(k) + 1e-6
    shadow = c & (D | (rim > 0))                            # cast: something stands there, and the photo is dark
    turned = dark & ~shadow
    lg = np.log(g + 0.004)
    fine = lg - cv2.GaussianBlur(lg, (0, 0), sigmaX=7, sigmaY=14)
    goal = np.where(shadow, 0.29 * (1 + 2.0 * np.clip(fine, -0.25, 0.25)), goal)
    even = cv2.GaussianBlur(np.maximum(goal, -0.05).astype(np.float32), (0, 0), sigmaX=2, sigmaY=14)
    goal = np.where(turned, np.where(even < 0.03, -0.06, even), goal)            # turned away: how far does not show, so evenly
    w = np.where(shadow, 0.10, 1.0)
    w = np.where(shadow & (rim > 0), 0.0, w)
    near = distance_transform_edt(~seen, return_distances=False, return_indices=True)       # base and rim, which the photos do not show clearly
    goal, w = np.where(seen, goal, goal[tuple(near)]), np.where(seen, w, 0.25 * w[tuple(near)])
    h, N, got = solve(P, l, goal, w, turned)
    out |= {f"{p}/h": h, f"{p}/n": N, f"{p}/shadow": shadow, f"{p}/P": P.astype(np.float32)}
    # what goes into the shape: the relief without its lean and broad bend, which parallax knows better, and never more than half a millimetre
    x, y = np.meshgrid(np.linspace(-1, 1, TV), np.linspace(-1, 1, TU))
    Q = np.stack([x**0, x, y, x * y, y**2, y**3], -1).reshape(-1, 6)
    k = seen.ravel()
    flat = h - (Q @ np.linalg.lstsq(Q[k], h.ravel()[k], rcond=None)[0]).reshape(h.shape)
    out[f"{p}/bump"] = (0.45 * np.tanh(flat / 0.45) * np.clip(np.minimum(u, 1 - u) / 0.08, 0, 1)[:, None]).astype(np.float32)
    sim = paint * (SHADE[1] + SUN[1] * np.maximum(got, 0))
    # what the relief cannot explain at a fine scale (veins, thin folds) goes into the paint, without the shadows' edges
    lost = np.log((g + 0.01) / (np.where(shadow, paint * SHADE[1], sim) + 0.01))
    k = (seen & ~(rim > 0)).astype(np.float32) * (0.15 + 0.85 * (np.abs(lost) < 0.5)) + 1e-4
    mean = lambda q, a, b: cv2.GaussianBlur((q * k).astype(np.float32), (0, 0), sigmaX=a, sigmaY=b) / cv2.GaussianBlur(k, (0, 0), sigmaX=a, sigmaY=b)
    veins = (np.clip(mean(lost, 0.7, 1.5) - mean(lost, 10, 30), -0.22, 0.22) * np.clip(cv2.GaussianBlur(k, (0, 0), 2) * 1.3, 0, 1)).astype(np.float32)
    out[f"{p}/veins"] = veins
    sim = np.where(shadow, paint * SHADE[1], sim) * np.exp(veins)
    k = seen & ~(rim > 0)
    err = ((srgb(sim) - srgb(g)) ** 2)[k]
    pic = np.vstack([srgb(g), srgb(np.clip(g * 0 + 0.21 * np.exp(2 * veins), 0, 1)), srgb(sim), np.clip(0.5 + h / 1.2, 0, 1)])
    print(p, "relief", np.percentile(h, [2, 98]).round(2), "mm; slopes up to", np.degrees(np.arccos(np.clip((N * n).sum(-1), -1, 1)))[k].max().round(), "deg", flush=True)
    return out, pic, err


def main():
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(petal, T))
    out, pics, err = {k: v for q in done for k, v in q[0].items()}, [q[1] for q in done], [q[2] for q in done]
    e = np.sqrt(np.mean(np.concatenate(err)))
    print(f"sunlit petal, simulated against photographed: {-20 * np.log10(e):.1f} dB")
    np.savez_compressed(os.path.join(WORK, "relief.npz"), **out)
    from PIL import Image
    row = lambda k: np.hstack([np.pad(q[k * TU:(k + 1) * TU][::-1], ((0, 8), (0, 8))) for q in pics])
    Image.fromarray((np.vstack([row(k) for k in range(4)]).clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(WORK, "relief.png"))


if __name__ == "__main__":
    main()
