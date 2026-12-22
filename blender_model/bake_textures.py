"""Sharpen the fitted paint with detail from the photographs (veins, creases, hairs).

    python bake_textures.py --fit fit/purple_flower.npz --out fit/textures.npz

The fit averages every view, so its colours are right but soft. Here every texel looks up the
frames that see it (depth buffer), strongly prefers the ones that are square-on and in focus, and
only the fine detail of that picture is multiplied onto the fitted colour (at 40% on the putty,
whose detail is mostly highlights and shadows that the Blender lamps make again).
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from surfaces import ScanView, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = {"petal": (384, 480), "sepal": (384, 480), "putty": (1536, 512), "tube": (256, 192), "stem": (128, 160)}


def fill(img, seen):
    """Spread the colour of photographed texels over the ones no photo shows clearly (the fit leaves
    those grey or tinted by the backdrop), from the nearest neighbours outwards."""
    if seen.mean() < 0.02:
        return img
    out, have = img * 0, seen * 0
    for s in (2, 5, 12, 30, 80, 200):
        w = cv2.GaussianBlur(seen, (0, 0), s)
        c = cv2.GaussianBlur(img * seen[..., None], (0, 0), s) / np.maximum(w, 1e-6)[..., None]
        a = np.clip(w / 0.25, 0, 1) * (1 - have)
        out, have = out + c * a[..., None], have + a
    out = out + (img * seen[..., None]).sum((0, 1)) / seen.sum() * (1 - have)[..., None]
    keep = np.clip(2 * cv2.GaussianBlur(seen, (0, 0), 3) - 1, 0, 1)[..., None]
    return img * keep + out * (1 - keep)


def rim(mu, mv, start=0.06, ramp=0.06):
    """1 on the blade of a petal, falling to 0 over its outer edge. The fitted outline runs
    slightly past the real one there, so photos show backdrop or a highlight instead of petal."""
    u = (np.arange(mu) + 0.5) / mu
    edge = np.minimum(np.minimum(u, 1 - u)[:, None], 1 - (np.arange(mv) + 0.5)[None] / mv)
    return np.clip((edge - start) / max(ramp, 1e-6), 0, 1).astype(np.float32)


def extend(img, good, far):
    """Continue the paint of the good texels straight outwards, softer with distance, until it
    becomes the broad average `far` about 100 texels away."""
    if good.mean() < 0.02:
        return far
    dist, (iy, ix) = distance_transform_edt(~good, return_indices=True)
    near = img[iy, ix]
    out = near
    for s, d in ((2, 4), (6, 16), (14, 45)):
        t = np.clip(dist / d, 0, 1)[..., None].astype(np.float32)
        out = out * (1 - t) + cv2.GaussianBlur(near, (0, 0), s) * t
    t = np.clip((dist - 40) / 60, 0, 1)[..., None].astype(np.float32)
    return out * (1 - t) + far * t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", default=os.path.join(HERE, "fit/purple_flower.npz"))
    p.add_argument("--frames", default=os.path.join(HERE, "../examples/360_scan_purple_flower"))
    p.add_argument("--every", type=int, default=6)
    p.add_argument("--out", default=os.path.join(HERE, "fit/textures.npz"))
    a = p.parse_args()
    fit = dict(np.load(a.fit))
    sv = ScanView(fit)
    files = sorted(f for f in os.listdir(a.frames) if f.startswith("Frame"))[::-1]
    names = [n for n in sv.names if sv.info[n]["kind"] in SIZE]
    T, acc = {}, {}
    for n in names:
        mu, mv = SIZE[sv.info[n]["kind"]]
        per = sv.info[n]["periodic"]
        us = np.arange(mu) / mu if per else (np.arange(mu) + 0.5) / mu
        P, N = evaluate(fit[f"{n}/cp"].astype(float), per, us, (np.arange(mv) + 0.5) / mv)
        N = N * sv.info[n]["flip"] / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12)
        T[n] = (P.reshape(-1, 3), N.reshape(-1, 3))
        acc[n] = np.zeros((2, mu * mv, 4))
    for k in range(0, len(files), a.every):
        im = np.asarray(Image.open(os.path.join(a.frames, files[k])).convert("RGB"), np.float32) / 255
        logim = np.log(im + 0.03)
        low = cv2.GaussianBlur(logim, (0, 0), 6)
        det = logim - low
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        foc = cv2.GaussianBlur(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 0.8), cv2.CV_32F) ** 2, (0, 0), 6)
        foc = np.sqrt(foc / (np.percentile(foc, 99) + 1e-9))
        depth, label = sv.buffers(k)
        edge = cv2.erode((label >= 0).astype(np.uint8), np.ones((5, 5), np.uint8))
        same = np.ones_like(label, bool)                        # stay off the borders between parts
        for dy, dx in ((0, 3), (3, 0), (0, -3), (-3, 0)):
            same &= np.roll(label, (dy, dx), (0, 1)) == label
        ok = (edge > 0) & same & (im.max(2) > 0.05)
        for n in names:
            x, y, z, c = sv.project(*T[n], k)
            xi, yi = np.clip(x.astype(int), 0, im.shape[1] - 1), np.clip(y.astype(int), 0, im.shape[0] - 1)
            vis = ok[yi, xi] & (z < depth[yi, xi] + 0.015) & (label[yi, xi] // 2 == sv.names.index(n))
            d = cv2.remap(det, (x - 0.5).astype(np.float32).reshape(SIZE[sv.info[n]["kind"]]),
                          (y - 0.5).astype(np.float32).reshape(SIZE[sv.info[n]["kind"]]),
                          cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)
            w = vis * (np.abs(c) ** 2 * (foc[yi, xi] + 0.05)) ** 5
            for side in (0, 1):
                ws = w * ((c > 0) == (side == 0))
                acc[n][side, :, :3] += ws[:, None] * d
                acc[n][side, :, 3] += ws
    out = {}
    for n in names:
        mu, mv = SIZE[sv.info[n]["kind"]]
        base = fit[f"{n}/albedo"].astype(np.float32)
        tex = []
        for side in (0, 1):
            b = cv2.resize(base[side].transpose(1, 2, 0), (mv, mu), interpolation=cv2.INTER_CUBIC)
            w = acc[n][side, :, 3:]
            photographed = (w.reshape(mu, mv) > 1e-9).astype(np.float32)
            blade = rim(mu, mv) if sv.info[n]["kind"] == "petal" else np.ones((mu, mv), np.float32)
            if sv.info[n]["kind"] == "petal":
                good = photographed * (blade == 1)
                if side == 1:       # the inside is blue: grey towards the edge is backdrop the fit let in
                    grey = 1 - b.min(2) / np.maximum(b.max(2), 1) < 0.4
                    good *= 1 - grey * (rim(mu, mv, 0.35, 0) == 0)
                good = cv2.erode(good, np.ones((9, 9), np.uint8))
                b = extend(b, good > 0, fill(b, good if good.mean() > 0.02 else photographed))
            else:
                b = fill(b, photographed)
            d = np.where(w > 1e-9, acc[n][side, :, :3] / np.maximum(w, 1e-12), 0).reshape(mu, mv, 3)
            seen = cv2.GaussianBlur((w.reshape(mu, mv) > 1e-9).astype(np.float32), (0, 0), 4)[..., None]
            print(f"{n:10s} {'inner' if side else 'outer'}: {(w > 1e-9).mean():.0%} of the surface photographed")
            d = np.clip(d, -0.5, 0.5) * (0.4 if n == "putty" else 1.0) * np.clip(2 * seen - 1, 0, 1) * blade[..., None]
            tex.append(np.clip(b * np.exp(d), 0, 255).astype(np.uint8).transpose(2, 0, 1))
        out[n] = np.stack(tex)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
