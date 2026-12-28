"""Sharpen the fitted paint with detail from the photographs (veins, creases, hairs).

The fit averages every view, so its colours are right but soft. Here every texel looks up the frames that
see it (depth buffer), strongly prefers the ones that are square-on and in focus, and only the fine
detail of that picture is multiplied onto the fitted colour (at 40% on the mount, whose detail is mostly
highlights and shadows that the Blender lamps make again).
"""
import os

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .surfaces import ScanView


def texture_size(name, info):
    if name == "mount":
        return 1536, 640
    u, v = info["size"]                                     # rig units; about 1.5 texels per scan pixel
    f = lambda s: int(np.clip(round(s * 420 / 16) * 16, 32, 512))
    return f(u), f(v)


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


def bake(work, every=6):
    fit = dict(np.load(os.path.join(work, "fit.npz")))
    frames = np.load(os.path.join(work, "scan.npz"))["frames"]
    sv = ScanView(fit)
    size, samples, acc = {}, {}, {}
    for n in sv.names:
        size[n] = mu, mv = texture_size(n, sv.info[n])
        samples[n] = sv.samples(fit, n, mu, mv)
        acc[n] = np.zeros((2, mu * mv, 4))
    for k in range(0, len(frames), every):
        im = frames[k].astype(np.float32) / 255
        logim = np.log(im + 0.03)
        det = logim - cv2.GaussianBlur(logim, (0, 0), 6)
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        foc = cv2.GaussianBlur(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 0.8), cv2.CV_32F) ** 2, (0, 0), 6)
        foc = np.sqrt(foc / (np.percentile(foc, 99) + 1e-9))
        depth, label = sv.buffers(k)
        edge = cv2.erode((label >= 0).astype(np.uint8), np.ones((5, 5), np.uint8))
        same = np.ones_like(label, bool)                        # stay off the borders between parts
        for dy, dx in ((0, 3), (3, 0), (0, -3), (-3, 0)):
            same &= np.roll(label, (dy, dx), (0, 1)) == label
        ok = (edge > 0) & same & (im.max(2) > 0.05)
        for i, n in enumerate(sv.names):
            x, y, z, c = sv.project(*samples[n], k)
            xi, yi = np.clip(x.astype(int), 0, im.shape[1] - 1), np.clip(y.astype(int), 0, im.shape[0] - 1)
            vis = ok[yi, xi] & (z < depth[yi, xi] + 0.015) & (label[yi, xi] // 2 == i)
            d = cv2.remap(det, (x - 0.5).astype(np.float32).reshape(size[n]), (y - 0.5).astype(np.float32).reshape(size[n]),
                          cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)
            w = vis * (np.abs(c) ** 2 * (foc[yi, xi] + 0.05)) ** 5
            for side in (0, 1):
                ws = w * ((c > 0) == (side == 0))
                acc[n][side, :, :3] += ws[:, None] * d
                acc[n][side, :, 3] += ws
    out = {}
    for n in sv.names:
        mu, mv = size[n]
        info = sv.info[n]
        base = fit[f"{n}/albedo"].astype(np.float32)
        sheet = info["shape"] == "blade" and min(mu, mv) >= 64
        tex, share = [], []
        for side in (0, 1):
            b = cv2.resize(base[side].transpose(1, 2, 0), (mv, mu), interpolation=cv2.INTER_CUBIC)
            w = acc[n][side, :, 3:]
            seen = (w.reshape(mu, mv) > 1e-9).astype(np.float32)
            share.append(seen.mean())
            if info["shape"] != "blade" and side == 1:          # the inside of a closed body is never seen
                tex.append(tex[0])
                continue
            blade = rim(mu, mv) if sheet else np.ones((mu, mv), np.float32)
            if sheet and info["kind"] == "petal":
                good = cv2.erode(seen * (blade == 1), np.ones((9, 9), np.uint8))
                b = extend(b, good > 0, fill(b, good if good.mean() > 0.02 else seen))
            else:
                b = fill(b, seen)
            d = np.where(w > 1e-9, acc[n][side, :, :3] / np.maximum(w, 1e-12), 0).reshape(mu, mv, 3)
            soft = cv2.GaussianBlur(seen, (0, 0), 4)[..., None]
            d = np.clip(d, -0.5, 0.5) * (0.4 if n == "mount" else 1.0) * np.clip(2 * soft - 1, 0, 1) * blade[..., None]
            tex.append(np.clip(b * np.exp(d), 0, 255).astype(np.uint8).transpose(2, 0, 1))
        if info["shape"] != "blade":
            tex[1] = tex[0]
        print(f"  {n}: {share[0]:.0%} of the outside" + (f", {share[1]:.0%} of the inside" if info["shape"] == "blade" else "") + " photographed")
        out[n] = np.stack(tex)
    np.savez_compressed(os.path.join(work, "textures.npz"), **out)
