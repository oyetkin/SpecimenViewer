"""The disc of the flower: merged over all photos and evened out.

    python disc.py                      # work/disc.npz (seconds)
"""
import os

import cv2
import numpy as np

from petal_textures import DISC, REF, WORK, B, C, F, load, rot


def disc_picture(ims, R, t):
    """The disc merged over all photos, evened out: broad light replaced by what is usual at that distance from the middle,
    dark gaps between the florets made lighter by half."""
    acc, size = [], 200
    r0 = (np.array(DISC) - C) / F
    ray = np.array([*r0, 1.0])
    fr = B.Frame()
    X = ray * ((1 - 0.10) / (ray @ fr.paper))
    base = cv2.getRectSubPix(ims[REF], (size, size), tuple(map(float, DISC))).astype(np.float32)
    g0, at = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), []
    for i, im in enumerate(ims):
        q = R[i] @ X + t[i]
        q = F * q[:2] / q[2] + C
        p = cv2.getRectSubPix(im, (size + 24, size + 24), tuple(map(float, q))).astype(np.float32)
        m = cv2.matchTemplate(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), g0[30:-30, 30:-30], cv2.TM_CCOEFF_NORMED)
        y, x = np.unravel_index(m.argmax(), m.shape)
        if 0 < x < m.shape[1] - 1 and 0 < y < m.shape[0] - 1:
            fx = 0.5 * (m[y, x - 1] - m[y, x + 1]) / (m[y, x - 1] - 2 * m[y, x] + m[y, x + 1])
            fy = 0.5 * (m[y - 1, x] - m[y + 1, x]) / (m[y - 1, x] - 2 * m[y, x] + m[y + 1, x])
            x, y = x + fx, y + fy
        q = q + [x - 42, y - 42]
        at.append(q)
        acc.append(cv2.getRectSubPix(im, (size, size), tuple(map(float, q))))
    lin = B.linear(np.median(acc, 0) / 255).astype(np.float32) + 0.003
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    r = np.hypot(xx, yy)
    g = np.log(lin)
    w = (r < 78).astype(np.float32)
    blur = lambda x, s: cv2.GaussianBlur(x * w[..., None], (0, 0), s) / (cv2.GaussianBlur(w, (0, 0), s)[..., None] + 1e-3)
    broad = blur(g, 9)
    ring = np.zeros_like(broad)
    k = np.clip(r / 6, 0, 13).astype(int)
    rows = np.array([np.percentile(broad[k == j], 80, axis=0) for j in range(14)])
    for c in range(3):
        ring[..., c] = np.interp(r / 6 - 0.5, np.arange(14), cv2.GaussianBlur(rows[:, c:c + 1], (1, 7), 1.5)[:, 0])
    d = g - broad
    lum = d[..., 1:2]
    d = np.where(lum < 0, 0.5, 0.75) * d
    out = np.exp(ring + 0.12 + np.clip(d, -0.55, 0.3))
    out[..., 0] = np.maximum(out[..., 0], out[..., 1] * 1.25)   # the photo's red is burnt out in the sun
    return np.minimum(out, 0.93), np.array(at)


def floret_colours(fl):
    """One colour per floret out of that picture. The assumed ones at the rim get what is usual at their distance from the middle."""
    pic = np.load(os.path.join(WORK, "disc.npz"))["picture"]
    size = len(pic)
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    d = fl[:, :2] - DISC
    out = []
    for (x, y), k, r in zip(d, fl[:, 2], fl[:, 3]):
        spot = np.hypot(xx - x, yy - y) < max(0.8 * r, 2.5)
        ring = np.abs(np.hypot(xx, yy) - min(np.hypot(x, y), 66)) < 3
        a = np.percentile(pic[ring], 65, axis=0)
        b = np.percentile(pic[spot], 65, axis=0) if np.hypot(x, y) < 64 else a
        out.append(0.5 * a + 0.5 * b)
    return np.array(out)


if __name__ == "__main__":
    ims, _ = load()
    fr = B.Frame()
    picture, at = disc_picture(ims, rot(fr.w), fr.t)
    np.savez_compressed(os.path.join(WORK, "disc.npz"), picture=picture, at=at)
    from PIL import Image
    Image.fromarray((np.hstack([cv2.getRectSubPix(ims[REF], (200, 200), tuple(map(float, DISC))) / 255, B.srgb(picture)]) * 255).astype(np.uint8)).resize((1200, 600)).save(os.path.join(WORK, "disc.png"))
