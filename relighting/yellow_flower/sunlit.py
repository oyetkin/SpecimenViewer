"""Take the shadows off the petals and keep the sunlight.

    python sunlit.py                    # work/petals.npz -> work/sunlit.npz, work/sunlit.png (under a minute)

Sunlit parts of a petal stay exactly as photographed, grooves, veins and shine included. Shaded parts are found by their
brightness and lifted until they meet the sunlit parts beside them:

1. Shade: green much darker than the sunlit petal. Narrow dark lines are grooves, not shade, and stay.
2. Across the edge of a shadow the step in brightness is dropped; everywhere else the photo's own steps are kept (in the
   shade enlarged, because sky light shows the relief more weakly than sunlight). Adding the steps up again gives the
   petal without the shadow (a Poisson equation in log brightness, as in Finlayson et al. 2002).
3. The colour of a lifted spot is the colour that sunlit petal of the same brightness has in the photos.
"""
import os

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from petal_textures import TU, TV, WORK, T
from build_scene import linear, srgb

GROOVE = 17                                                     # texels of 128: dark lines narrower than this are part of the petal
STEP_GAIN = 1.7


def blur(x, su, sv):
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigmaX=sv, sigmaY=su)


def shade_mask(g, ok, lo, hi):
    """Where a petal lies in shade (wide patches only), 0 or 1."""
    s = blur(g, 1.0, 0.8)
    d = (s < lo + 0.50 * (hi - lo)).astype(np.uint8)
    core = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((9, GROOVE), np.uint8))
    n, lab = cv2.connectedComponents(d, connectivity=4)
    wide = np.zeros_like(d)
    grown = cv2.dilate(core, np.ones((15, 9), np.uint8)) & d
    wide = grown
    n, lab, st, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    for j in range(1, n):
        if st[j, 4] < 250:
            wide[lab == j] = 0
    return wide


def solve(g, D, E, target, gain):
    """Brightness whose steps are those of g outside the edge band E, equal to g in the sun, near `target` in the shade."""
    h, w = g.shape
    idx = np.arange(h * w).reshape(h, w)
    rows, cols, vals, rhs, k = [], [], [], [], 0

    def pairs(a, b, axis):
        nonlocal k
        m = a.size
        i, j = a.ravel(), b.ravel()
        e = np.maximum(E.ravel()[i], E.ravel()[j])
        d = np.maximum(D.ravel()[i], D.ravel()[j])
        step = (g.ravel()[j] - g.ravel()[i]) * np.where(d > 0, gain, 1)
        step = np.where(e > 0, 0, step)
        wt = np.where(e > 0, 0.55 if axis else 1.0, 1.0)        # in the band: smooth, rather along the petal than across
        r = np.arange(k, k + m)
        rows.extend([r, r]); cols.extend([i, j]); vals.extend([-wt, wt]); rhs.append(wt * step)
        k += m
    pairs(idx[:-1], idx[1:], 0)
    pairs(idx[:, :-1], idx[:, 1:], 1)
    lit = (D == 0) & (E == 0)
    dw = np.where(lit, 3.0, np.where(E > 0, 0.004, 0.02)).ravel()
    r = np.arange(k, k + h * w)
    rows.append(r); cols.append(idx.ravel()); vals.append(dw); rhs.append(dw * np.where(lit, g, target).ravel())
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(k + h * w, h * w))
    b = np.concatenate(rhs)
    return spsolve((A.T @ A).tocsc(), A.T @ b).reshape(h, w).astype(np.float32)


def main():
    z = np.load(os.path.join(WORK, "petals.npz"))
    G = {p: np.log(linear(z[p][..., 1] / 255) + 0.004).astype(np.float32) for p in T}
    seen = {p: z[f"{p}/seen"] for p in T}
    allg = np.concatenate([G[p][seen[p]] for p in T])
    lo, hi = np.percentile(allg, 12), np.percentile(allg, 80)
    masks = {p: shade_mask(G[p], seen[p], lo, hi) for p in T}
    # colour of sunlit petal by its brightness
    lg = np.concatenate([G[p][seen[p] & (cv2.dilate(masks[p], np.ones((9, 9), np.uint8)) == 0)] for p in T])
    lc = np.concatenate([linear(z[p] / 255)[seen[p] & (cv2.dilate(masks[p], np.ones((9, 9), np.uint8)) == 0)] for p in T])
    grid = np.linspace(lo, hi + 0.35, 24)
    k = np.digitize(lg, grid)
    lut = np.array([np.median(lc[k == j], 0) if (k == j).sum() > 40 else [np.nan] * 3 for j in range(1, 24)])
    mid = 0.5 * (grid[1:] + grid[:-1])
    good = np.isfinite(lut[:, 0])
    med = np.median(lg)
    print(f"shade {np.exp(lo):.3f}, sun {np.exp(hi):.3f}, usual in the sun {np.exp(med):.3f} (green, linear)")
    out = dict(lut_g=mid[good], lut=lut[good], med=med)
    hf = lambda x: x - blur(x, 6, 3)
    pics = []
    for p in T:
        g, D = G[p].copy(), masks[p]
        unseen = (~seen[p]).astype(np.uint8)
        E = cv2.dilate(D, np.ones((11, 9), np.uint8)) - cv2.erode(D, np.ones((7, 5), np.uint8), borderValue=1)
        E = np.maximum(E, unseen)
        lit = (D == 0) & (E == 0)
        own = np.median(g[lit]) if lit.sum() > 1500 else med
        own = np.clip(own, med - 0.12, med + 0.12)
        sh = (D > 0) & (E == 0)
        a = np.median(g[sh]) if sh.sum() > 100 else lo
        target = np.where(D > 0, own + STEP_GAIN * (blur(g, 3, 2) - a), g).clip(own - 0.6, own + 0.15)
        new = solve(g, D, E, target, STEP_GAIN)
        new = np.minimum(new, hi + 0.22)
        change = np.clip(blur(((D > 0) | (E > 0)).astype(np.float32), 1.2, 1.0), 0, 1)
        col = np.stack([np.interp(new, mid[good], lut[good][:, c]) for c in range(3)], -1)
        col[..., 1] = np.exp(new) - 0.004
        c0 = linear(z[p] / 255)
        rgb = c0 * (1 - change[..., None]) + col * change[..., None]
        out |= {f"{p}/rgb": rgb.astype(np.float32), f"{p}/log": new, f"{p}/change": change.astype(np.float32), f"{p}/shade": D}
        pics.append(np.vstack([z[p] / 255, np.repeat((D * 0.6 + 0.4 * (E > 0))[..., None], 3, 2), srgb(rgb)])[:, ::1])
    np.savez_compressed(os.path.join(WORK, "sunlit.npz"), **out)
    from PIL import Image
    row = lambda k: np.hstack([np.pad(q[k * TU:(k + 1) * TU][::-1], ((0, 8), (0, 8), (0, 0))) for q in pics])
    Image.fromarray((np.vstack([row(0), row(1), row(2)]).clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(WORK, "sunlit.png"))


if __name__ == "__main__":
    main()
