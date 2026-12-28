"""Take the light out of the petals.

    python delight.py                   # work/petals.npz -> work/albedo.npz (seconds)

1. The merged picture of a petal is split into broad light and shade (kept sharp at the edges of shadows) and fine detail.
   The light and shade is thrown away.
2. What a shadow edge leaves behind in the detail is cut out and filled along the petal, the way its veins run.
3. The slow change of colour from base to tip is what the 15 petals have in common. They point in 15 directions, so the
   sun meets each one differently, and what does not depend on the direction is not light.
"""
import os

import cv2
import numpy as np

from petal_textures import TU, TV, WORK, T
from build_scene import linear, srgb

BASE = np.array([0.90, 0.66, 0.0040])                           # linear colour of the petals, from ../../yellow_flower (sunlit parts against sunlit paper)


def blur(x, su, sv):
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigmaX=sv, sigmaY=su)


def masked(x, w, su, sv, eps=1e-3):
    b = blur(w, su, sv)
    return blur(x * w, su, sv) / (b + eps), b


def split(g, calm):
    """Broad light of every calm patch by itself: smoothing never reaches across the edge of a shadow."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(calm.astype(np.uint8), connectivity=4)
    L, keep = np.zeros_like(g), np.zeros_like(g)
    for j in range(1, n):
        if st[j, 4] < 150:
            continue
        m = (lab == j).astype(np.float32)
        x = g
        for su, sv in ((30, 7), (12, 5)):                       # second pass takes out what the first left at the rims
            x = x - masked(x, m, su, sv, 1e-6)[0]
        L += m * (g - x)
        keep += m
    return L, keep


def main():
    z = np.load(os.path.join(WORK, "petals.npz"))
    parts = {}
    for p in T:
        g, ok = np.log(linear(z[p][..., 1] / 255) + 0.004).astype(np.float32), z[f"{p}/seen"].astype(np.float32)
        edge = np.hypot(*np.gradient(blur(g, 1, 1)))
        calm = ok * (cv2.dilate((edge > 0.045).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0)
        L, calm = split(g, calm)
        D = (g - L) * calm
        parts[p] = dict(g=g, L=L, D=D, ok=ok, calm=calm)
    allL = np.concatenate([q["L"][q["calm"] > 0] for q in parts.values()])
    lo, hi = np.percentile(allL, [12, 85])
    mid = 0.5 * (lo + hi)
    sd = lambda m: np.sqrt(np.mean(np.concatenate([(q["D"][(q["calm"] > 0) & m(q["L"])]) ** 2 for q in parts.values()])))
    s_lit, s_shade = sd(lambda L: L > mid + 0.2), sd(lambda L: L < mid - 0.2)
    print(f"shade {np.exp(lo):.3f}, sun {np.exp(hi):.3f} (green, linear); detail in the sun {s_lit:.4f}, in the shade {s_shade:.4f}")
    # common profile along the petal, once from the sunlit parts, once from the shaded ones
    prof = {}
    for name, m in (("sun", lambda L: L > mid + 0.2), ("shade", lambda L: L < mid - 0.2)):
        rows = []
        for q in parts.values():
            w = (q["calm"] > 0) & m(q["L"])
            r = np.array([np.median(q["L"][i][w[i]]) if w[i].sum() > 12 else np.nan for i in range(TU)])
            rows.append(r - np.nanmedian(r))
        prof[name] = np.nanmedian(rows, 0)
    out = {"profile_sun": prof["sun"], "profile_shade": prof["shade"]}
    both = np.nanmean([prof["sun"], prof["shade"]], 0)
    i = np.arange(TU)
    k = np.isfinite(both) & (i > 30) & (i < 415)
    both = blur(np.interp(i, i[k], both[k])[:, None].repeat(9, 1), 18, 1)[:, 4]
    differ = np.nanstd((prof["sun"] - prof["shade"])[60:400]) / 2 ** 0.5
    print(f"profile along the petal: {both[40::60].round(3)}; sun and shade differ by {differ:.3f}")
    out["profile"] = both
    for p, q in parts.items():
        D = 0.07 * np.tanh(q["D"] / 0.07)
        along, b = masked(D, q["calm"], 45, 0.7)                # veins, carried along the petal
        other, b2 = along[:, ::-1], b[:, ::-1]                  # nothing there: borrow from the other half
        fill = np.where(b > 0.04, along, np.where(b2 > 0.04, other, 0))
        c = np.clip(blur(q["calm"], 2, 2) * 2 - 1, 0, 1)
        D = blur(D * c + fill * (1 - c), 1.0, 0.5)
        out[f"{p}/detail"] = D.astype(np.float32)
        hue = np.array([0.35, 1.0, 1.6])                        # darker also means a little more orange
        out[f"{p}/albedo"] = (BASE * np.exp((D + both[:, None])[..., None] * hue)).clip(0.001, 0.95).astype(np.float32)
    np.savez_compressed(os.path.join(WORK, "albedo.npz"), **out)
    from PIL import Image
    row = lambda f: np.hstack([np.pad(f(p)[::-1], ((0, 6), (0, 6), (0, 0))) for p in T])
    v = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.vstack([row(lambda p: v(z[p] / 255)), row(lambda p: v(srgb(out[f"{p}/albedo"]))), row(lambda p: v(0.5 + 4 * out[f"{p}/detail"])[..., None].repeat(3, 2))])).save(os.path.join(WORK, "delight.png"))


if __name__ == "__main__":
    main()
