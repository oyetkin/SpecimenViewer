"""Places of the disc florets, read off the middle photo, and the height of the disc under them from parallax.

    python fit_disc.py [--show /tmp/florets.png]       # writes fit/disc.npz (seconds)
"""
import argparse
import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_laplace, maximum_filter

from cameras import C, F, HERE, REF, load, rot
from fit_heights import ray
from petals import DISC

# closed buds: x, y, radius in a 5x enlargement whose corner is at (320, 455) of the middle photo
BUDS = [(247,370,42),(312,318,32),(372,288,32),(455,262,34),(415,333,30),(477,330,30),(555,335,35),(327,390,28),(367,367,27),
        (285,447,32),(357,435,25),(405,410,25),(450,388,25),(507,387,27),(560,405,29),(620,410,32),(400,437,20),(447,437,22),
        (490,433,24),(325,487,28),(388,475,24),(425,473,16),(460,468,14),(457,500,16),(500,488,20),(540,465,25),(592,470,30),
        (362,523,25),(405,520,21),(443,547,22),(500,540,24),(555,522,27),(615,530,32),(313,555,30),(368,575,26),(420,590,27),
        (475,595,27),(533,580,28),(595,585,32),(377,630,28),(440,640,32),(505,635,32),(385,683,34)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--show")
    a = a.parse_args()
    ims, place = load()
    ref = ims[REF]
    cam = np.load(os.path.join(HERE, "fit/cameras.npz"))
    R, t, paper = rot(cam["w"]), cam["t"], cam["paper"]
    d = place - place[REF]
    tau = np.linspace(-1, 1, len(ims))

    # height of the disc at many points: parallax, with a slow drift of its own
    g = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in ims]
    m = np.zeros(g[0].shape, np.uint8)
    cv2.circle(m, DISC, 70, 255, -1)
    p0 = cv2.goodFeaturesToTrack(g[REF], 260, 0.01, 5, mask=m)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 0.002)
    obs = np.full((len(g), len(p0), 2), np.nan)
    for i in range(len(g)):
        gs = p0 + np.float32([-4.26 * d[i, 0], -4.31 * d[i, 1]])
        q, s, _ = cv2.calcOpticalFlowPyrLK(g[REF], g[i], p0, gs.copy(), None, None, (11, 11), 1, crit, cv2.OPTFLOW_USE_INITIAL_FLOW)
        b, s2, _ = cv2.calcOpticalFlowPyrLK(g[i], g[REF], q, p0.copy(), None, None, (11, 11), 1, crit, cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = (s[:, 0] > 0) & (s2[:, 0] > 0) & (np.abs(b - p0).max((1, 2)) < 0.15)
        obs[i, ok] = q[ok, 0]
    px, hs = [], []
    for j in range(len(p0)):
        k = np.isfinite(obs[:, j, 0])
        if k.sum() < 150:
            continue
        r = ray(*p0[j, 0])
        z = 1 / (r @ paper)
        h, w, T = 0.1, np.ones(k.sum()), tau[k]
        for _ in range(12):
            p = (R[k] @ r) * ((1 - h) * z) + t[k]
            q = F * p[:, :2] / p[:, 2:] + C
            dp = -(R[k] @ r) * z
            J = F * (dp[:, :2] - p[:, :2] / p[:, 2:] * dp[:, 2:]) / p[:, 2:]
            e = obs[k, j] - q
            M = np.block([[J[:, :1], np.ones((len(J), 1)), T[:, None], np.zeros((len(J), 2))], [J[:, 1:], np.zeros((len(J), 2)), np.ones((len(J), 1)), T[:, None]]])
            W2 = np.r_[w, w]
            s = np.linalg.lstsq(M * W2[:, None], np.r_[e[:, 0], e[:, 1]] * W2, rcond=None)[0]
            h += s[0]
            rr = np.r_[e[:, 0], e[:, 1]] - M @ s
            w = 1 / np.sqrt(1 + (np.hypot(*rr.reshape(2, -1)) / 0.2) ** 2)
        px.append(p0[j, 0]), hs.append(h)
    px, hs = np.array(px, float), np.array(hs)
    x, y = (px - DISC).T / 75
    A = lambda x, y: np.stack([np.ones_like(x), x, y, x * x + y * y, (x * x + y * y) ** 2], 1)
    w = np.ones(len(x))
    for _ in range(20):
        dome = np.linalg.lstsq(A(x, y) * w[:, None], hs * w, rcond=None)[0]
        e = hs - A(x, y) @ dome
        w = 1 / np.sqrt(1 + (e / (2 * np.median(np.abs(e)))) ** 2)
    rad = np.linspace(0, 1, 5)
    print(f"{len(hs)} points, scatter {np.median(np.abs(e)):.4f}; height at radius 0 .. 75 px:", (A(rad, 0 * rad) @ dome).round(4), "tilt", dome[1:3].round(4))

    # florets. Closed buds: read off the photo. Open florets: bright blobs around them, gaps filled at random
    buds = np.array(BUDS, float) / 5 + [320 - 0.4, 455 - 0.4, 0]
    f = ref[..., 1].astype(np.float32)
    f = f / (cv2.GaussianBlur(f, (0, 0), 14) + 10)
    H, W = f.shape
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - DISC[0], yy - DISC[1])
    b = -gaussian_laplace(f, 4.2) * 4.2**2
    free = lambda x, y, o, gap: np.hypot(buds[:, 0] - x, buds[:, 1] - y).min() > 11 and all(np.hypot(x - q[0], y - q[1]) > gap for q in o)
    pk = (b == maximum_filter(b, size=9)) & (r > 34) & (r < 73) & (b > 0.02)
    out = []
    for v, x0, y0 in sorted(zip(b[pk], xx[pk], yy[pk]), reverse=True):
        if free(x0, y0, out, 10.5):
            out.append((x0, y0))
    seen = len(out)
    rng = np.random.default_rng(3)
    for gap in (12.5, 11.5):
        for _ in range(6000):
            q, an = 73 * np.sqrt(rng.uniform(0.2, 1)), rng.uniform(0, 2 * np.pi)
            x0, y0 = DISC[0] + q * np.cos(an), DISC[1] + q * np.sin(an)
            if free(x0, y0, out, gap):
                out.append((x0, y0))
    out = np.r_[np.c_[buds[:, :2], np.zeros(len(buds)), buds[:, 2]], np.c_[np.array(out), np.ones(len(out)), np.full(len(out), 6.8)]]
    print(f"{len(buds)} buds, {seen} open florets seen, {len(out) - len(buds) - seen} filled in")
    h = A((out[:, 0] - DISC[0]) / 75, (out[:, 1] - DISC[1]) / 75) @ dome
    np.savez(os.path.join(HERE, "fit/disc.npz"), florets=np.c_[out, h], dome=dome)
    if a.show:
        from PIL import Image
        big = cv2.resize(ref[455:645, 320:510], None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
        for x0, y0, k, _ in out:
            cv2.circle(big, (int((x0 - 320) * 5 + 2), int((y0 - 455) * 5 + 2)), 6, (0, 0, 255) if k else (0, 200, 0), -1)
        Image.fromarray(big).save(a.show)


if __name__ == "__main__":
    main()
