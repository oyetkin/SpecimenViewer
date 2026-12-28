"""Height of every petal above the paper, from the parallax across all 288 photos.

    python fit_heights.py        # writes fit/heights.npz (about a minute)

The petals sagged a little and the sun moved during the five and a half minutes of the scan. Each column of the raster
took 17 seconds and the columns followed each other, so travel up and down (a sawtooth in time) can be told from slow
movement, and the fit has both: a height, and a slow drift of the petal.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from cameras import C, F, H, HERE, REF, W, load, rot
from petals import ON_TOP, T, inverse, outlines

NU, NV = 7, 5                                   # height control points along and across a petal


def bern(n, x):
    """Uniform clamped cubic B-spline basis [len(x), n]."""
    from scipy.interpolate import BSpline
    k = np.r_[[0] * 3, np.linspace(0, 1, n - 2), [1] * 3]
    return np.nan_to_num(BSpline.design_matrix(np.clip(x, 0, 1 - 1e-9), k, 3).toarray())


def ray(px, py):
    return np.stack([(px - C[0]) / F, (py - C[1]) / F, np.ones_like(px, float)], -1)


def depth(px, py, h, paper):
    """Distance along the ray at which a point stands h above the paper."""
    return (1 - h) / (ray(px, py) @ paper)


def fit_petal(name, uv, use, grays, grads, R, t, paper, tau, h0):
    ys, xs = np.nonzero(use)
    u, v = uv[ys, xs].T
    Bu, Bv = bern(NU, u), bern(NV, v)
    Bh = (Bu[:, :, None] * Bv[:, None, :]).reshape(len(xs), -1)
    Bd = np.stack([np.ones_like(u), u, u * u, (v - 0.5)], 1)                     # drift: shift, bending, twist
    nh, nd = Bh.shape[1], Bd.shape[1]
    k = np.zeros(nh + 2 * nd)
    k[:nh] = h0
    r0 = ray(xs, ys)
    zp = 1 / (r0 @ paper)
    # smoothness priors: little bending, little tilt across, small drift
    D2 = lambda n: np.diff(np.eye(n), 2, axis=0)
    Pu, Pv = np.kron(D2(NU), np.eye(NV)), np.kron(np.eye(NU), D2(NV))
    Pw = np.kron(np.eye(NU), np.diff(np.eye(NV), 1, axis=0))
    prior = np.zeros((len(k), len(k)))
    prior[:nh, :nh] = Pu.T @ Pu / 0.0035**2 + Pv.T @ Pv / 0.0025**2 + Pw.T @ Pw / 0.009**2 + np.eye(nh) / 0.05**2
    prior[nh:, nh:] = np.diag(np.tile([1 / 0.5, 1 / 1.0, 1 / 1.0, 1 / 0.5], 2)) ** 2
    target = np.r_[np.full(nh, h0), np.zeros(2 * nd)]
    for it in range(9):
        h, dx, dy = Bh @ k[:nh], Bd @ k[nh:nh + nd], Bd @ k[nh + nd:]
        X = r0 * ((1 - h) * zp)[:, None]
        I, Gx, Gy, Jh = [], [], [], []
        for i in range(len(grays)):
            p = X @ R[i].T + t[i]
            q = F * p[:, :2] / p[:, 2:] + C
            dp = (-r0 * zp[:, None]) @ R[i].T
            Jh.append(F * (dp[:, :2] - p[:, :2] / p[:, 2:] * dp[:, 2:]) / p[:, 2:])
            mx, my = (q[:, 0] + dx * tau[i]).astype(np.float32), (q[:, 1] + dy * tau[i]).astype(np.float32)
            s = cv2.remap(grads[i], mx[None], my[None], cv2.INTER_LINEAR)[0]
            bad = (mx < 3) | (my < 3) | (mx > W - 4) | (my > H - 4)
            s[bad] = np.nan
            I.append(s[:, 0]); Gx.append(s[:, 1]); Gy.append(s[:, 2])
        I, Gx, Gy, Jh = np.array(I), np.array(Gx), np.array(Gy), np.array(Jh)
        ok = np.isfinite(I)
        I, Gx, Gy = [np.nan_to_num(a) for a in (I, Gx, Gy)]
        res = I - (I * ok).sum(0) / np.maximum(ok.sum(0), 1)
        res -= ((res * ok).sum(1) / np.maximum(ok.sum(1), 1))[:, None]          # overall brightness of a photo
        sc = 1.48 * np.median(np.abs(res[ok]))
        wt = ok / (1 + (res / (2 * sc)) ** 2)
        J = [Gx * Jh[..., 0] + Gy * Jh[..., 1], Gx * tau[:, None], Gy * tau[:, None]]
        ws = np.maximum(wt.sum(0), 1e-6)
        J = [j - (wt * j).sum(0) / ws for j in J]
        rc = res - (wt * res).sum(0) / ws
        B = [Bh, Bd, Bd]
        A = np.block([[(B[a] * (wt * J[a] * J[b]).sum(0)[:, None]).T @ B[b] for b in range(3)] for a in range(3)]) / sc**2
        g = np.concatenate([B[a].T @ (wt * J[a] * rc).sum(0) for a in range(3)]) / sc**2
        # neighbouring pixels share their errors: count about one in 60
        step = np.linalg.solve(A / 60 + prior, -g / 60 - prior @ (k - target))
        k = k + step
        if np.abs(step[:nh]).max() < 2e-5:
            break
    N = A / 60 + prior
    info = N[:nh, :nh] - N[:nh, nh:] @ np.linalg.solve(N[nh:, nh:], N[nh:, :nh])   # what is known once the drift is free
    sd = np.sqrt(np.einsum("ij,jk,ik->i", Bh, np.linalg.inv(A / 60 + prior)[:nh, :nh], Bh))
    return dict(info=info, k=k, h=h, sd=sd, u=u, v=v, it=it, sc=sc, d=np.stack([dx, dy], 1))


def main():
    ims, place = load()
    cam = np.load(os.path.join(HERE, "fit/cameras.npz"))
    R, t, paper = rot(cam["w"]), cam["t"], cam["paper"]
    tau = np.linspace(-1, 1, len(ims))
    ref = ims[REF]
    out = outlines(ref)
    uv = {n: inverse(lr, W, H) for n, lr in out.items()}
    # brightness of red + green: blue is empty on yellow
    def prep(im):
        g = im[..., :2].astype(np.float32).mean(-1)
        small = cv2.GaussianBlur(cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 6)
        g = cv2.GaussianBlur(g, (0, 0), 0.8) / (cv2.resize(small, (W, H)) + 8) * 150    # the phone's own shadow creeps in
        return np.dstack([g, cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=1 / 8)])
    with ThreadPoolExecutor(4) as ex:
        grads = list(ex.map(prep, ims))
    # moving shadow edges are left out: where the picture goes from lit to unlit within a few pixels
    g = cv2.GaussianBlur(ref[..., 1], (0, 0), 1.0)
    dark = (g < 150).astype(np.uint8)
    dark = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    edge = cv2.morphologyEx(dark, cv2.MORPH_GRADIENT, np.ones((11, 11), np.uint8)) > 0
    r = np.hypot(np.arange(W)[None] - 411, np.arange(H)[:, None] - 548)
    h0 = 0.09                                                   # starting height
    jobs = {}
    for n in T:
        m = np.isfinite(uv[n][..., 0]) & (r > 78)
        over = np.zeros((H, W), np.uint8)
        for a, b in ON_TOP:
            if b == n:
                over |= np.isfinite(uv[a][..., 0]).astype(np.uint8)
        m &= cv2.dilate(over, np.ones((7, 7), np.uint8)) == 0
        m &= ~edge
        jobs[n] = m
    with ThreadPoolExecutor(4) as ex:
        res = dict(zip(jobs, ex.map(lambda n: fit_petal(n, uv[n], jobs[n], ims, grads, R, t, paper, tau, h0), jobs)))
    save = {}
    for n, q in res.items():
        row = [f"{q['h'][(abs(q['u'] - a) < .05)].mean():.4f}±{q['sd'][(abs(q['u'] - a) < .05)].mean():.4f}" if (abs(q['u'] - a) < .05).any() else "-" for a in (.15, .4, .65, .9)]
        e = [q['h'][(abs(q['v'] - b) < .1) & (abs(q['u'] - .75) < .15)].mean() for b in (.1, .5, .9)]
        print(n, "height at u .15 .4 .65 .9:", *row, " across", np.round(e, 4), "tip drift px", q["d"][q["u"] > .9].mean(0).round(1), f"noise {q['sc']:.1f}, {q['it'] + 1} rounds")
        save[f"{n}/info"] = q["info"]
        save[f"{n}/k"], save[f"{n}/left"], save[f"{n}/right"] = q["k"], *out[n]
    np.savez(os.path.join(HERE, "fit/heights.npz"), nu=NU, nv=NV, **save)


if __name__ == "__main__":
    main()
