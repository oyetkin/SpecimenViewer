"""Where was the phone for each photo? Bundle adjustment over the grain of the paper.

    python cameras.py            # writes fit/cameras.npz (about a minute)

Frame of reference: the middle photo's camera, x right, y down, z away, camera height above the paper = 1.

The focal length cannot be taken from the photo's data. With the 27 mm (equivalent) it gives, the flower comes out
low and the sun 11 degrees high, although the clock puts the sun at 16 to 20 degrees (January, UTC+3, 15:50).
A digital zoom, which this phone does not record, explains both. ZOOM is therefore set by the sun, see fit_sun.py.
The holder also tipped slightly as it travelled: the paper grain moves faster towards the edges of the picture, in the
pattern of a turning camera. That turning is measured from the grain and handed to the adjustment.
"""
import glob
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
SCAN = os.path.join(HERE, "../examples/raster_scan_yellow_flower")
F0 = 27 / 43.267 * np.hypot(1024, 768)                          # focal length in pixels without digital zoom
ZOOM = float(os.environ.get("ZOOM", 1.6))
F = F0 * ZOOM
W, H = 768, 1024
C = np.array([(W - 1) / 2, (H - 1) / 2])
REF = 8 * 17 + 8


def load():
    fs = sorted(glob.glob(os.path.join(SCAN, "c*_r*.jpg")))
    place = np.array([[int(os.path.basename(f)[1:3]), int(os.path.basename(f)[5:7])] for f in fs])
    return [np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in fs], place


def yellow(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] > 12) & (hsv[..., 0] < 36) & (hsv[..., 1] > 170) & (hsv[..., 2] > 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, l, st, _ = cv2.connectedComponentsWithStats(m)
    return l == 1 + st[1:, 4].argmax()


def rot(w):
    """Small rotation vectors [N, 3] -> matrices."""
    return np.stack([cv2.Rodrigues(x)[0] for x in np.atleast_2d(w)])


def project(R, t, X):
    p = np.einsum("nij,mj->nmi", R, X) + t[:, None]
    return F * p[..., :2] / p[..., 2:] + C, p


def adjust(p0, obs, place, tip, rounds=30):
    """Cameras and the plane of the paper from tracked grain. All points lie on one plane, nrm . X = 1; its distance
    is the unit of length. Turning is held to the steady tipping `tip`, because over a flat sheet it is hard to tell from travel."""
    n, m = obs.shape[:2]
    d = place - place[REF]
    target = np.c_[d @ tip, np.zeros((n, 4))]
    w, nrm = target[:, :3].copy(), np.array([0, 0, 1.0])
    t = np.stack([-d[:, 0] * 0.0050, -d[:, 1] * 0.0050, 0 * d[:, 0]], 1) / ZOOM
    r0 = np.c_[(p0 - C) / F, np.ones(m)]
    seen = np.isfinite(obs[..., 0])
    prior = np.diag([1 / np.radians(0.01), 1 / np.radians(0.01), 1e-3, 1e-3, 1e-3, 1e-3]) ** 2
    for it in range(rounds):
        R = rot(w)
        z = 1 / (r0 @ nrm)
        X = r0 * z[:, None]
        q, p = project(R, t, X)
        r = np.where(seen[..., None], obs - q, 0)
        e = np.linalg.norm(r, axis=-1)
        wt = seen / (1 + (e / 0.4) ** 2)
        iz = 1 / p[..., 2]
        Jp = np.zeros((n, m, 2, 3))
        Jp[..., 0, 0] = Jp[..., 1, 1] = F * iz
        Jp[..., 0, 2], Jp[..., 1, 2] = -F * p[..., 0] * iz**2, -F * p[..., 1] * iz**2
        rx = p - t[:, None]
        S = np.zeros((n, m, 3, 3))
        S[..., 0, 1], S[..., 0, 2], S[..., 1, 2] = rx[..., 2], -rx[..., 1], rx[..., 0]
        S -= S.transpose(0, 1, 3, 2)                            # d(R X)/dw = -[RX]x
        Jc = np.concatenate([Jp @ S, Jp], -1)
        Jn = np.einsum("nmab,nbc,mcd->nmad", Jp, R, -X[:, :, None] * X[:, None, :], optimize=True)   # dX/dnrm = -X X^T
        A = np.einsum("nm,nmai,nmaj->nij", wt, Jc, Jc) + prior
        A[REF] += np.eye(6) * 1e12
        b = np.einsum("nm,nmai,nma->ni", wt, Jc, r) - (np.c_[w, t] - target) @ prior
        E = np.einsum("nm,nmai,nmaj->nij", wt, Jc, Jn)
        AiE, Aib = np.linalg.solve(A, E), np.linalg.solve(A, b[..., None])[..., 0]
        G = np.einsum("nm,nmai,nmaj->ij", wt, Jn, Jn) - np.einsum("nki,nkj->ij", E, AiE)
        G += np.outer(nrm, nrm) * 1e8                           # the size is free: held by the next line instead
        dn = np.linalg.solve(G, np.einsum("nm,nmai,nma->i", wt, Jn, r) - np.einsum("nki,nk->i", E, Aib))
        dc = Aib - np.einsum("nij,j->ni", AiE, dn)
        w, t, nrm = w + dc[:, :3], t + dc[:, 3:], nrm + dn
        s = np.linalg.norm(nrm)
        t, nrm = t * s, nrm / s
        if it % 8 == 0 or it == rounds - 1:
            print(f"round {it}: {np.sqrt((wt * e**2).sum() / wt.sum() / 2):.3f} px, {int(seen.sum())} observations", flush=True)
        if np.abs(dn).max() < 1e-8:
            break
    return w, t, nrm


def grain(im):
    """Paper grain without the slow light changes and shadows."""
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.GaussianBlur(cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 2.5)
    return cv2.GaussianBlur(g, (0, 0), 1.0) / (cv2.resize(b, (W, H)) + 4) * 150


def lit_paper(ref):
    lum = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), (0, 0), 3)
    m = cv2.erode((lum > 150).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    m &= cv2.dilate(yellow(ref).astype(np.uint8), np.ones((41, 41), np.uint8)) == 0
    m[:52] = m[-60:] = False
    m[:, :52] = m[:, -52:] = False
    m[395:665, 195:610] = False                                 # the clear tape under the flower
    return m


def track(ims, grains, place):
    """Paper grain followed from the middle photo into all others: points [M, 2], positions [N, M, 2]."""
    n8 = [np.clip((g / 150 - 1) * 900 + 128, 0, 255).astype(np.uint8) for g in grains]
    d = place - place[REF]
    p0 = cv2.goodFeaturesToTrack(n8[REF], 900, 0.008, 12, mask=lit_paper(ims[REF]).astype(np.uint8) * 255)
    obs = np.full((len(ims), len(p0), 2), np.nan)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 0.002)
    for i in range(len(ims)):
        guess = p0 + np.float32([-3.99 * d[i, 0], -4.0 * d[i, 1]])
        q, s, _ = cv2.calcOpticalFlowPyrLK(n8[REF], n8[i], p0, guess.copy(), None, None, (31, 31), 0, crit, cv2.OPTFLOW_USE_INITIAL_FLOW)
        b, s2, _ = cv2.calcOpticalFlowPyrLK(n8[i], n8[REF], q, p0.copy(), None, None, (31, 31), 0, crit, cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = (s[:, 0] > 0) & (s2[:, 0] > 0) & (np.abs(b - p0).max((1, 2)) < 0.3) & (np.abs(q - guess).max((1, 2)) < 8)
        obs[i, ok] = q[ok, 0]
    keep = np.isfinite(obs[..., 0]).sum(0) > 120
    return p0[keep, 0].astype(float), obs[:, keep]


def tipping(p0, obs, place):
    """Turning of the phone per raster step, from how the grain's speed changes across the picture. A turn moves
    the picture by rho (1 + x^2) and rho x y, a shift past a flat sheet only by terms linear in x and y."""
    d = place - place[REF]
    A, S, P = np.c_[d, np.ones(len(d))], [], []
    for j in range(len(p0)):
        k = np.isfinite(obs[:, j, 0])
        for _ in range(2):
            if k.sum() < 80:
                break
            s = np.linalg.lstsq(A[k], obs[k, j], rcond=None)[0]
            k[k] = np.abs(obs[k, j] - A[k] @ s).max(1) < 0.8
        else:
            S.append(s[:2]), P.append((p0[j] - C) / F0)
    S, (x, y) = np.array(S), np.array(P).T
    one, o = np.ones_like(x), 0 * x
    rho = []
    for a in (0, 1):                                            # a: 0 column step, 1 row step
        q = [x, y][a]
        M = np.block([[np.c_[one, x, y, 0 * np.c_[one, x, y], [x * x, x * y][a]]], [0 * np.c_[one, x, y], one[:, None], x[:, None], y[:, None], [x * y, y * y][a][:, None]]])
        v, w = np.r_[S[:, a, 0], S[:, a, 1]], np.ones(2 * len(x))
        for _ in range(20):
            c = np.linalg.lstsq(M * w[:, None], v * w, rcond=None)[0]
            r = v - M @ c
            w = 1 / np.sqrt(1 + (r / (3 * np.median(np.abs(r)))) ** 2)
        rho.append(c[-1])
    print(f"{len(x)} grain points; turning term {rho[0]:.3f} px per column, {rho[1]:.3f} px per row (at zoom 1)")
    ry, rx = rho[0] * ZOOM**2 / F, -rho[1] * ZOOM**2 / F
    return np.array([[0, ry], [rx, 0]])                         # [step kind, axis]


def main():
    ims, place = load()
    grains = [grain(i) for i in ims]
    p0, obs = track(ims, grains, place)
    tip = tipping(p0, obs, place)
    w, t, nrm = adjust(p0, obs, place, tip)
    np.savez(os.path.join(HERE, "fit/cameras.npz"), w=w, t=t, paper=nrm, place=place, f=F)
    d = np.c_[place - place[REF], np.ones(len(place))]
    M = np.linalg.lstsq(d, t, rcond=None)[0]
    print("travel per column", M[0].round(5), "per row", M[1].round(5), "jitter", (t - d @ M).std(0).round(5))
    print("turned in all (deg)", np.degrees(np.ptp(w, 0)).round(2), "paper", nrm.round(4), "tilt", np.degrees(np.arccos(nrm[2])).round(2), "deg")


if __name__ == "__main__":
    main()
