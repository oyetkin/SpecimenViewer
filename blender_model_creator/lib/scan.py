"""Read a turntable scan (one picture holding all frames in a grid, or a folder of frames) and work out
how it was taken: frames per turn, spin direction, turntable axis, camera height, empty backdrop and
the outline of the specimen in every frame.

Rig units: the picture is 2 units high at the turntable axis, x right, y DOWN, z away from the camera.
    camera point = Rz(tilt) Rx(elev) Ry(k * step) X + (axis_x, 0, D)
"""
import glob
import math
import os
import re

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None                       # composites are large on purpose


# ------------------------------------------------------------------ input

def find_grid(im):
    """(columns, rows) of a composite. Neighbouring frames of a scan look nearly alike, so the picture
    matches itself when it is shifted by one tile; the smallest such shift is the tile size."""
    W, H = im.size

    def period(axis):
        n = W if axis == 1 else H
        # keep every pixel along the axis, average the other one
        size = (W, max(64, H // 16)) if axis == 1 else (max(64, W // 16), H)
        a = np.asarray(im.convert("L").resize(size, Image.BOX), np.float32)
        a = a if axis == 1 else a.T
        cost = {}
        for c in range(2, 65):
            if n % c == 0 and n // c >= 48:
                t = n // c
                cost[c] = float(np.abs(a[:, t:] - a[:, :-t]).mean())
        if not cost:
            return 1
        lo = min(cost.values())
        good = [c for c, v in cost.items() if v <= 1.35 * lo + 0.3]
        return max(good)                            # multiples of a tile match too: take the smallest tile
    return period(1), period(0)


def load(path, grid=None, max_height=560):
    """Frames in scan order, uint8 [N, H, W, 3]."""
    if os.path.isdir(path):
        files = [f for f in glob.glob(os.path.join(path, "*")) if re.search(r"\.(png|jpe?g|webp|tiff?)$", f, re.I)
                 and not os.path.basename(f).lower().startswith(("preview", "xpreview"))]
        files.sort(key=lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(f))])
        if not files:
            raise SystemExit(f"No pictures found in {path}")
        tiles = [Image.open(f).convert("RGB") for f in files]
        print(f"{len(tiles)} frames of {tiles[0].width}x{tiles[0].height} from the folder {path}")
    else:
        sheet = Image.open(path).convert("RGB")
        cols, rows = grid or find_grid(sheet)
        if cols * rows < 12:
            raise SystemExit(f"Could not find the grid of frames in {path} (got {cols}x{rows}). "
                             "Give it with --grid COLUMNSxROWS, for example --grid 16x16.")
        if sheet.width % cols or sheet.height % rows:
            raise SystemExit(f"--grid {cols}x{rows} does not divide a {sheet.width}x{sheet.height} picture evenly.")
        w, h = sheet.width // cols, sheet.height // rows
        tiles = [sheet.crop((c * w, r * h, (c + 1) * w, (r + 1) * h)) for r in range(rows) for c in range(cols)]
        dev = [np.asarray(t.resize((32, 32))).std() for t in tiles]
        tiles = [t for t, d in zip(tiles, dev) if d > 2]            # empty cells, for example after the last frame
        print(f"{len(tiles)} frames of {w}x{h} from a {cols}x{rows} grid in {path}")
    if len(tiles) < 12:
        raise SystemExit("At least 12 frames around the specimen are needed.")
    h = min(max_height, tiles[0].height)
    w = round(tiles[0].width * h / tiles[0].height)
    return np.stack([np.asarray(t if t.size == (w, h) else t.resize((w, h), Image.LANCZOS)) for t in tiles])


# ------------------------------------------------------------------ frames per turn

def frames_per_turn(frames):
    """Frames in one full turn, from picture similarity: a scan that goes past 360 degrees repeats
    itself; otherwise the gap between the last and the first frame is measured in steps."""
    n = len(frames)
    th = []
    for t in frames:
        a = cv2.resize(cv2.cvtColor(t, cv2.COLOR_RGB2GRAY), (96, max(8, round(96 * t.shape[0] / t.shape[1]))),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
        th.append(((a - a.mean()) / (a.std() + 1e-6)).ravel())
    f = np.stack(th)
    dist = lambda k: float(np.mean(np.sqrt(((f[:n - k] - f[k:]) ** 2).mean(1))))
    curve = [0.0] + [dist(k) for k in range(1, min(n - 1, 24) + 1)]
    lo, hi = max(8, n // 2), n - 3
    D = {p: dist(p) for p in range(lo - 1, hi + 2)}
    cand = {p: v for p, v in D.items() if lo <= p <= hi}
    if cand and min(cand.values()) <= 2.0 * curve[1]:
        best = min(cand.values())
        p = min(q for q, v in cand.items() if v <= 1.15 * best and v <= D.get(q - 1, 1e9) and v <= D.get(q + 1, 1e9))
        a, b, c = D[p - 1], D[p], D[p + 1]
        den = max(a, c) - b
        return p + (max(-0.5, min(0.5, 0.5 * (a - c) / den)) if den > 1e-9 else 0.0)
    g = float(np.sqrt(((f[-1] - f[0]) ** 2).mean()))
    for k in range(1, len(curve)):
        if curve[k] >= g:
            gap = k - 1 + (g - curve[k - 1]) / max(curve[k] - curve[k - 1], 1e-9)
            return float(n - 1) if gap < 0.5 else n - 1 + gap
    return float(n)


# ------------------------------------------------------------------ backdrop and outlines

def even_exposure(frames, dark=25):
    """Divide out exposure flicker, which would otherwise mark the whole backdrop as moving."""
    med = np.median(frames[::max(1, len(frames) // 64)], 0).astype(np.float32)
    lit = med.mean(2) > dark
    out = np.empty_like(frames)
    for i, f in enumerate(frames):
        g = np.median(f[lit].astype(np.float32) / np.maximum(med[lit], 1))
        out[i] = np.clip(f / g + 0.5, 0, 255)
    return out


def backdrop(frames, static_std=6.0, dark=25):
    """The parts that never change while the specimen turns are backdrop. Returns the lit area
    (eyepiece) [H, W], the empty backdrop [H, W, 3] in 0..1 and the outlines [N, H, W]."""
    n = len(frames)
    mean = frames.mean(0, dtype=np.float64).astype(np.float32)
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    std = gray.std(0, dtype=np.float32)
    lit = cv2.copyMakeBorder((mean.mean(2) > dark).astype(np.uint8), 4, 4, 4, 4, cv2.BORDER_REPLICATE)
    lit = cv2.erode(lit, np.ones((7, 7), np.uint8))[4:-4, 4:-4] > 0
    static = (std < static_std) & lit
    # still areas enclosed by moving ones belong to the specimen: keep those that reach the edge
    _, lab = cv2.connectedComponents(static.astype(np.uint8), connectivity=4)
    edge = cv2.dilate((~lit).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    keep = np.unique(lab[edge & static])
    static = np.isin(lab, keep[keep > 0]).astype(np.float32)
    if static.mean() < 0.05:
        raise SystemExit("No steady backdrop found. The camera and the background must stand still while the specimen turns.")
    s = max(4.0, 0.12 * max(mean.shape[:2]))
    blur = lambda a, q: cv2.GaussianBlur(a, (0, 0), q)
    fill = blur(mean * static[..., None], s) / np.maximum(blur(static, s), 1e-4)[..., None]
    bg = np.where(static[..., None] > 0, blur(mean, 1.5), fill)
    sil = np.stack([blur(np.abs(f.astype(np.float32) - bg).max(2), 2) > 18 for f in frames]) & lit
    return lit, np.clip(bg / 255, 0, 1), sil


# ------------------------------------------------------------------ rig

def mirror_axis(sil, lit, per_turn):
    """Turntable axis from the outlines: half a turn later an outline is its own mirror image.
    Returns (x in pixels at mid height, tilt in degrees)."""
    q = 4 if sil.shape[1] > 300 else 2
    S = np.stack([cv2.resize(s.astype(np.float32), None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA) for s in sil])
    N, H, W = S.shape
    half = int(round(per_turn / 2))
    pairs = range(0, max(1, N - half), max(1, (N - half) // 16))
    L = cv2.resize(lit.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    total = L.sum()

    def score(tilt, cx):
        n = np.array([math.cos(math.radians(tilt)), math.sin(math.radians(tilt))])
        R = np.eye(2) - 2 * np.outer(n, n)
        p = np.array([cx, H / 2])
        M = np.hstack([R, (p - R @ p)[:, None]]).astype(np.float32)
        a = cv2.warpAffine(L, M, (W, H)) * L                    # lit in both pictures
        if a.sum() < 0.35 * total:
            return 9.0
        d = o = 0.0
        for k in pairs:
            m = cv2.warpAffine(S[k + half], M, (W, H))
            d += (np.abs(S[k] - m) * a).sum()
            o += (np.maximum(S[k], m) * a).sum()
        return float(d / max(o, 1e-6))                          # share of the joint outline that disagrees

    best = min((score(t, c), t, c) for t in np.arange(-24, 24.1, 3) for c in np.linspace(0.2 * W, 0.8 * W, 31))
    for dt, dc in ((1.0, 0.01 * W), (0.25, 0.0025 * W)):
        best = min((score(t, c), t, c) for t in best[1] + dt * np.arange(-3, 4) for c in best[2] + dc * np.arange(-3, 4))
    return best[2] * q, best[1]


def spin_is_reversed(frames, sil, axis_px):
    """The side of the specimen we see is the near side, so near the axis its texture moves left when
    the angle grows and right when the scan ran the other way."""
    votes = []
    n = len(frames)
    x0 = int(axis_px)
    for k in range(0, n - 2, max(1, n // 48)):
        a, b = (cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY) for i in (k, k + 1))
        m = cv2.erode(sil[k].astype(np.uint8), np.ones((9, 9), np.uint8))
        w = int(0.12 * m.shape[1])
        m[:, :max(0, x0 - w)] = 0
        m[:, x0 + w:] = 0
        p = cv2.goodFeaturesToTrack(a, 60, 0.02, 6, mask=m)
        if p is None:
            continue
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21))
        r, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(21, 21))
        good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.abs(p - r).reshape(-1, 2).max(1) < 0.5)
        votes += (q - p).reshape(-1, 2)[good, 0].tolist()
    votes = np.array(votes)
    votes = votes[np.abs(votes) > 0.3]
    if len(votes) < 20:
        print("spin direction unclear: assuming the usual one. If the result looks inside out, add --flip_spin")
        return False
    print(f"spin direction: {np.mean(votes > 0):.0%} of {len(votes)} tracked points move right between frames")
    return bool(np.mean(votes > 0) > 0.5)


def rotation(rig, k):
    a, e, t = math.radians(rig["tilt_deg"]), math.radians(rig["elev_deg"]), 2 * math.pi * k / rig["per_turn"]
    ca, sa, ce, se, ct, st = math.cos(a), math.sin(a), math.cos(e), math.sin(e), math.cos(t), math.sin(t)
    return (np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
            @ np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]]))


def distance(rig):
    return 1 / math.tan(math.radians(rig["fov_deg"]) / 2)


def project(rig, P, k):
    """Pixel x, y and depth of rig points in frame k."""
    W, H = rig["size"]
    D = distance(rig)
    X = P @ rotation(rig, k).T.astype(P.dtype) + np.array([rig["axis_x"], 0, D], P.dtype)
    f = H / 2 * D
    return f * X[:, 0] / X[:, 2] + W / 2, f * X[:, 1] / X[:, 2] + H / 2, X[:, 2]


def reach(rig):
    return rig["size"][0] / rig["size"][1] + abs(rig["axis_x"])


def carve(rig, sil, lit, P, views, need=0.97, seen=0.3):
    """Visual hull test: True for points that fall inside the outline in (almost) every view."""
    W, H = rig["size"]
    inside, judged = np.zeros(len(P), np.float32), np.zeros(len(P), np.float32)
    for k in views:
        x, y, _ = project(rig, P, k)
        xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        xi, yi = np.where(ok, xi, 0), np.where(ok, yi, 0)
        ok &= lit[yi, xi]
        judged += ok
        inside += ok & sil[k, yi, xi]
    return (inside >= need * judged) & (judged >= seen * len(views))


def grid_points(rig, n, y=(-1.05, 1.05)):
    r = reach(rig)
    ax, ay = np.linspace(-r, r, n), np.linspace(*y, n)
    X, Y, Z = np.meshgrid(ax, ay, ax, indexing="ij")
    return np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32), (ax, ay)


def calibrate(frames, sil, lit, fov_deg=11.0, per_turn=None, flip=None):
    """Work out the rig. May return the frames in reverse order so that the angle always grows."""
    N, H, W = sil.shape
    per_turn = per_turn or frames_per_turn(frames)
    ax, tilt = mirror_axis(sil, lit, per_turn)
    rev = spin_is_reversed(frames, sil, ax) if flip is None else flip
    if rev:
        frames, sil = frames[::-1], sil[::-1]
    rig = dict(axis_x=(ax - W / 2) / (H / 2), tilt_deg=float(tilt), elev_deg=0.0, per_turn=float(per_turn), frames=N,
               size=[W, H], fov_deg=fov_deg, reverse=bool(rev))
    # camera height: with the right one, the carved hull fills the outlines best
    q = max(1, H // 140)
    views = [int(k) for k in np.linspace(0, min(N, per_turn) - 1, 25)[:-1]]
    small = dict(rig, size=[W // q, H // q])
    s = np.zeros((N, H // q, W // q), bool)
    for k in views:
        s[k] = cv2.resize(sil[k].astype(np.uint8), (W // q, H // q), interpolation=cv2.INTER_NEAREST) > 0
    l = cv2.resize(lit.astype(np.uint8), (W // q, H // q), interpolation=cv2.INTER_NEAREST) > 0
    pts, _ = grid_points(rig, 88)
    ker = np.ones((3, 3), np.uint8)
    memo = {}

    def missing(**kw):
        key = tuple(sorted(kw.items()))
        if key not in memo:
            r = dict(small, **kw)
            P = pts[carve(r, s, l, pts, views, 0.99, 0.5)]
            miss = tot = 0
            for k in views[::2]:
                cov = np.zeros(l.shape, np.uint8)
                x, y, _ = project(r, P, k)
                ok = (x >= 0) & (x < l.shape[1]) & (y >= 0) & (y < l.shape[0])
                cov[y[ok].astype(int), x[ok].astype(int)] = 1
                cov = cv2.dilate(cov, ker) > 0
                miss += (s[k] & ~cov).sum()
                tot += s[k].sum()
            memo[key] = miss / max(tot, 1)
        return memo[key]

    cur = dict(elev_deg=0.0, axis_x=rig["axis_x"], tilt_deg=rig["tilt_deg"])
    cur["elev_deg"] = min(np.arange(-30, 31, 3.0).tolist(), key=lambda e: missing(**dict(cur, elev_deg=e)))
    for scale in (1.0, 0.5, 0.25):
        for name, d in (("elev_deg", 2.0), ("tilt_deg", 1.0), ("axis_x", 0.012), ("elev_deg", 1.0)):
            opts = [cur[name] + d * scale * i for i in (-2, -1, 0, 1, 2)]
            cur[name] = min(opts, key=lambda v: missing(**{**cur, name: v}))
    rig.update({k: float(v) for k, v in cur.items()})
    print(f"rig: {per_turn:.2f} frames per turn, axis at {0.5 + rig['axis_x'] * H / W / 2:.3f} of the width, "
          f"tilt {rig['tilt_deg']:+.1f}, camera height {rig['elev_deg']:+.1f} deg ({missing(**cur):.1%} of the outlines unexplained)")
    return rig, frames, sil


def feature_tracks(frames, sil, step=2, longest=16):
    """Short tracks of surface points: lists of (frame, x, y)."""
    n = len(frames)
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    out = []
    for k0 in range(0, n - step * longest, max(4, n // 40)):
        m = cv2.erode(sil[k0].astype(np.uint8), np.ones((9, 9), np.uint8))
        p = cv2.goodFeaturesToTrack(gray[k0], 80, 0.02, 7, mask=m)
        if p is None:
            continue
        tr = [[(k0, *q)] for q in p.reshape(-1, 2)]
        alive = np.arange(len(p))
        for i in range(1, longest):
            a, b = gray[k0 + (i - 1) * step], gray[k0 + i * step]
            q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(15, 15), maxLevel=2)
            r, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(15, 15), maxLevel=2)
            good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.abs(p - r).reshape(-1, 2).max(1) < 0.4)
            p, alive = q[good], alive[good]
            if len(p) == 0:
                break
            for j, xy in zip(alive, p.reshape(-1, 2)):
                tr[j].append((k0 + i * step, *xy))
        out += [np.array(t) for t in tr if len(t) >= 8 and np.ptp(np.array(t)[:, 1]) > 6]
    return out


def triangulate(rig, obs, robust=0):
    """3D point (rig units) seen at obs = [(frame, x, y), ...], and its pixel error per view."""
    obs = np.asarray(obs, float)
    W, H = rig["size"]
    D = distance(rig)
    f = H / 2 * D
    t = np.array([rig["axis_x"], 0, D])
    A, b = [], []
    for k, x, y in obs:
        R = rotation(rig, k)
        for c, q in ((0, (x - W / 2) / f), (1, (y - H / 2) / f)):
            A.append((R[c] - q * R[2]) * H / 2)
            b.append((q * t[2] - t[c]) * H / 2)
    A, b = np.array(A), np.array(b)
    w = np.ones(len(obs))
    for _ in range(1 + robust):
        s = np.repeat(w, 2)[:, None]
        # a whisper of pull to the axis settles the depth when all views are nearly the same
        P = np.linalg.solve((A * s).T @ A + 1e-3 * np.eye(3) * len(obs), (A * s).T @ b)
        e = np.hypot(*(A @ P - b).reshape(-1, 2).T)
        w = 1 / np.maximum(e, 2.0)
    return P, e


def refine_with_tracks(rig, frames, sil):
    """Settle camera height, tilt and axis by asking tracked surface points to move on circles."""
    from scipy.optimize import least_squares
    tr = feature_tracks(frames, sil)
    if len(tr) < 40:
        return rig
    rng = np.random.default_rng(0)
    tr = [tr[i] for i in rng.permutation(len(tr))[:400]]
    names = ("elev_deg", "tilt_deg", "axis_x")
    scale = np.array([5.0, 5.0, 0.03])
    x0 = np.array([rig[n] for n in names])

    def err(q):
        r = dict(rig, **dict(zip(names, x0 + q * scale)))
        return np.array([np.sqrt((triangulate(r, t)[1] ** 2).mean()) for t in tr])
    before = np.median(err(np.zeros(3)))
    s = least_squares(err, np.zeros(3), loss="soft_l1", f_scale=0.3, diff_step=0.02, max_nfev=12)
    new = dict(rig, **{n: float(v) for n, v in zip(names, x0 + s.x * scale)})
    print(f"refined on {len(tr)} tracked points ({before:.2f} -> {np.median(err(s.x)):.2f} px): axis at "
          f"{0.5 + new['axis_x'] * rig['size'][1] / rig['size'][0] / 2:.3f}, tilt {new['tilt_deg']:+.1f}, "
          f"camera height {new['elev_deg']:+.1f} deg")
    return new


def sharpness(frames, sigma=3.0):
    """0..1 focus measure per pixel: each surface is learned mostly from the frames that show it sharp."""
    out = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        e = cv2.GaussianBlur(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 0.8), cv2.CV_32F) ** 2, (0, 0), sigma)
        out.append((np.clip(e / (np.percentile(e, 99) + 1e-8), 0, 1)).astype(np.float16))
    return np.stack(out)


def smooth_plate(bg, lit, degree=4):
    """The empty backdrop as a low-order polynomial: removes what is left of the specimen."""
    h, w = 140, max(8, round(140 * bg.shape[1] / bg.shape[0]))
    a = cv2.resize(bg.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.resize(lit.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA).ravel() > 0.99
    y, x = np.mgrid[0:h, 0:w]
    x, y = x / (w - 1) * 2 - 1, y / (h - 1) * 2 - 1
    A = np.stack([x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)], -1).reshape(h * w, -1)
    out = np.zeros_like(a)
    for c in range(3):
        W = np.ones(m.sum())
        t = a[..., c].ravel()[m]
        for _ in range(8):
            k = np.linalg.lstsq(A[m] * W[:, None], t * W, rcond=None)[0]
            W = 1 / np.sqrt(np.maximum(np.abs(A[m] @ k - t), 0.01))
        lo, hi = t.min(), t.max()                               # stay sensible where nothing was lit
        out[..., c] = (A @ k).reshape(h, w).clip(lo, hi)
    return np.clip(out, 0, 1)


def eyepiece(frames):
    """Soft-edged eyepiece circle fitted to the black corners, or None when there are none."""
    from scipy.optimize import least_squares
    lum = np.max([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames[::max(1, len(frames) // 8)]], 0).astype(np.float32)
    H, W = lum.shape
    if (lum < 25).mean() < 0.01:
        return None
    yy, xx = np.mgrid[0:H, 0:W]
    s = slice(None, None, 4)
    t, X, Y = np.minimum(lum / 60, 1)[s, s], xx[s, s], yy[s, s]
    fun = lambda q: (1 / (1 + np.exp(np.clip((np.hypot(X - q[0], Y - q[1]) - q[2]) / 2, -60, 60))) - t).ravel()
    best = min((least_squares(fun, (cx, cy, r), loss="soft_l1", diff_step=1e-3) for cx in (0.3 * W, 0.5 * W, 0.7 * W)
                for cy in (0.45 * H, 0.55 * H) for r in (0.45 * H, 0.52 * H, 0.6 * H)), key=lambda o: o.cost)
    q = best.x
    if np.abs(best.fun).mean() > 0.08:
        return None
    return (1 / (1 + np.exp(np.clip((np.hypot(xx - q[0], yy - q[1]) - q[2]) / 1.5, -60, 60)))).astype(np.float32)
