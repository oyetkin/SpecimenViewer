"""Turntable rig, background plate, mattes and visual hull for the light field builder.

Fixed camera, specimen on a stepper turntable. Frame k shows the specimen turned by k * step
about one axis. Poses come from the rig geometry (feature matching fails on these soft macro
frames); the rig parameters are calibrated so that the visual hull explains every silhouette.

Camera model (same as gaussian_splatting/turntable.py):
    X_cam = Rz(tilt) Rx(elev) Ry(theta) X + (axis_x, 0, D)
    u = f X_cam.x / X_cam.z + W/2,   v = f X_cam.y / X_cam.z + H/2     (image y points down)
The image height spans about 2 world units at the axis.
"""
import glob
import math
import os
import re

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------- frames

def list_frames(folder):
    files = [f for f in glob.glob(os.path.join(folder, "*")) if re.search(r"\.(png|jpe?g)$", f, re.I)
             and not os.path.basename(f).lower().startswith(("preview", "xpreview"))]
    key = lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(f))]
    return sorted(files, key=key)


def load_frames(folder, reverse=False):
    files = list_frames(folder)
    if not files:
        raise SystemExit(f"no frames found in {folder}")
    if reverse:
        files = files[::-1]
    return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files]), files


def frames_per_turn(frames_u8):
    """Frames in one 360 degree turn from image similarity (pack360.detect_turn)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    try:
        from pack360 import detect_turn
        r = detect_turn([Image.fromarray(f) for f in frames_u8])
        if r:
            return float(r[0])
    except Exception as e:
        print("turn detection unavailable:", e)
    return float(len(frames_u8))


# ---------------------------------------------------------------- background and mattes

def _blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def background_plate(frames_u8, dark=25, iters=4, sigma=12.0):
    """(aperture mask [H,W] bool, plate [H,W,3] uint8).

    Robust reweighted average over the sweep: each observation is weighted by how close it is
    to the current smooth backdrop estimate, so the turning specimen drops out. Pixels seen as
    backdrop in enough frames keep their own (sharp) average, the rest come from the smooth fit."""
    N, H, W, _ = frames_u8.shape
    gray = frames_u8.mean(3, dtype=np.float32)
    aperture = cv2.erode((gray.mean(0) > dark).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    apf = aperture.astype(np.float32)
    s = 0.12 * max(H, W)

    def fit(weight_fn):
        acc = np.zeros((H, W, 3), np.float32)
        cnt = np.zeros((H, W), np.float32)
        for i in range(0, N, 32):
            f = frames_u8[i:i + 32].astype(np.float32)
            w = weight_fn(f) * apf
            acc += np.einsum("nhw,nhwc->hwc", w, f)
            cnt += w.sum(0)
        sharp = acc / np.maximum(cnt, 1e-3)[..., None]
        smooth = _blur(acc, s) / np.maximum(_blur(cnt, s), 1e-3)[..., None]
        return sharp, smooth, cnt

    # start: bright, grey observations (the backdrop) over coloured or dark specimen
    _, smooth, _ = fit(lambda f: ((f.max(3) - f.min(3) < 30) & (f.mean(3) > 100)).astype(np.float32))
    for it in range(iters):
        sharp, smooth_new, cnt = fit(lambda f: np.exp(-(np.abs(f - smooth).max(3) / sigma) ** 2))
        smooth = smooth_new
    known = np.clip(cnt / max(4.0, 0.15 * N), 0, 1)[..., None]
    plate = sharp * known + smooth * (1 - known)
    return aperture, np.clip(plate, 0, 255).astype(np.uint8)


def _inpaint(img, known):
    s = max(4.0, 0.06 * max(img.shape[:2]))
    out = img.copy()
    for sc in (s, 2 * s, 4 * s):              # progressively wider fill for big holes
        fill = _blur(img * known[..., None], sc) / np.maximum(_blur(known, sc), 1e-4)[..., None]
        w = np.clip(_blur(known, sc) * 20, 0, 1)[..., None]
        hole = (known < 0.5)[..., None]
        out = np.where(hole, fill * w + out * (1 - w) if sc > s else fill, out)
    return np.where((known > 0.5)[..., None], _blur(img, 1.0), out)


def mattes(frames_u8, plate, aperture, lo=8.0, hi=24.0, fill_holes=True, hole_frac=0.015):
    """Soft foreground matte per frame (float16 0..1) from the colour difference to the plate.
    Small specks are removed; backdrop seen through gaps between petals stays transparent."""
    out = []
    p = plate.astype(np.float32)
    for f in frames_u8:
        d = np.abs(f.astype(np.float32) - p)
        # colour difference plus a chroma term (pale petals differ from the grey backdrop
        # more in hue than in brightness)
        fc = f.astype(np.float32)
        ch = np.abs((fc - fc.mean(2, keepdims=True)) - (p - p.mean(2, keepdims=True))).max(2)
        d = _blur(np.maximum(d.max(2) * 0.7 + d.mean(2) * 0.3, 1.6 * ch), 1.0)
        a = np.clip((d - lo) / (hi - lo), 0, 1)
        hard = (a > 0.5).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
        big = np.zeros(n, bool)
        big[1:] = st[1:, cv2.CC_STAT_AREA] >= 0.002 * hard.size
        keep = big[lab]
        keep_soft = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        a = np.where(keep_soft, a, 0)
        if fill_holes:                         # pale petal patches close to the backdrop colour
            n, lab, st, _ = cv2.connectedComponentsWithStats((a < 0.5).astype(np.uint8), connectivity=4)
            small = np.zeros(n, bool)
            small[1:] = st[1:, cv2.CC_STAT_AREA] < hole_frac * a.size
            touches = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            small[touches] = False
            a = np.maximum(a, small[lab].astype(np.float32))
        a *= aperture
        out.append(a.astype(np.float16))
    return np.stack(out)


# ---------------------------------------------------------------- rig

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Rig:
    def __init__(self, W, H, per_turn, fov_deg=11.0, axis_x=0.0, tilt=0.0, elev=0.0, n_frames=None):
        self.W, self.H = W, H
        self.fov = fov_deg
        self.per_turn = per_turn
        self.axis_x, self.tilt, self.elev = axis_x, tilt, elev       # world units, radians
        self.n_frames = n_frames
        self.poses = None        # per picture (turntable angle, extra elevation); None = one even sweep

    def pose(self, k):
        return self.poses[k] if self.poses is not None else (k * self.step, 0.0)

    def view_of(self, k):
        return self.view(*self.pose(k))

    def project_view(self, X, k, scale=1.0):
        theta, d_elev = self.pose(k)
        return self.project(X, theta, scale, d_elev)

    @property
    def D(self):
        return 1.0 / math.tan(math.radians(self.fov) / 2)

    @property
    def f(self):
        return (self.H / 2) / math.tan(math.radians(self.fov) / 2)

    @property
    def step(self):
        return 2 * math.pi / self.per_turn

    def view(self, theta, d_elev=0.0):
        R = rot_z(self.tilt) @ rot_x(self.elev + d_elev) @ rot_y(theta)
        t = np.array([self.axis_x, 0.0, self.D])
        return R, t

    def project(self, X, theta, scale=1.0, d_elev=0.0):
        R, t = self.view(theta, d_elev)
        p = X @ R.T + t
        f = self.f * scale
        return f * p[:, 0] / p[:, 2] + self.W * scale / 2, f * p[:, 1] / p[:, 2] + self.H * scale / 2, p[:, 2]

    def to_json(self):
        return dict(W=self.W, H=self.H, fov=self.fov, per_turn=self.per_turn, axis_x=self.axis_x,
                    tilt=self.tilt, elev=self.elev, D=self.D, f=self.f, n_frames=self.n_frames)

    def copy(self, **kw):
        r = Rig(self.W, self.H, self.per_turn, self.fov, self.axis_x, self.tilt, self.elev, self.n_frames)
        for k, v in kw.items():
            setattr(r, k, v)
        return r


def estimate_axis(sil, per_turn):
    """Axis line in the image from silhouettes: with a near-orthographic camera the silhouette
    half a turn later is the mirror image across the axis. Returns (axis x px, tilt deg)."""
    N, H, W = sil.shape
    S = sil.astype(np.float32)
    half = int(round(per_turn / 2))
    ap = np.ones((H, W), np.float32)

    def score(roll, cx):
        th = math.radians(roll)
        n = np.array([math.cos(th), math.sin(th)])
        Rm = np.eye(2) - 2 * np.outer(n, n)
        p0 = np.array([cx, H / 2])
        M = np.hstack([Rm, (p0 - Rm @ p0)[:, None]]).astype(np.float32)
        am = cv2.warpAffine(ap, M, (W, H))
        e = [(np.abs(S[k] - cv2.warpAffine(S[k + half], M, (W, H))) * am).sum() / am.sum()
             for k in range(0, N - half, max(1, (N - half) // 16))]
        return float(np.mean(e))

    best = (1e9, 0.0, W / 2)
    for roll in np.arange(-20, 20.1, 2.0):
        for cx in np.linspace(0.25 * W, 0.75 * W, 26):
            e = score(roll, cx)
            if e < best[0]:
                best = (e, roll, cx)
    e0, r0, c0 = best
    for roll in np.arange(r0 - 2, r0 + 2.01, 0.5):
        for cx in np.arange(c0 - 0.02 * W, c0 + 0.0201 * W, 0.005 * W):
            e = score(roll, cx)
            if e < best[0]:
                best = (e, roll, cx)
    return best[2], best[1]


# ---------------------------------------------------------------- visual hull

def grid_points(rig, res, margin=1.15):
    """Voxel centres of a box around the turntable axis covering the field of view."""
    half_h = 1.0 * margin
    r = (rig.W / rig.H + abs(rig.axis_x)) * margin
    ny = int(round(res * half_h / r)) if r > half_h else res
    nx = res
    xs = np.linspace(-r, r, nx)
    ys = np.linspace(-half_h, half_h, ny)
    X, Y, Z = np.meshgrid(xs, ys, xs, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32), (nx, ny, nx), (xs, ys, xs)


def carve(points, rig, sil, aperture, views, scale=1.0, min_frac=0.92, early_out=False, min_judged=0.3):
    """Keep points that project inside the silhouette in at least min_frac of the views that can
    judge them (inside the frame and the aperture). Points the camera never sees (below the frame
    edge) are kept only if some view judges them."""
    N, H, W = sil.shape
    if early_out:                    # big grids: drop points as soon as enough views reject them
        views = list(views)
        alive = np.arange(len(points))
        out_cnt = np.zeros(len(points), np.int32)
        for k in np.random.default_rng(0).permutation(views):
            u, v, _ = rig.project_view(points[alive], k, scale)
            ui, vi = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
            ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            uu, vv = np.clip(ui, 0, W - 1), np.clip(vi, 0, H - 1)
            ok &= aperture[vv, uu]
            out_cnt[alive] += ok & ~sil[k, vv, uu]
            alive = alive[out_cnt[alive] <= (1 - min_frac) * len(views)]
        keep = np.zeros(len(points), bool)
        keep[alive] = True
        return keep & carve(points, rig, sil, aperture, views[::4], scale, 0.0, min_judged=min_judged)
    inside = np.zeros(len(points), np.int32)
    judged = np.zeros(len(points), np.int32)
    for k in views:
        u, v, _ = rig.project_view(points, k, scale)
        ui, vi = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        uu, vv = np.clip(ui, 0, W - 1), np.clip(vi, 0, H - 1)
        ok &= aperture[vv, uu]
        judged += ok
        inside += ok & sil[k, vv, uu]
    return (inside >= min_frac * judged) & (judged >= max(1, min_judged * len(list(views))))


def coverage(points_in, rig, sil, aperture, views, scale=1.0, voxel_px=1.5):
    """How well the hull explains the silhouettes: mean IoU between each silhouette and the
    projection of the hull (splatted voxel centres, closed by a small dilation)."""
    N, H, W = sil.shape
    k = max(1, int(round(voxel_px)))
    kern = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
    ious = []
    for i in views:
        u, v, _ = rig.project_view(points_in, i, scale)
        ui, vi = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        m = np.zeros((H, W), np.uint8)
        m[vi[ok], ui[ok]] = 1
        m = cv2.dilate(m, kern) > 0
        m &= aperture
        s = sil[i] & aperture
        ious.append((m & s).sum() / max(1, (m | s).sum()))
    return float(np.mean(ious))


def calibrate(rig, sil, aperture, scale=0.25, res=72, rounds=3, log=print):
    """Refine axis offset, tilt, camera elevation, frames per turn and field of view by
    coordinate search, maximising how well the visual hull reproduces the silhouettes."""
    N, H, W = sil.shape
    w, h = int(W * scale), int(H * scale)
    s = np.stack([cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) for a in sil]) > 0.5
    ap = cv2.resize(aperture.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    views = list(range(0, N, 4))

    def score(r):
        P, _, _ = grid_points(r, res)
        keep = carve(P, r, s, ap, views, scale)
        return coverage(P[keep], r, s, ap, views[1::2], scale) if keep.any() else 0.0

    best = score(rig)
    log(f"calibration start: silhouette IoU {best:.4f}")
    steps = {"elev": math.radians(4), "axis_x": 0.03, "tilt": math.radians(2), "per_turn": 1.0, "fov_deg": 3.0}
    for rnd in range(rounds):
        for k, dv in steps.items():
            for sgn in (1, -1):
                while True:
                    attr = "fov" if k == "fov_deg" else k
                    c = rig.copy(**{attr: getattr(rig, attr) + sgn * dv})
                    sc_ = score(c)
                    if sc_ > best + 1e-4:
                        rig, best = c, sc_
                    else:
                        break
        steps = {k: v / 2 for k, v in steps.items()}
    log(f"calibrated: IoU {best:.4f}, axis_x {rig.axis_x:+.4f}, tilt {math.degrees(rig.tilt):+.1f} deg, "
        f"elevation {math.degrees(rig.elev):+.1f} deg, {rig.per_turn:.2f} frames/turn, fov {rig.fov:.2f} deg")
    return rig, best


def hull_mesh(occ, axes, target_faces=60000, smooth=1.0):
    """Marching cubes on the (lightly smoothed) occupancy grid, then quadric decimation.
    Returns float32 vertices [V,3] in rig world coordinates and uint32 faces [F,3]."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    vol = gaussian_filter(occ.astype(np.float32), smooth)
    vol = np.pad(vol, 1)
    verts, faces, _, _ = marching_cubes(vol, 0.5)
    verts -= 1
    for d in range(3):                       # index space -> world
        a = axes[d]
        verts[:, d] = a[0] + verts[:, d] * (a[1] - a[0])
    try:
        import fast_simplification
        if len(faces) > target_faces:
            verts, faces = fast_simplification.simplify(verts.astype(np.float32), faces.astype(np.int32),
                                                        1 - target_faces / len(faces))
    except ImportError:
        print("fast_simplification not installed: mesh left at full size")
    return verts.astype(np.float32), faces.astype(np.uint32)


def _bilinear(img, x, y):
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001)
    y = np.clip(y, 0, H - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def photo_carve(occ, axes, rig, frames_u8, alpha, scale=0.5, view_step=2, lag=4, max_diff=22.0,
                max_bg=0.15, min_pairs=3, iters=40, rings=(), log=print):
    """Space carving by photo-consistency (after Kutulakos and Seitz 2000) inside the visual hull.

    Repeatedly takes the surface voxels of the current volume, finds the views in which each is
    visible (z-buffer of the surface voxels), and removes voxels whose colour disagrees between
    views lag * view_step frames apart (about 11 degrees by default), or that land on backdrop in
    too many views. Comparing nearby views only, rather than all of them, keeps slow lighting
    changes over the turn from counting as inconsistency. This opens concavities the
    silhouettes cannot see, like the cup of a flower.

    rings: further groups of picture numbers, each a sparser sweep at its own height (about 7
    degrees apart), compared with the next picture of the same ring."""
    from scipy.ndimage import binary_erosion, minimum_filter
    N, H0, W0, _ = frames_u8.shape
    Hs, Ws = int(H0 * scale), int(W0 * scale)
    imgs = np.stack([cv2.resize(f, (Ws, Hs), interpolation=cv2.INTER_AREA) for f in frames_u8]).astype(np.float32)
    als = np.stack([cv2.resize(a.astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_AREA) for a in alpha])
    sweep = list(range(0, N - sum(len(r) for r in rings), view_step))
    views, slots, starts = list(sweep), [i % lag for i in range(len(sweep))], {0}
    for r in rings:
        starts.add(len(views))
        views += list(r)
        slots += [0] * len(r)
    occ = occ.copy()
    xs, ys, zs = axes
    R = [rig.view_of(k)[0] for k in views]
    t = np.array([rig.axis_x, 0.0, rig.D])
    f = rig.f * scale
    vox = (xs[1] - xs[0]) * 1.5
    for it in range(iters):
        surf = occ & ~binary_erosion(occ, border_value=0)
        idx = np.argwhere(surf)
        P = np.stack([xs[idx[:, 0]], ys[idx[:, 1]], zs[idx[:, 2]]], 1)
        n = len(P)
        ring = np.zeros((lag, n, 3), np.float32)
        ring_ok = np.zeros((lag, n), bool)
        d2 = np.zeros(n, np.float64)
        pairs = np.zeros(n, np.int32)
        bg = np.zeros(n, np.int32)
        seen = np.zeros(n, np.int32)
        for vi, k in enumerate(views):
            if vi in starts:
                ring_ok[:] = False
            pc = P @ R[vi].T + t
            u = f * pc[:, 0] / pc[:, 2] + Ws / 2
            v = f * pc[:, 1] / pc[:, 2] + Hs / 2
            ui, vv = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
            ok = (ui >= 0) & (ui < Ws) & (vv >= 0) & (vv < Hs)
            zb = np.full((Hs, Ws), np.inf, np.float32)
            np.minimum.at(zb, (vv[ok], ui[ok]), pc[ok, 2].astype(np.float32))
            zb = minimum_filter(zb, 3)              # close pin holes between splatted voxels
            uc, vc = np.clip(ui, 0, Ws - 1), np.clip(vv, 0, Hs - 1)
            vis = ok & (pc[:, 2] <= zb[vc, uc] + vox)
            a = als[k, vc, uc]
            fg = vis & (a > 0.5)
            seen += vis
            bg += vis & (a < 0.2)
            c = _bilinear(imgs[k], u - 0.5, v - 0.5)
            slot = slots[vi]
            both = fg & ring_ok[slot]
            d2[both] += ((c[both] - ring[slot, both]) ** 2).mean(1)
            pairs += both
            ring[slot] = c
            ring_ok[slot] = fg
        rms = np.sqrt(d2 / np.maximum(pairs, 1))
        bad = ((pairs >= min_pairs) & (rms > max_diff)) | ((seen >= min_pairs) & (bg > max_bg * seen))
        occ[tuple(idx[bad].T)] = False
        log(f"photo carve {it}: {n} surface voxels, removed {bad.sum()} "
            f"(colour {((pairs >= min_pairs) & (rms > max_diff)).sum()}, backdrop {((seen >= min_pairs) & (bg > max_bg * seen)).sum()})")
        if bad.sum() < 0.002 * n:
            break
    return occ


def vertex_normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if (n * (v - v.mean(0))).sum() < 0:          # point outwards whatever the winding
        n = -n
    return n


def bake_colors(v, f, occ, axes, rig, frames_u8, alpha, scale=0.5, view_step=1, fill_iters=300, log=print):
    """Colour per mesh vertex from every frame that sees it (weighted by how squarely it faces
    the camera and by the matte), used where no nearby photo sees a surface. Vertices no frame
    sees get colours diffused from their neighbours. Returns (rgb uint8 [V,3], seen weight [V])."""
    from scipy.ndimage import binary_erosion, minimum_filter
    import scipy.sparse as sp
    N, H0, W0, _ = frames_u8.shape
    Hs, Ws = int(H0 * scale), int(W0 * scale)
    xs, ys, zs = axes
    surf = occ & ~binary_erosion(occ, border_value=0)
    idx = np.argwhere(surf)
    S = np.stack([xs[idx[:, 0]], ys[idx[:, 1]], zs[idx[:, 2]]], 1)
    nrm = vertex_normals(v, f)
    t = np.array([rig.axis_x, 0.0, rig.D])
    fs = rig.f * scale
    vox = (xs[1] - xs[0]) * 2.0
    acc = np.zeros((len(v), 3))
    wsum = np.zeros(len(v))
    for k in range(0, N, view_step):
        img = cv2.resize(frames_u8[k], (Ws, Hs), interpolation=cv2.INTER_AREA).astype(np.float32)
        al = cv2.resize(alpha[k].astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_AREA)
        R, _ = rig.view_of(k)
        zb = np.full((Hs, Ws), np.inf, np.float32)
        for Q in (S, v):
            pc = Q @ R.T + t
            u = np.floor(fs * pc[:, 0] / pc[:, 2] + Ws / 2).astype(np.int32)
            w_ = np.floor(fs * pc[:, 1] / pc[:, 2] + Hs / 2).astype(np.int32)
            ok = (u >= 0) & (u < Ws) & (w_ >= 0) & (w_ < Hs)
            np.minimum.at(zb, (w_[ok], u[ok]), pc[ok, 2].astype(np.float32))
        zb = minimum_filter(zb, 3)
        pc = v @ R.T + t
        u = fs * pc[:, 0] / pc[:, 2] + Ws / 2
        w_ = fs * pc[:, 1] / pc[:, 2] + Hs / 2
        ui, wi = np.clip(u.astype(np.int32), 0, Ws - 1), np.clip(w_.astype(np.int32), 0, Hs - 1)
        ok = (u >= 0) & (u < Ws) & (w_ >= 0) & (w_ < Hs) & (pc[:, 2] <= zb[wi, ui] + vox)
        cam = -(R.T @ t)
        d = cam[None] - v
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        facing = np.clip((nrm * d).sum(1), 0, 1)
        a = _bilinear(al[..., None], u - 0.5, w_ - 0.5)[:, 0]
        wt = ok * facing ** 2 * np.clip((a - 0.3) / 0.5, 0, 1)
        acc += wt[:, None] * _bilinear(img, u - 0.5, w_ - 0.5)
        wsum += wt
    rgb = acc / np.maximum(wsum, 1e-9)[:, None]
    seen = wsum
    known = seen > 0.05
    log(f"baked vertex colours: {known.mean() * 100:.1f}% of vertices seen by some frame")
    # diffuse into unseen vertices over the mesh graph
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(v),) * 2).tocsr()
    A.data[:] = 1
    deg = np.asarray(A.sum(1)).ravel()
    cur = np.where(known[:, None], rgb, 0.0)
    kw = known.astype(np.float64)
    for _ in range(fill_iters):
        nb = A @ (cur * kw[:, None])
        nw = A @ kw
        upd = (~known) & (nw > 0)
        cur[upd] = nb[upd] / nw[upd, None]
        kw = np.where(known, 1.0, np.where(nw > 0, np.minimum(1.0, kw + 0.5), kw))
    if (kw == 0).any():
        cur[kw == 0] = rgb[known].mean(0) if known.any() else 128
    return np.clip(cur, 0, 255).astype(np.uint8), seen.astype(np.float32)
