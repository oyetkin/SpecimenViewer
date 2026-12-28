"""Without a part list: one closed mesh carved from the outlines (visual hull), painted from the
photographs. Hollows that no outline shows, such as the throat of a flower, stay filled."""
import json
import os

import cv2
import numpy as np

from . import scan


def smooth(V, F, rounds=12):
    """Taubin smoothing: removes the voxel steps without shrinking."""
    import scipy.sparse as sp
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2)
    A.data[:] = 1
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds):
        for f in (0.5, -0.53):
            V = V + f * (A @ V - V)
    return V


def build(work, n=200):
    from scipy.ndimage import gaussian_filter, label
    from skimage.measure import marching_cubes
    z = np.load(os.path.join(work, "scan.npz"))
    frames, sil, lit, rig = z["frames"], z["sil"], z["lit"], json.loads(str(z["rig"]))
    N = min(len(frames), int(rig["per_turn"]))
    views = np.unique(np.linspace(0, N - 1, 72).round().astype(int))
    # thin petals vanish if the rig is off by a pixel or two: carve with slightly wider outlines
    # and close holes, which appear where a petal has the colour of the backdrop
    def tidy(m):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        out = np.zeros_like(m)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, 1, -1)
        return cv2.dilate(out, np.ones((5, 5), np.uint8)) > 0
    sil = np.stack([tidy(m) for m in sil])
    # stop above the lower edge of what the camera could see at the axis
    H = rig["size"][1]
    col = lit[:, int(np.clip(rig["size"][0] / 2 + rig["axis_x"] * H / 2, 0, rig["size"][0] - 1))]
    P, (ax, ay) = scan.grid_points(rig, n, (-1.05, float(np.nonzero(col)[0].max() / H * 2 - 1.12)))
    keep = np.zeros(len(P), bool)
    alive = scan.carve(rig, sil, lit, P, views[::9], 0.8, 0.12)        # quick first pass
    keep[alive] = scan.carve(rig, sil, lit, P[alive], views, 0.93, 0.45)
    vol = keep.reshape(n, n, n)
    lab, _ = label(vol)
    if lab.max() == 0:
        raise SystemExit("Nothing is left after carving: the outlines do not agree. Check --per_turn and --fov.")
    big = np.bincount(lab.ravel())[1:]
    vol = np.isin(lab, np.nonzero(big > 0.01 * big.max())[0] + 1)       # drop floating crumbs
    V, F, _, _ = marching_cubes(gaussian_filter(np.pad(vol, 1).astype(np.float32), 0.8), 0.5)
    V = smooth(V, F)
    V = np.stack([ax[0] + (V[:, 0] - 1) * (ax[1] - ax[0]), ay[0] + (V[:, 1] - 1) * (ay[1] - ay[0]),
                  ax[0] + (V[:, 2] - 1) * (ax[1] - ax[0])], 1)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for i in range(3):
        np.add.at(vn, F[:, i], nrm)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    if (vn * (V - V.mean(0))).sum(1).mean() < 0:
        vn, F = -vn, F[:, ::-1]
    # colour: average of the sharp, square-on frames that see each vertex
    W, H = rig["size"]
    acc, wsum = np.zeros((len(V), 3)), np.zeros(len(V))
    for k in views:
        x, y, d = scan.project(rig, V, k)
        xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
        ok = (xi >= 1) & (xi < W - 1) & (yi >= 1) & (yi < H - 1)
        xi, yi = np.where(ok, xi, 0), np.where(ok, yi, 0)
        buf = np.full((H, W), np.inf, np.float32)
        np.minimum.at(buf, (yi[ok], xi[ok]), d[ok].astype(np.float32))
        buf = cv2.erode(buf, np.ones((5, 5), np.uint8))
        R = scan.rotation(rig, k)
        c = -(vn @ R.T)[:, 2]
        inner = cv2.erode(sil[k].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        w = (ok & lit[yi, xi] & inner[yi, xi] & (d < buf[yi, xi] + 0.03)) * np.clip(c, 0, 1) ** 6
        acc += w[:, None] * frames[k][yi, xi]
        wsum += w
    seen = wsum > 1e-3
    col = np.zeros((len(V), 3))
    col[seen] = acc[seen] / wsum[seen, None]
    if seen.any():
        from scipy.spatial import cKDTree
        col[~seen] = col[seen][cKDTree(V[seen]).query(V[~seen])[1]]
    print(f"  {len(V)} vertices, {len(F)} faces, {seen.mean():.0%} of the surface photographed")
    np.savez_compressed(os.path.join(work, "hull.npz"), V=V.astype(np.float32), F=F.astype(np.int32),
                        C=col.clip(0, 255).astype(np.uint8), rig=json.dumps(rig))
