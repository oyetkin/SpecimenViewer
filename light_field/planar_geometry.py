"""Planar camera grid (a camera that travels sideways over a specimen that lies still): photos, depth, layers.

Frame of reference: the middle photo's camera, x right, y down, z away, camera height above the sheet = 1. Heights h
are measured from the sheet towards the camera, so a point at height h on the middle photo's ray r is at
r (1 - h) / (r . n), where n . X = 1 is the sheet.
"""
import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt


class Grid:
    """The photos of one raster scan and where each was taken."""

    def __init__(self, folder, cameras):
        files = sorted(f for f in glob.glob(os.path.join(folder, "*")) if re.search(r"\.(jpe?g|png)$", f, re.I))
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        with ThreadPoolExecutor() as ex:
            self.photos = list(ex.map(lambda f: np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")), files))
        self.H, self.W = self.photos[0].shape[:2]
        c = np.load(cameras)
        self.R = np.stack([cv2.Rodrigues(w)[0] for w in c["w"]])
        self.t, self.sheet, self.place = c["t"], c["paper"], c["place"]
        if len(self.t) != len(files):
            raise SystemExit(f"{len(files)} photos but {len(self.t)} cameras")
        f = float(c["f"])
        self.K = np.array([[f, 0, (self.W - 1) / 2], [0, f, (self.H - 1) / 2], [0, 0, 1]])
        self.f = f
        self.eye = -np.einsum("nji,nj->ni", self.R, self.t)
        self.ref = int(np.argmin(np.abs(self.t).sum(1)))

    def rays(self, px, py):
        return np.stack([(px - self.K[0, 2]) / self.f, (py - self.K[1, 2]) / self.f, np.ones_like(px, float)], -1)

    def points(self, px, py, h):
        r = self.rays(px, py)
        return r * ((1 - h) / (r @ self.sheet))[..., None]

    def matrix(self, i):
        """3 x 4: point in the frame above -> pixel of photo i, homogeneous."""
        return self.K @ np.column_stack([self.R[i], self.t[i]])

    def plane_warp(self, i, h):
        """Homography, middle photo's pixels -> photo i, for things at height h."""
        return self.K @ (self.R[i] + np.outer(self.t[i], self.sheet) / (1 - h)) @ np.linalg.inv(self.K)


def colourfulness(rgb):
    """0 on sheet, tape and shadow, 1 on the specimen: how far blue lies below the other two. The difference, not the
    ratio: light that the petals throw into the shadow makes it as yellow as they are, only much darker."""
    a = rgb.astype(np.float32)
    return np.clip((a[..., :2].max(-1) - a[..., 2] - 55) / 45, 0, 1)      # the viewer's shader has the same numbers


def specimen_mask(rgb):
    m = (colourfulness(cv2.GaussianBlur(rgb, (0, 0), 0.8)) > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    _, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    for k in range(1, n):
        if st[k, 4] < 200:                                      # dark gaps between florets
            m[lab == k] = 1
    return m > 0


def plane_sweep(g, heights, use=None, sigma=2.5):
    """Disagreement [planes, H, W] between the photos when each is laid on a plane at that height. The scan takes minutes and
    the specimen may sag meanwhile, so photos are compared with the ones of the same few columns (taken within a minute)."""
    use = np.arange(len(g.photos)) if use is None else use

    def prep(i):
        im = g.photos[i][..., :2].astype(np.float32).mean(-1)
        slow = cv2.GaussianBlur(cv2.resize(im, (g.W // 4, g.H // 4), interpolation=cv2.INTER_AREA), (0, 0), 6)
        return cv2.GaussianBlur(im, (0, 0), 0.7) / (cv2.resize(slow, (g.W, g.H)) + 8) * 150      # the phone's own shadow creeps in
    with ThreadPoolExecutor() as ex:
        flat = dict(zip(use, ex.map(prep, use)))
    groups = {}
    for i in use:
        groups.setdefault(int(g.place[i, 0]) // 4, []).append(i)

    def one(h):
        cost, n = np.zeros((g.H, g.W), np.float32), 0
        for members in groups.values():
            s = np.zeros((g.H, g.W), np.float32)
            q = np.zeros_like(s)
            for i in members:
                w = cv2.warpPerspective(flat[i], g.plane_warp(i, h), (g.W, g.H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                s += w
                q += w * w
            cost += np.maximum(q - s * s / len(members), 0)
            n += len(members)
        return cv2.GaussianBlur(np.minimum(cost / n, 400), (0, 0), sigma)
    with ThreadPoolExecutor() as ex:
        return np.stack(list(ex.map(one, heights)))


def height_map(cost, heights, mask, image, smooth=15.0, rounds=8):
    """Best height per pixel to a fraction of a plane, then smoothed inside the mask: strongly where the photos say little,
    not at all across a jump from one petal to the next."""
    k = np.clip(cost.argmin(0), 1, len(heights) - 2)
    a, b, c = (np.take_along_axis(cost, (k + d)[None], 0)[0] for d in (-1, 0, 1))
    bend = np.maximum(a + c - 2 * b, 1e-6)
    step = heights[1] - heights[0]
    raw = heights[k] + np.clip((a - c) / (2 * bend), -0.5, 0.5) * step
    sure = bend / (b + 2.0) * mask
    # stray minima: far from what most of the neighbourhood says
    h8 = np.uint8(np.clip((raw - heights[0]) / (heights[-1] - heights[0]), 0, 1) * 255)
    near = distance_transform_edt(~mask, return_indices=True)[1]
    med = cv2.medianBlur(h8[tuple(near)], 25).astype(np.float32) / 255 * (heights[-1] - heights[0]) + heights[0]
    sure = sure * (np.abs(raw - med) < 0.025) * (distance_transform_edt(mask) > 4)       # (the rim is compared together with the sheet)
    sure = np.minimum(sure / np.median(sure[mask]), 4).astype(np.float32) + 1e-4 * mask
    h = med.astype(np.float32)
    lum = cv2.GaussianBlur(image, (0, 0), 1).astype(np.float32).mean(-1)
    offs = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for r in range(rounds):                                     # weighted averages over neighbours that have a similar height
        for spread in (8, 4, 2, 1):
            num, den = sure * raw, sure.copy()
            for dy, dx in offs:
                for s in (spread, -spread):
                    M = np.float32([[1, 0, s * dx], [0, 1, s * dy]])
                    hn = cv2.warpAffine(h, M, h.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
                    mn = cv2.warpAffine(mask.astype(np.float32), M, h.shape[::-1])
                    ln = cv2.warpAffine(lum, M, h.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
                    w = smooth / spread * mn * np.exp(-((hn - h) / 0.012) ** 2) * np.exp(-np.abs(ln - lum) / 60)
                    num += w * hn
                    den += w
            h = np.where(mask, num / np.maximum(den, 1e-9), h).astype(np.float32)
    return h


def carpet(h, mask, step=2, rim=5, inside=6):
    """Mesh over the mask and a rim around it: pixel positions, heights, triangles, and `core`: 1 well inside, 0 on the rim, where
    each photo's own colours decide what is specimen."""
    solid = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0      # the very edge mixes with the sheet
    near = distance_transform_edt(~solid, return_indices=True)[1]
    ext = cv2.GaussianBlur(h[tuple(near)], (0, 0), 1.5)
    out = np.where(solid, h, ext)
    d = distance_transform_edt(mask) - distance_transform_edt(~mask)
    ys, xs = np.arange(0, h.shape[0], step), np.arange(0, h.shape[1], step)
    D = d[np.ix_(ys, xs)]
    keep = D > -rim
    quad = keep[:-1, :-1] & keep[1:, :-1] & keep[:-1, 1:] & keep[1:, 1:]
    idx = np.arange(D.size).reshape(D.shape)
    a, b, c, e = idx[:-1, :-1][quad], idx[:-1, 1:][quad], idx[1:, :-1][quad], idx[1:, 1:][quad]
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([b, e, c], 1)])
    used = np.unique(tri)
    new = np.zeros(D.size, np.int64)
    new[used] = np.arange(len(used))
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    px = np.stack([X.ravel()[used], Y.ravel()[used]], 1).astype(np.float32)
    return px, out[np.ix_(ys, xs)].ravel()[used].astype(np.float32), np.clip(D.ravel()[used] / inside, 0, 1).astype(np.float32), new[tri].astype(np.uint32)


def push_pull(img, known):
    """Fills what is not known with smooth averages of what is, from coarse to fine."""
    known = known.astype(np.float32)
    levels = [(img * known[..., None], known)]
    while min(levels[-1][1].shape) > 4:
        c, w = levels[-1]
        levels.append((cv2.pyrDown(c), cv2.pyrDown(w)))
    fill = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
    for c, w in levels[-2::-1]:
        a = np.clip(w * 4, 0, 1)[..., None]
        fill = c / np.maximum(w, 1e-6)[..., None] * a + cv2.pyrUp(fill, dstsize=w.shape[::-1]) * (1 - a)
    return fill


def membrane(img, known, shrink=4, rounds=3000):
    """Like push_pull, then relaxed until it meets its surroundings without a step (Laplace's equation, at reduced size)."""
    size = (img.shape[1] // shrink, img.shape[0] // shrink)
    w = cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    c = cv2.resize(img * known[..., None].astype(np.float32), size, interpolation=cv2.INTER_AREA) / np.maximum(w, 1e-6)[..., None]
    fixed = (w > 0.5)[..., None]
    x = np.where(fixed, c, cv2.resize(push_pull(img, known), size, interpolation=cv2.INTER_AREA))
    for _ in range(rounds):
        x = np.where(fixed, c, cv2.blur(x, (3, 3)))
    return cv2.resize(x, img.shape[1::-1], interpolation=cv2.INTER_CUBIC)


def cast_shadow(g, h, mask, sun, margin):
    """Where the specimen, as the height map has it, keeps the sun off the sheet: 0..1 in the pixels of sheet_plate."""
    ys, xs = np.nonzero(mask)
    X = g.points(xs.astype(float), ys.astype(float), h[mask])
    s = np.asarray(sun, float) / np.linalg.norm(sun)
    X = X + s * ((1 - X @ g.sheet) / (s @ g.sheet))[:, None]
    q = X[:, :2] / X[:, 2:] * g.f + [g.K[0, 2] + margin, g.K[1, 2] + margin]
    out = np.zeros((g.H + 2 * margin, g.W + 2 * margin), np.uint8)
    q = np.round(q).astype(int)
    ok = (q >= 0).all(1) & (q[:, 0] < out.shape[1]) & (q[:, 1] < out.shape[0])
    out[q[ok, 1], q[ok, 0]] = 1
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return cv2.GaussianBlur(out.astype(np.float32), (0, 0), 3)


def sheet_photo(g, i):
    """1 where photo i shows the sheet, clear of the specimen, of gaps inside it and of the photo's border."""
    free = colourfulness(cv2.GaussianBlur(g.photos[i], (0, 0), 1.2)) < 0.02
    solid = cv2.morphologyEx((~free).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    free = cv2.erode(1 - solid, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(free)
    small = np.flatnonzero(st[:, 4] < 4000)                     # slits between petals say nothing about the sheet around them
    free[np.isin(lab, small)] = 0
    return free


def sheet_plate(g, h, mask, sun=None, margin=30, light=(24, 32)):
    """The sheet without the specimen, in the middle photo's pixels plus a margin [H + 2m, W + 2m, 3]; where any photo saw
    it (0 = none, 1 = well inside); and for every photo how much brighter or darker its light is than the plate's, as a small picture [n, 32, 24, 3] in the
    photo's own frame (the camera's shadow travels with the camera).

    Nobody photographed the sheet under the specimen. It is filled in: sunlit and shaded sheet each smoothly from around it, and
    which of the two from the shadow that the height map casts (if the direction of the sunlight is given)."""
    shape = (g.W + 2 * margin, g.H + 2 * margin)
    shift = np.array([[1, 0, -margin], [0, 1, -margin], [0, 0, 1.0]])
    far = ((g.place - g.place[g.ref]) ** 2).sum(1)
    fl = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    with ThreadPoolExecutor() as ex:
        free = list(ex.map(lambda i: sheet_photo(g, i), range(len(g.photos))))
    if sun is not None:
        s = cast_shadow(g, h, mask, sun, margin)
        band = np.ones((15, 15), np.uint8)
        band = cv2.dilate(s, band) - cv2.erode(s, band)
        wide = cv2.dilate(s, np.ones((31, 31), np.uint8))       # (the specimen sags and the sun moves a little)

    def merge(lamps):
        """All photos on the sheet, evened out by their lamps, nearest to the middle first; then what is hidden."""
        def one(i):
            M = g.plane_warp(i, 0.0) @ shift
            im = g.photos[i].astype(np.float32)
            if lamps is not None:
                im = (im + 4) * np.exp2(-cv2.resize(lamps[i], (g.W, g.H), interpolation=cv2.INTER_LINEAR)) - 4
            return cv2.warpPerspective(im, M, shape, flags=fl), cv2.warpPerspective(free[i].astype(np.float32), M, shape, flags=fl), np.exp(-far[i] / 8) + 1e-5
        acc, wt = np.zeros((shape[1], shape[0], 3), np.float64), np.zeros((shape[1], shape[0]), np.float64)
        with ThreadPoolExecutor() as ex:
            for k in range(0, len(g.photos), 24):
                for im, f, w in ex.map(one, range(k, min(k + 24, len(g.photos)))):
                    q = (f > 0.99) * w
                    acc += im * q[..., None]
                    wt += q
        seen = wt > 3e-5
        img = np.where(seen[..., None], acc / np.maximum(wt, 1e-12)[..., None], 0).astype(np.float32)
        if sun is None:
            fill = membrane(img, seen)
        else:
            dark = membrane(img, seen & (s > 0.95) & (img.mean(-1) < 110))
            fill = dark * s[..., None] + membrane(img, seen & (wide < 0.05)) * (1 - s[..., None])
        sure = np.clip(distance_transform_edt(np.pad(seen, 1, mode="edge"))[1:-1, 1:-1] / 7, 0, 1).astype(np.float32)      # no hard edge between the two
        return img * sure[..., None] + fill * (1 - sure[..., None]), sure

    def lamp(i, plate):
        M = np.linalg.inv(shift) @ np.linalg.inv(g.plane_warp(i, 0.0))
        p = cv2.warpPerspective(plate, M, (g.W, g.H), flags=fl, borderMode=cv2.BORDER_REPLICATE)
        ok = free[i].astype(np.float32)
        if sun is not None:                                     # not at the edge of the specimen's shadow: it moved a little, the lamp must not follow
            ok *= cv2.warpPerspective(band, M, (g.W, g.H), flags=fl, borderMode=cv2.BORDER_REPLICATE) < 0.05
        small = lambda im: cv2.GaussianBlur(cv2.resize(im, (g.W // 8, g.H // 8), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
        w = small(ok)
        sm = lambda im: small(im.astype(np.float32) * ok[..., None]) / np.maximum(w, 1e-3)[..., None]       # sheet only: no yellow from next door
        ratio = np.clip((sm(g.photos[i]) + 4) / (sm(p) + 4), 0.25, 4)
        return cv2.resize(cv2.GaussianBlur(membrane(np.log2(ratio), w > 0.3, 2, 600), (0, 0), 2), light, interpolation=cv2.INTER_AREA)
    lamps = None
    for _ in range(3):                                          # what only far photos saw needs their light known first
        plate, sure = merge(lamps)
        with ThreadPoolExecutor() as ex:
            lamps = np.stack(list(ex.map(lambda i: lamp(i, plate), range(len(g.photos)))))
    return np.clip(plate + 0.5, 0, 255).astype(np.uint8), sure, lamps
