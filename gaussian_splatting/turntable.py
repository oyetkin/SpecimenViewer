"""Turntable scan loading and camera rig for fixed-camera, rotating-specimen scans.

The camera never moves and the specimen spins about one axis, so the static backdrop,
vignette and lens smudges are the same in every frame while the specimen is not. We model
that directly instead of masking by hand:

* the camera poses are synthetic: frame k sees the specimen rotated by k * step about the
  turntable axis. Feature-based SfM (SIFT/COLMAP) fails on these soft, shallow-depth-of-field
  frames, so the poses come from the rig geometry and a few rig parameters (axis tilt and
  offset in the image, camera elevation, degrees per step) are refined during training.
* the background is a fixed image estimated from pixels that never change across the sweep,
  inpainted where the specimen always sits, plus small learned low-frequency residuals (a
  global one and one per frame, for exposure flicker and moving shadows on the backdrop).
* the black aperture corners are left out of the loss.
"""
import glob
import math
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from splat_core import rot_x, rot_y, rot_z


def list_frames(folder):
    files = [f for f in glob.glob(os.path.join(folder, "*")) if re.search(r"\.(png|jpe?g)$", f, re.I)
             and not os.path.basename(f).lower().startswith(("preview", "xpreview"))]
    key = lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(f))]
    return sorted(files, key=key)


def load_frames(folder, scale=0.5, reverse=False):
    files = list_frames(folder)
    if not files:
        raise SystemExit(f"no frames found in {folder}")
    if reverse:
        files = files[::-1]
    ims = []
    for f in files:
        im = Image.open(f).convert("RGB")
        if scale != 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BOX)
        ims.append(np.asarray(im))
    return np.stack(ims), files


def normalize_exposure(frames_u8, dark=25):
    """Divide out per-frame exposure flicker (auto exposure or mains-frequency lighting): each
    frame's gain is the median ratio to the per-pixel median frame over the lit aperture. Without
    this a flickering scan (360tarama1 varies by +-10%) marks the whole backdrop as moving, so
    silhouettes, the visual hull and the backdrop estimate all fail."""
    f = frames_u8.astype(np.float32)
    med = np.median(f, 0)
    lit = med.mean(2) > dark
    gain = np.median((f[:, lit] / np.maximum(med[lit], 1)).reshape(len(f), -1), 1)
    print(f"exposure gain per frame: {gain.min():.3f} .. {gain.max():.3f}")
    return np.clip(f / gain[:, None, None, None] + 0.5, 0, 255).astype(np.uint8), gain


def frames_per_turn(frames_u8):
    """Frames in one 360 degree turn, from image similarity (shared with pack360.py)."""
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from pack360 import detect_turn
        r = detect_turn([Image.fromarray(f) for f in frames_u8])
        if r:
            print(f"frames per turn: {r[0]:.2f} ({r[2]})")
            return r[0]
    except Exception as e:                       # pragma: no cover
        print("turn detection unavailable:", e)
    return float(len(frames_u8))


def _blur(a, s):
    import cv2
    return cv2.GaussianBlur(a, (0, 0), s)


def estimate_background(frames_u8, static_std=6.0, dark=25):
    """Returns (aperture mask [H,W] bool, background [H,W,3] float in 0..1, silhouettes [N,H,W] bool)."""
    import cv2
    f = frames_u8.astype(np.float32)
    gray = f.mean(3)
    mean_g = gray.mean(0)
    std = gray.std(0)
    aperture = cv2.erode((mean_g > dark).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    static = (std < static_std) & aperture
    # static pixels enclosed by moving ones are a rotationally symmetric part of the specimen
    # sitting on the axis (an LED dome), not backdrop: keep only static regions that reach
    # the aperture edge or the frame border
    n, lab = cv2.connectedComponents(static.astype(np.uint8), connectivity=4)
    edge = cv2.dilate((~aperture).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    edge[[0, -1], :] = True
    edge[:, [0, -1]] = True
    keep = np.unique(lab[edge & static])
    static = np.isin(lab, keep[keep > 0]).astype(np.float32)
    mean = f.mean(0)
    s = max(4.0, 0.12 * max(mean.shape[:2]))
    fill = _blur(mean * static[..., None], s) / np.maximum(_blur(static, s), 1e-4)[..., None]
    bg = np.where(static[..., None] > 0, _blur(mean, 1.5), fill)
    diff = np.abs(f - bg).max(3)
    sil = np.stack([_blur(d, 2) for d in diff]) > 18
    return aperture, np.clip(bg / 255.0, 0, 1), sil & aperture


def estimate_axis(sil, per_turn):
    """Find the turntable axis in the image from silhouettes: with a nearly orthographic camera,
    the silhouette half a turn later is the mirror image across the axis. Returns
    (axis x in pixels at mid height, axis tilt in degrees)."""
    import cv2
    N, H, W = sil.shape
    S = sil.astype(np.float32)
    half = int(round(per_turn / 2))
    ap = np.ones((H, W), np.float32)
    best = (1e9, 0.0, W / 2)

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

    for roll in np.arange(-24, 24.1, 2.0):
        for cx in np.linspace(0.2 * W, 0.8 * W, 31):
            e = score(roll, cx)
            if e < best[0]:
                best = (e, roll, cx)
    e0, r0, c0 = best                                  # refine
    for roll in np.arange(r0 - 2, r0 + 2.01, 0.5):
        for cx in np.arange(c0 - 0.02 * W, c0 + 0.0201 * W, 0.005 * W):
            e = score(roll, cx)
            if e < best[0]:
                best = (e, roll, cx)
    print(f"turntable axis: x={best[2] / W:.3f} of width, tilt {best[1]:+.1f} deg (mirror error {best[0]:.3f})")
    return best[2], best[1]


def sharpness_weights(frames_u8, sigma=3.0):
    """Per-pixel focus measure (smoothed Laplacian energy), 0..1 per frame. Used to weight the
    photometric loss so every surface patch is learned mostly from the views in which it was
    in focus: a multi-view alternative to focus stacking with no extra captures."""
    import cv2
    out = []
    for f in frames_u8:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        lap = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 0.8), cv2.CV_32F) ** 2
        e = _blur(lap, sigma)
        out.append(e / (np.percentile(e, 99) + 1e-8))
    return np.clip(np.stack(out), 0, 1).astype(np.float16)


class TurntableRig(torch.nn.Module):
    """Fixed camera looking at a specimen that turns about the world y axis.

    world -> camera: X_c = Rz(tilt) Rx(elev) Ry(theta_k) X + (axis_x, 0, D)
    theta_k = k * step. tilt, elev, axis_x and step are refined during training."""

    def __init__(self, H, W, n_frames, per_turn, fov_deg=11.0, axis_px=None, tilt_deg=0.0):
        super().__init__()
        self.H, self.W, self.n_frames = H, W, n_frames
        self.f = (H / 2) / math.tan(math.radians(fov_deg) / 2)
        self.D = 1.0 / math.tan(math.radians(fov_deg) / 2)      # image height spans ~2 world units
        ax = 0.0 if axis_px is None else (axis_px - W / 2) / self.f * self.D
        self.axis_x = torch.nn.Parameter(torch.tensor(float(ax)))
        self.tilt = torch.nn.Parameter(torch.tensor(math.radians(tilt_deg)))
        self.elev = torch.nn.Parameter(torch.tensor(0.0))
        self.log_step = torch.nn.Parameter(torch.tensor(math.log(2 * math.pi / per_turn)))

    def theta(self, k):
        return torch.exp(self.log_step) * k

    def view(self, theta, elev=None, scale=1.0, dist=None):
        """World->camera rotation, translation, intrinsics and camera centre for a spin angle
        theta (radians, tensor). elev overrides the learned elevation (radians, extra on top)."""
        e = self.elev if elev is None else self.elev + elev
        Rc = rot_z(self.tilt) @ rot_x(e)
        W_ = Rc @ rot_y(theta)
        D = self.D if dist is None else dist
        t = torch.stack([self.axis_x, torch.zeros(()), torch.tensor(float(D))])
        centre = -(W_.T @ t)
        f = self.f * scale * (D / self.D)
        return W_, t, f, f, self.W * scale / 2, self.H * scale / 2, centre


def init_points(n, rig, radius=None, seed=0):
    """Random points in a cylinder around the turntable axis covering the field of view."""
    g = torch.Generator().manual_seed(seed)
    half_h = 1.0
    half_w = half_h * rig.W / rig.H
    r = (half_w + abs(float(rig.axis_x.detach()))) if radius is None else radius
    rho = r * torch.sqrt(torch.rand(n, generator=g))
    phi = 2 * math.pi * torch.rand(n, generator=g)
    y = (torch.rand(n, generator=g) * 2 - 1) * half_h * 1.15
    return torch.stack([rho * torch.cos(phi), y, rho * torch.sin(phi)], 1)


def dilate_silhouettes(sil, px):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    out = []
    for s in sil:
        d = cv2.dilate(s.astype(np.uint8), k)
        # fill holes (e.g. the clear dome of an LED shows only its outline)
        h, w = d.shape
        ff = np.pad(d, 1).copy()
        cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
        out.append(ff[1:-1, 1:-1] != 2)
    return np.stack(out)


@torch.no_grad()
def carve(points, rig, sil, aperture, views=None, min_frac=0.9, min_judged=0.0):
    """Visual-hull test: keep points that project inside the (dilated) silhouette in at least
    min_frac of the views that can judge them (inside the frame and the aperture). The
    backdrop never rotates, so without this the optimiser happily paints it with a shell of
    splats that looks right from every angle. min_judged drops points that fewer than that
    fraction of the views can judge."""
    N, H, W = sil.shape
    views = list(range(N) if views is None else views)
    sil_t = torch.from_numpy(sil)
    ap_t = torch.from_numpy(aperture)
    inside = torch.zeros(points.shape[0])
    judged = torch.zeros(points.shape[0])
    for k in views:
        Wm, t, fx, fy, cx, cy, _ = rig.view(rig.theta(torch.tensor(float(k))))
        p = points @ Wm.T + t
        u = (fx * p[:, 0] / p[:, 2] + cx).floor().long()
        v = (fy * p[:, 1] / p[:, 2] + cy).floor().long()
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        uu, vv = u.clamp(0, W - 1), v.clamp(0, H - 1)
        ok &= ap_t[vv, uu]
        judged += ok.float()
        inside += (ok & sil_t[k, vv, uu]).float()
    return (inside >= min_frac * judged) & (judged > min_judged * len(views))
