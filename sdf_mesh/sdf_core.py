"""Dense-grid signed distance field with NeuS volume rendering, sized for a CPU.

A neural SDF (NeuS, VolSDF) normally stores the surface in a large MLP and needs a GPU. Here
the SDF lives in a dense voxel grid (trilinear interpolation, as in DVGO / Voxurf), the colour
in a coarser feature grid plus a tiny MLP that takes the surface normal and view direction.
Only grid lookups and a small MLP run per sample, so a few thousand rays per step fit a laptop
CPU. The grid is started from the visual hull of the silhouettes, which is already close to the
answer, and refined coarse to fine.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


def backdrop_plate(frames_u8, aperture, sil_rough, min_count=12, dilate_px=7, degree=4):
    """Backdrop seen by the fixed camera. Per pixel, average the frames in which the pixel is
    clearly outside the (bloated) rough silhouette; where the specimen nearly always covers the
    pixel, fill with a smooth 2D polynomial fitted to the rest (the backdrop is a soft gradient).
    Returns float32 [H,W,3] in 0..1."""
    import cv2
    N, H, W, _ = frames_u8.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    acc = np.zeros((H, W, 3), np.float64)
    cnt = np.zeros((H, W), np.float64)
    for f, s in zip(frames_u8, sil_rough):
        m = (cv2.dilate(s.astype(np.uint8), k) == 0) & aperture
        acc += f * m[..., None]
        cnt += m
    mean = acc / np.maximum(cnt, 1)[..., None]
    good = (cnt >= min_count) & aperture
    yy, xx = np.mgrid[0:H, 0:W]
    x, y = (xx / W - 0.5) * 2, (yy / H - 0.5) * 2
    terms = [x ** i * y ** j for i in range(degree + 1) for j in range(degree + 1 - i)]
    A = np.stack([t[good] for t in terms], 1)
    fit = np.zeros((H, W, 3))
    for c in range(3):
        co, *_ = np.linalg.lstsq(A, mean[..., c][good], rcond=None)
        fit[..., c] = sum(cc * t for cc, t in zip(co, terms))
    bg = np.where(good[..., None], mean, fit).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.5)
    return np.clip(bg / 255.0, 0, 1)


def silhouettes(frames_u8, plate, aperture, thresh=20):
    import cv2
    out = []
    for f in frames_u8:
        d = np.abs(f.astype(np.float32) - plate * 255).max(2)
        out.append(cv2.GaussianBlur(d, (0, 0), 2) > thresh)
    return np.stack(out) & aperture


def _dilate(mask, it):
    from scipy.ndimage import binary_dilation
    return binary_dilation(mask, iterations=it)


def ray_box(o, d, bmin, bmax):
    inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t0 = (bmin - o) * inv
    t1 = (bmax - o) * inv
    tn = torch.minimum(t0, t1).amax(-1)
    tf = torch.maximum(t0, t1).amin(-1)
    return tn.clamp(min=0), tf


class ColorNet(torch.nn.Module):
    def __init__(self, feat, hidden=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(feat + 3 + 3 + 9, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 3))

    @staticmethod
    def sh2(d):
        x, y, z = d.unbind(-1)
        return torch.stack([x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y,
                            x * x, y * y, z * z, x * y * z], -1)

    def forward(self, feat, n, d):
        return torch.sigmoid(self.net(torch.cat([feat, n, d, self.sh2(d)], -1)))


class SDFGrid(torch.nn.Module):
    """sdf: [1,1,Z,Y,X] in world units; feat: [1,C,z,y,x] (coarser)."""

    def __init__(self, sdf0, bmin, bmax, feat_ch=12, feat_div=1.5):
        super().__init__()
        self.register_buffer("bmin", torch.as_tensor(bmin, dtype=torch.float32))
        self.register_buffer("bmax", torch.as_tensor(bmax, dtype=torch.float32))
        self.sdf = torch.nn.Parameter(torch.as_tensor(sdf0, dtype=torch.float32)[None, None].contiguous())
        Z, Y, X = sdf0.shape
        self.feat_div = feat_div
        fs = [max(8, round(s / feat_div)) for s in (Z, Y, X)]
        self.feat = torch.nn.Parameter(torch.randn(1, feat_ch, *fs) * 0.1)
        self.color = ColorNet(feat_ch)
        self.log_s = torch.nn.Parameter(torch.tensor(math.log(40.0)))  # NeuS inverse width
        # optional (lo, hi) range for the axis (y) component of the view direction fed to the colour
        # MLP. The scan only saw the specimen from one height, so for a camera far above or below,
        # view-dependent colour would be extrapolated (it turns dark); clamping keeps it to the
        # nearest photographed direction.
        self.view_band = None

    def band_dirs(self, d):
        if self.view_band is None:
            return d
        lo, hi = self.view_band
        y = d[:, 1].clamp(lo, hi)
        xz = d[:, [0, 2]]
        xz = xz / (xz.norm(dim=-1, keepdim=True) + 1e-6) * (1 - y ** 2).clamp(min=0).sqrt()[:, None]
        return torch.stack([xz[:, 0], y, xz[:, 1]], -1)

    @property
    def res(self):
        return self.sdf.shape[2:]

    def voxel(self):
        Z, Y, X = self.res
        ext = self.bmax - self.bmin
        return ext / torch.tensor([X - 1, Y - 1, Z - 1], dtype=torch.float32)

    def norm(self, p):
        return (p - self.bmin) / (self.bmax - self.bmin) * 2 - 1

    def sample(self, grid, p):
        g = self.norm(p).view(1, -1, 1, 1, 3)
        return F.grid_sample(grid, g, mode="bilinear", padding_mode="border", align_corners=True)[0, :, :, 0, 0].T

    def grad_grid(self):
        """Central-difference gradient of the SDF grid, [1,3,Z,Y,X] (x,y,z)."""
        s = F.pad(self.sdf, (1, 1, 1, 1, 1, 1), mode="replicate")
        h = self.voxel()
        gx = (s[..., 1:-1, 1:-1, 2:] - s[..., 1:-1, 1:-1, :-2]) / (2 * h[0])
        gy = (s[..., 1:-1, 2:, 1:-1] - s[..., 1:-1, :-2, 1:-1]) / (2 * h[1])
        gz = (s[..., 2:, 1:-1, 1:-1] - s[..., :-2, 1:-1, 1:-1]) / (2 * h[2])
        return torch.cat([gx, gy, gz], 1)

    def grad_at(self, p, with_lap=False):
        """SDF gradient (and Laplacian) at points from central differences one voxel apart."""
        h = self.voxel()
        off = torch.zeros(7, 3)
        for i in range(3):
            off[2 * i + 1, i] = h[i]
            off[2 * i + 2, i] = -h[i]
        v = self.sample(self.sdf, (p[:, None] + off).reshape(-1, 3)).view(-1, 7)
        g = torch.stack([(v[:, 2 * i + 1] - v[:, 2 * i + 2]) / (2 * h[i]) for i in range(3)], -1)
        if not with_lap:
            return g
        lap = sum((v[:, 2 * i + 1] + v[:, 2 * i + 2] - 2 * v[:, 0]) / h[i] ** 2 for i in range(3))
        return g, lap, v[:, 0]

    def laplacian(self):
        s = self.sdf
        return (s[..., 1:-1, 1:-1, 2:] + s[..., 1:-1, 1:-1, :-2] + s[..., 1:-1, 2:, 1:-1] + s[..., 1:-1, :-2, 1:-1]
                + s[..., 2:, 1:-1, 1:-1] + s[..., :-2, 1:-1, 1:-1] - 6 * s[..., 1:-1, 1:-1, 1:-1])

    @torch.no_grad()
    def auto_crop(self, margin=0.3):
        """Crop for display / printing when the specimen sits on a mount that runs out of the
        frame (clay, a pin, a stage): find the narrowest slice in the lower half (the neck where
        the specimen meets the mount), keep `margin` of mount below it, and cut the mount to a
        cylinder a little wider than the specimen. Returns (radius, y_bottom) or None."""
        sd = self.sdf.data[0, 0]
        Z, Y, X = sd.shape
        ys = torch.linspace(float(self.bmin[1]), float(self.bmax[1]), Y)
        zs = torch.linspace(float(self.bmin[2]), float(self.bmax[2]), Z)
        xs = torch.linspace(float(self.bmin[0]), float(self.bmax[0]), X)
        R = torch.sqrt(zs[:, None] ** 2 + xs[None, :] ** 2)
        area = (sd < 0).sum((0, 2)).float()
        rows = area.nonzero()
        if len(rows) < 8:
            return None
        top, bot = int(rows.min()), int(rows.max())
        lo = top + (bot - top) // 2
        hi = bot - max(1, (bot - top) // 10)
        if hi <= lo:
            return None
        neck = lo + int(area[lo:hi].argmin())
        above = sd[:, top:neck] < 0
        rmax = float(R[:, None, :].expand_as(sd[:, top:neck])[above].max())
        return rmax * 1.1, float(ys[neck]) + margin

    @torch.no_grad()
    def bake_crop(self, radius, y_bottom):
        """Intersect the solid with a cylinder about the turntable axis and a floor plane."""
        Z, Y, X = self.res
        ys = torch.linspace(float(self.bmin[1]), float(self.bmax[1]), Y)
        zs = torch.linspace(float(self.bmin[2]), float(self.bmax[2]), Z)
        xs = torch.linspace(float(self.bmin[0]), float(self.bmax[0]), X)
        cyl = torch.sqrt(zs[:, None, None] ** 2 + xs[None, None, :] ** 2) - radius
        floor = ys[None, :, None] - y_bottom
        self.sdf.data[0, 0] = torch.maximum(self.sdf.data[0, 0], torch.maximum(cyl, floor))

    @torch.no_grad()
    def remove_floaters(self):
        """Keep only the largest solid piece: other inside regions (specks of fog the optimiser
        used to explain noise on the backdrop) are pushed outside."""
        from scipy.ndimage import label
        inside = (self.sdf.data[0, 0] < 0).numpy()
        lab, n = label(inside)
        if n <= 1:
            return 0
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        drop = torch.from_numpy((lab != sizes.argmax()) & inside)
        v = float(self.voxel().min())
        self.sdf.data[0, 0][drop] = v
        # thin near-surface fog with sdf just above zero still renders as haze: push it out too
        far = torch.from_numpy(~_dilate(lab == sizes.argmax(), 3))
        self.sdf.data[0, 0][far] = self.sdf.data[0, 0][far].clamp(min=3 * v)
        return n - 1

    @torch.no_grad()
    def upsample(self, res):
        Z, Y, X = res
        self.sdf = torch.nn.Parameter(F.interpolate(self.sdf.data, size=(Z, Y, X), mode="trilinear", align_corners=True).contiguous())
        fs = [max(8, round(s / self.feat_div)) for s in (Z, Y, X)]
        self.feat = torch.nn.Parameter(F.interpolate(self.feat.data, size=fs, mode="trilinear", align_corners=True).contiguous())

    def render(self, o, d, n_samples, grad=None, jitter=True, w_thresh=1e-4, s_max=None):
        """Volume-render rays. Returns rgb [B,3], acc [B], depth [B], normal [B,3] (weighted)."""
        B = o.shape[0]
        tn, tf = ray_box(o, d, self.bmin, self.bmax)
        hit = tf > tn
        tf = torch.where(hit, tf, tn + 1e-3)
        u = torch.arange(n_samples, dtype=torch.float32) / n_samples
        if jitter:
            u = u + torch.rand(B, n_samples) / n_samples
        else:
            u = u + 0.5 / n_samples
        t = tn[:, None] + (tf - tn)[:, None] * u                         # [B,S]
        p = o[:, None] + d[:, None] * t[..., None]                       # [B,S,3]
        sdf = self.sample(self.sdf, p.reshape(-1, 3)).view(B, n_samples)
        s = self.log_s.exp()
        if s_max is not None:
            s = s.clamp(max=s_max)
        cdf = torch.sigmoid(s * sdf)
        alpha = ((cdf[:, :-1] - cdf[:, 1:]) / (cdf[:, :-1] + 1e-5)).clamp(0, 1)
        alpha = alpha * hit[:, None]
        T = torch.cumprod(torch.cat([torch.ones(B, 1), 1 - alpha + 1e-7], 1), 1)[:, :-1]
        w = T * alpha                                                    # [B,S-1]
        pm = 0.5 * (p[:, :-1] + p[:, 1:])
        tm = 0.5 * (t[:, :-1] + t[:, 1:])
        sel = (w > w_thresh).detach()
        rgb_s = torch.zeros(B, n_samples - 1, 3)
        nrm_s = torch.zeros(B, n_samples - 1, 3)
        if sel.any():
            ps = pm[sel]
            g = self.grad_at(ps) if grad is None else self.sample(grad, ps)
            n = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
            f = self.sample(self.feat, ps)
            dirs = d[:, None].expand(-1, n_samples - 1, -1)[sel]
            dirs = self.band_dirs(dirs)
            rgb_s = rgb_s.index_put((sel.nonzero(as_tuple=True)), self.color(f, n, dirs))
            nrm_s = nrm_s.index_put((sel.nonzero(as_tuple=True)), n)
        acc = w.sum(1)
        rgb = (w[..., None] * rgb_s).sum(1)
        depth = (w * tm).sum(1) / (acc + 1e-6)
        normal = (w[..., None] * nrm_s).sum(1)
        return rgb, acc, depth, normal


def camera_rays(rig, theta, H, W, ys, xs, elev=None, dist=None, scale=1.0):
    """World-space rays for pixel centres (ys, xs) of the turntable camera at spin angle theta."""
    Wm, t, fx, fy, cx, cy, ctr = rig.view(theta, elev=elev, dist=dist, scale=scale)
    dc = torch.stack([(xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy, torch.ones_like(xs)], -1)
    d = dc @ Wm                       # W^T dc, rows
    d = d / d.norm(dim=-1, keepdim=True)
    return ctr.expand_as(d), d
