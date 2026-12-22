"""Relightable Gaussians: albedo, normals, gloss and leaf translucency instead of baked colour.

In a turntable scan the camera AND the lights stand still while the specimen turns. Seen from
the specimen, the light therefore swings all the way round it, and every surface point is
photographed under many light directions. A plain splat hides that in its view-dependent
colour. Here the light is an environment map fixed to the camera, shared by all splats:

    colour = albedo * (diffuse + translucency * light from behind) + gloss * highlight + residual

Light directions are a fixed set of M points on the sphere. Shadowing is a [splats, M]
visibility table marched through a solid visual hull.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gaussian_splatting"))
from splat_core import C0, C1, C2, Gaussians
import turntable as tt

M_DIRS = 128
VOX, HALF = 128, 1.25            # density volume: VOX^3 cells over [-HALF, HALF]^3


def sphere_dirs(m=M_DIRS):
    i = torch.arange(m).float() + 0.5
    z = 1 - 2 * i / m
    phi = math.pi * (1 + 5 ** 0.5) * i
    r = torch.sqrt(1 - z * z)
    return torch.stack([r * torch.cos(phi), z, r * torch.sin(phi)], 1)


def to_srgb(x):
    x = x.clamp(min=1e-5)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0) + 0.055) / 1.055) ** 2.4)


def sh_residual(coef, d):
    """View-dependent leftovers, SH bands 1-2 only: no constant term, so it cannot hold albedo."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    b = torch.stack([-C1 * y, C1 * z, -C1 * x, C2[0] * x * y, C2[1] * y * z,
                     C2[2] * (2 * z * z - x * x - y * y), C2[3] * x * z, C2[4] * (x * x - y * y)], 1)
    return (b.unsqueeze(-1) * coef).sum(1)


class RelightGaussians(Gaussians):
    NAMES = ["means", "log_scales", "quats", "opacity_logit", "albedo_logit", "spec_logit",
             "trans_logit", "normal", "resid"]

    def __init__(self, means, colors):
        super().__init__(means, colors, sh_degree=0)
        n = means.shape[0]
        alb = to_linear(colors).clamp(0.02, 0.9)
        self.albedo_logit = torch.nn.Parameter(torch.log(alb / (1 - alb)))
        self.spec_logit = torch.nn.Parameter(torch.full((n, 1), -3.0))
        self.trans_logit = torch.nn.Parameter(torch.full((n, 1), -1.5))
        self.normal = torch.nn.Parameter(torch.tensor([[0.0, -1.0, 0.0]]).repeat(n, 1))
        self.resid = torch.nn.Parameter(torch.zeros(n, 8, 3))
        self.register_buffer("vis", torch.ones(n, M_DIRS))
        self.register_buffer("prior_n", self.normal.data.clone())

    def albedo(self):
        return torch.sigmoid(self.albedo_logit)


class CameraLight(torch.nn.Module):
    """Environment light fixed to the camera: M directions x RGB, mean brightness 1."""

    def __init__(self):
        super().__init__()
        self.register_buffer("dirs", sphere_dirs())
        self.log_l = torch.nn.Parameter(torch.zeros(M_DIRS, 3))
        self.log_gloss = torch.nn.Parameter(torch.tensor(math.log(20.0)))

    def radiance(self):
        l = torch.exp(self.log_l)
        return l / l.mean(0, keepdim=True)          # white on average: fixes scale and tint

    def in_object_frame(self, W, kappa=40.0):
        """Light arriving from each object-frame direction when the specimen is turned by W."""
        k = torch.exp(kappa * ((self.dirs @ W.T) @ self.dirs.T - 1))
        return (k / k.sum(1, keepdim=True)) @ self.radiance()

    def regularizer(self):
        lum = self.log_l
        k = torch.exp(25 * (self.dirs @ self.dirs.T - 1))
        smooth = ((lum - (k / k.sum(1, keepdim=True)) @ lum) ** 2).mean()
        white = ((lum - lum.mean(1, keepdim=True)) ** 2).mean()
        return smooth, white


def shade(g, light_obj, dirs, cam_center, gloss, use_spec=True, use_resid=False, albedo=None):
    """Linear RGB per splat for light_obj [M,3] arriving along dirs [M,3] (object frame)."""
    n = F.normalize(g.normal, dim=-1)
    v = F.normalize(cam_center - g.means.detach(), dim=-1)
    # a leaf is only a few splats thick, so some splats near its middle carry the normal of the
    # far face: when one is seen clearly from behind, shade it as the face that is being seen
    n = torch.where(((n * v).sum(-1, keepdim=True) < -0.25), -n, n)
    ndl = n @ dirs.T
    m4 = 4.0 / dirs.shape[0]
    front = g.vis * ndl.clamp(min=0)
    diff = front @ light_obj
    back = (g.vis * (-ndl).clamp(min=0)) @ light_obj
    alb = g.albedo() if albedo is None else albedo
    out = alb * (diff + torch.sigmoid(g.trans_logit) * back) * m4
    if use_spec:
        vd = v @ dirs.T
        nh = (ndl + (n * v).sum(-1, keepdim=True)) / torch.sqrt((2 + 2 * vd).clamp(min=1e-3))
        lobe = torch.exp(gloss * (nh.clamp(max=1) - 1)) * front
        out = out + torch.sigmoid(g.spec_logit) * (gloss + 8) / 8 * m4 * (lobe @ light_obj)
    if use_resid:
        out = out + sh_residual(g.resid, -v)
    return out


# ---------------------------------------------------------------- geometry from the splats
def _blur3(vol, sigma):
    r = max(1, int(3 * sigma + 0.5))
    k = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    v = vol[None, None]
    v = F.conv3d(v, k.view(1, 1, -1, 1, 1), padding=(r, 0, 0))
    v = F.conv3d(v, k.view(1, 1, 1, -1, 1), padding=(0, r, 0))
    return F.conv3d(v, k.view(1, 1, 1, 1, -1), padding=(0, 0, r))[0, 0]


def _sample(vol, p, mode="bilinear"):
    """vol [Z,Y,X] at points p [...,3] (xyz)."""
    q = (p / HALF).reshape(1, 1, 1, -1, 3)
    return F.grid_sample(vol[None, None], q, mode=mode, align_corners=False).reshape(p.shape[:-1])


def voxel_centres():
    c = (torch.arange(VOX) + 0.5) / VOX * 2 * HALF - HALF
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    return torch.stack([x, y, z], -1).view(-1, 3)


@torch.no_grad()
def solid_hull(frames, rig, sil, aperture, rounds=3, thresh=20, max_radius=0.8):
    """Clean silhouettes and a solid visual hull, alternating between the two.

    The first silhouettes are compared with a backdrop that is guessed behind the specimen, which
    leaves blobs. With a hull, each backdrop pixel can instead be averaged over the frames in
    which the specimen is not in front of it, which gives a clean plate and clean silhouettes.
    Returns (solid [Z,Y,X] float, silhouettes, plate [H,W,3] 0..1, pixels the plate really saw)."""
    import cv2
    from scipy import ndimage
    N, H, W, _ = frames.shape
    P = voxel_centres()
    P = P[(P[:, [0, 2]].norm(dim=1) < max_radius) & (P[:, 1].abs() < 1.1)]
    ap = aperture.astype(np.uint8)
    for r in range(rounds):
        keep = tt.carve(P, rig, sil, aperture, views=range(0, N, 3), min_frac=0.97, min_judged=0.6)
        Q = P[keep]
        num, den = np.zeros((H, W, 3)), np.zeros((H, W))
        for k in range(N):
            Wm, t, fx, fy, cx, cy, _ = rig.view(rig.theta(torch.tensor(float(k))))
            p = Q @ Wm.T + t
            u = (fx * p[:, 0] / p[:, 2] + cx).long().numpy()
            v = (fy * p[:, 1] / p[:, 2] + cy).long().numpy()
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            m = np.zeros((H, W), np.uint8)
            m[v[ok], u[ok]] = 1
            free = cv2.dilate(m, np.ones((15, 15), np.uint8)) == 0
            num[free] += frames[k][free]
            den += free
        seen = (den > 8) & (ap > 0)
        plate = num / np.maximum(den, 1)[..., None]
        w = seen.astype(np.float32)
        s = 0.1 * H
        fill = cv2.GaussianBlur(plate.astype(np.float32) * w[..., None], (0, 0), s) / np.maximum(
            cv2.GaussianBlur(w, (0, 0), s), 1e-5)[..., None]
        near = cv2.GaussianBlur(plate.astype(np.float32) * w[..., None], (0, 0), 1.5) / np.maximum(
            cv2.GaussianBlur(w, (0, 0), 1.5), 1e-5)[..., None]
        soft = np.clip(cv2.GaussianBlur(cv2.erode(w, np.ones((7, 7))), (0, 0), 3) * 1.2, 0, 1)[..., None]
        soft = np.where(seen[..., None], soft, 0)
        plate = soft * near + (1 - soft) * fill
        # pixels the specimen covers in every frame (undo the 7 px margin): the middle of the mount
        always = cv2.erode(((den <= 8) & (ap > 0)).astype(np.uint8) | (1 - ap), np.ones((15, 15), np.uint8)) & ap
        new = []
        for k in range(N):
            d = np.abs(cv2.GaussianBlur(frames[k].astype(np.float32), (0, 0), 1) - plate).max(2)
            # where the plate is only a guess, ask for a clearer difference in colour
            m = ((d > np.where(seen, thresh, 1.4 * thresh)) & (ap > 0)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) | always
            new.append(ndimage.binary_fill_holes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))))
        sil = np.stack(new)
    keep = tt.carve(P, rig, sil, aperture, views=range(0, N, 2), min_frac=0.97, min_judged=0.6)
    Q = P[keep]
    cell = 2 * HALF / VOX
    i = ((Q + HALF) / cell).long()
    solid = np.zeros((VOX,) * 3, bool)
    solid[i[:, 2], i[:, 1], i[:, 0]] = True
    solid = ndimage.binary_opening(solid, iterations=1)
    lab, n = ndimage.label(solid)
    if n > 1:
        solid = lab == 1 + int(np.argmax(ndimage.sum(solid, lab, range(1, n + 1))))
    return torch.from_numpy(ndimage.binary_fill_holes(solid).astype(np.float32)), sil, np.clip(plate / 255, 0, 1), seen


@torch.no_grad()
def hull_normals(solid_blur, p, fallback):
    e = 1.5 * 2 * HALF / VOX
    grad = torch.stack([_sample(solid_blur, p + e * ax) - _sample(solid_blur, p - e * ax) for ax in torch.eye(3)], 1)
    good = grad.norm(dim=1) > 1e-3
    return torch.where(good[:, None], -F.normalize(grad, dim=1), F.normalize(fallback, dim=1))


@torch.no_grad()
def visibility(solid, solid_blur, p, n, dirs, skip_back=0.22, step=0.05, reach=1.2):
    """[points, dirs] fraction of light that reaches each point. Rays in front of the surface start
    just above it; rays from behind start past the leaf (skip_back), so a thin leaf lets light
    through and the thick putty does not."""
    cell = 2 * HALF / VOX
    start = p + n * 1.5 * cell
    for _ in range(8):                                  # lift points buried in the hull to its surface
        inside = _sample(solid, start, "nearest") > 0.5
        start = torch.where(inside[:, None], start + n * cell, start)
    vis = torch.zeros(p.shape[0], dirs.shape[0])
    ndl = n @ dirs.T
    ts = torch.arange(step, reach, step)
    for j in range(dirs.shape[0]):
        o = torch.where(ndl[:, j:j + 1] > 0, start, p + skip_back * dirs[j])
        q = o[:, None, :] + ts[None, :, None] * dirs[j]
        vis[:, j] = torch.exp(-_sample(solid_blur, q, "nearest").sum(1) * step * 25)
    return vis


def load_ply(path):
    """Read a 3DGS .ply back into a dict of tensors."""
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            ln = f.readline().decode().strip()
            if ln.startswith("element vertex"):
                n = int(ln.split()[-1])
            elif ln.startswith("property"):
                names.append(ln.split()[-1])
            elif ln == "end_header":
                break
        a = np.frombuffer(f.read(4 * n * len(names)), np.float32).reshape(n, len(names))
    col = {k: torch.from_numpy(a[:, i].copy()) for i, k in enumerate(names)}
    st = lambda ks: torch.stack([col[k] for k in ks], 1)
    rest = [k for k in names if k.startswith("f_rest_")]
    sh_rest = st(rest).view(n, 3, -1).transpose(1, 2) if rest else torch.zeros(n, 0, 3)
    return dict(sh_rest=sh_rest, means=st("xyz"), log_scales=st([f"scale_{i}" for i in range(3)]),
                quats=st([f"rot_{i}" for i in range(4)]), opacity_logit=col["opacity"][:, None],
                rgb=st([f"f_dc_{i}" for i in range(3)]) * C0 + 0.5)


@torch.no_grad()
def hull_masks(solid, rig, n_frames, px):
    """Projection of the solid hull into every frame, dilated by px pixels."""
    import cv2
    P = voxel_centres()[solid.view(-1) > 0.5]
    out = np.zeros((n_frames, rig.H, rig.W), bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    for i in range(n_frames):
        Wm, t, fx, fy, cx, cy, _ = rig.view(rig.theta(torch.tensor(float(i))))
        p = P @ Wm.T + t
        u = (fx * p[:, 0] / p[:, 2] + cx).long().numpy()
        v = (fy * p[:, 1] / p[:, 2] + cy).long().numpy()
        ok = (u >= 0) & (u < rig.W) & (v >= 0) & (v < rig.H)
        m = np.zeros((rig.H, rig.W), np.uint8)
        m[v[ok], u[ok]] = 1
        out[i] = cv2.dilate(m, k) > 0
    return out


# ---------------------------------------------------------------- using a trained model
def load_model(run):
    """Returns (splats, light, rig, checkpoint) of a train_relight.py run."""
    ck = torch.load(os.path.join(run, "model.pt"), map_location="cpu", weights_only=False)
    p = ck["gaussians"]
    g = RelightGaussians(p["means"], torch.full_like(p["means"], 0.5))
    for n, v in p.items():
        setattr(g, n, torch.nn.Parameter(v))
    g.vis, g.prior_n = ck["vis"], ck["prior_n"]
    light = CameraLight()
    light.load_state_dict(ck["light"])
    rig = tt.TurntableRig(**ck["rig_args"])
    rig.load_state_dict(ck["rig"])
    return g, light, rig, ck


@torch.no_grad()
def trim_rim(g, solid):
    """Drop splats at the outline that hold backdrop colour. The outline is out of focus in the
    photos, so its splats learn a mix of leaf and pale backdrop, which glows on a dark page.
    Removes greyish splats near the hull's surface and any splat clearly outside it."""
    a = g.albedo()
    sat = (a.max(1).values - a.min(1).values) / a.max(1).values
    depth = _sample(_blur3(solid, 2.5), g.means)               # 0 outside, 0.5 surface, 1 inside
    keep = ~(((sat < 0.6) & (depth < 0.5)) | (depth < 0.12))
    for n in g.NAMES + ["sh_dc", "sh_rest"]:
        setattr(g, n, torch.nn.Parameter(getattr(g, n).data[keep]))
    g.vis, g.prior_n = g.vis[keep], g.prior_n[keep]
    return int((~keep).sum())


def lamp(dirs, azimuth, elevation, power=2.5, colour=(1, 1, 1), sharp=30.0, ambient=0.0):
    """A soft lamp as seen by the camera at spin 0: azimuth 0 = from the camera, +90 = from the
    right, 180 = behind the specimen; elevation 90 = from above. Returns light [M,3]."""
    az, el = math.radians(azimuth), math.radians(elevation)
    d = torch.tensor([math.sin(az) * math.cos(el), -math.sin(el), -math.cos(az) * math.cos(el)])
    w = torch.exp(sharp * (dirs @ d - 1))
    w = w / w.sum() * dirs.shape[0] / 4 * power
    return w[:, None] * torch.tensor(colour, dtype=torch.float32) + ambient
