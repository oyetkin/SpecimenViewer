"""Minimal 3D Gaussian splatting in pure PyTorch (CPU or GPU, no CUDA extension needed).

The rasterizer follows Kerbl et al. 2023 (3D Gaussian Splatting for Real-Time Radiance
Field Rendering): project each Gaussian to a 2D ellipse with the EWA Jacobian, bin it into
16x16 pixel tiles, sort by depth and alpha-composite front to back. Instead of a CUDA
kernel, every (tile, Gaussian) pair is evaluated on all 256 pixels of its tile at once and
the per-tile transmittance is a segmented cumulative sum of log(1 - alpha), so autograd
gives the backward pass for free. It is slow compared to gsplat, but it runs anywhere.
"""
import math

import torch
import torch.nn.functional as F

TILE = 16

# real spherical harmonics constants (same as the reference implementation)
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
      -1.0925484305920792, 0.5462742152960396)
C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def eval_sh(deg, sh, dirs):
    """sh: [N, (deg+1)^2, 3], dirs: [N, 3] unit vectors. Returns [N, 3]."""
    res = C0 * sh[:, 0]
    if deg < 1:
        return res
    x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
    res = res - C1 * y * sh[:, 1] + C1 * z * sh[:, 2] - C1 * x * sh[:, 3]
    if deg < 2:
        return res
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    res = (res + C2[0] * xy * sh[:, 4] + C2[1] * yz * sh[:, 5]
           + C2[2] * (2 * zz - xx - yy) * sh[:, 6] + C2[3] * xz * sh[:, 7]
           + C2[4] * (xx - yy) * sh[:, 8])
    if deg < 3:
        return res
    res = (res + C3[0] * y * (3 * xx - yy) * sh[:, 9] + C3[1] * xy * z * sh[:, 10]
           + C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
           + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
           + C3[4] * x * (4 * zz - xx - yy) * sh[:, 13]
           + C3[5] * z * (xx - yy) * sh[:, 14] + C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return res


def quat_to_rot(q):
    q = F.normalize(q, dim=-1)
    r, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
        2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
        2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def rot_x(a):
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([o, z, z, z, c, -s, z, s, c]).view(3, 3)


def rot_y(a):
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c]).view(3, 3)


def rot_z(a):
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o]).view(3, 3)


class Gaussians(torch.nn.Module):
    def __init__(self, means, colors, sh_degree=3, init_scale=0.02, init_opacity=0.1):
        super().__init__()
        n = means.shape[0]
        self.sh_degree = sh_degree
        self.active_sh = 0
        k = (sh_degree + 1) ** 2
        self.means = torch.nn.Parameter(means.clone())
        self.log_scales = torch.nn.Parameter(torch.full((n, 3), math.log(init_scale)))
        q = torch.zeros(n, 4)
        q[:, 0] = 1
        self.quats = torch.nn.Parameter(q)
        self.opacity_logit = torch.nn.Parameter(torch.full((n, 1), math.log(init_opacity / (1 - init_opacity))))
        self.sh_dc = torch.nn.Parameter(((colors - 0.5) / C0).unsqueeze(1))
        self.sh_rest = torch.nn.Parameter(torch.zeros(n, k - 1, 3))

    @property
    def n(self):
        return self.means.shape[0]

    def covariances(self):
        R = quat_to_rot(self.quats)
        S = torch.exp(self.log_scales)
        M = R * S.unsqueeze(1)
        return M @ M.transpose(1, 2)


def project(g, W, t, fx, fy, cx, cy, cam_center, near=0.2):
    """Project Gaussians with world->camera rotation W [3,3] and translation t [3]."""
    p = g.means @ W.T + t
    z = p[:, 2]
    valid = z > near
    zc = z.clamp(min=near)
    u = fx * p[:, 0] / zc + cx
    v = fy * p[:, 1] / zc + cy
    cov = W @ g.covariances() @ W.T
    J = torch.zeros(g.n, 2, 3, dtype=p.dtype)
    J[:, 0, 0] = fx / zc
    J[:, 0, 2] = -fx * p[:, 0] / zc ** 2
    J[:, 1, 1] = fy / zc
    J[:, 1, 2] = -fy * p[:, 1] / zc ** 2
    cov2 = J @ cov @ J.transpose(1, 2)
    cov2 = cov2 + 0.3 * torch.eye(2)          # low-pass dilation, as in the reference
    a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]
    det = (a * c - b * b).clamp(min=1e-12)
    conic = torch.stack([c / det, -b / det, a / det], -1)
    mid = 0.5 * (a + c)
    lam = mid + torch.sqrt((mid * mid - det).clamp(min=0.1))
    radius = torch.ceil(3 * torch.sqrt(lam))
    dirs = F.normalize(g.means - cam_center, dim=-1)
    sh = torch.cat([g.sh_dc, g.sh_rest], 1)[:, :(g.active_sh + 1) ** 2]
    rgb = (eval_sh(g.active_sh, sh, dirs) + 0.5).clamp(min=0)
    opac = torch.sigmoid(g.opacity_logit).squeeze(1)
    means2d = torch.stack([u, v], -1)
    return means2d, conic, radius.detach(), z, rgb, opac, valid


def rasterize(means2d, conic, radius, depth, rgb, opac, valid, H, W, bg, max_radius=None):
    """Alpha-composite projected Gaussians. bg: [3, H, W] or [3]. Returns image [3,H,W],
    alpha [H,W] and depth [H,W]."""
    dev = means2d.device
    tw, th = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    with torch.no_grad():
        r = radius if max_radius is None else radius.clamp(max=max_radius)
        u, v = means2d[:, 0], means2d[:, 1]
        x0 = ((u - r) / TILE).floor().clamp(0, tw - 1).long()
        x1 = ((u + r) / TILE).floor().clamp(0, tw - 1).long()
        y0 = ((v - r) / TILE).floor().clamp(0, th - 1).long()
        y1 = ((v + r) / TILE).floor().clamp(0, th - 1).long()
        on = valid & (u + r >= 0) & (u - r < W) & (v + r >= 0) & (v - r < H) & (radius > 0)
        idx = torch.nonzero(on).squeeze(1)
        nx, ny = (x1 - x0 + 1)[idx], (y1 - y0 + 1)[idx]
        cnt = nx * ny
        P = int(cnt.sum())
        gid = torch.repeat_interleave(idx, cnt)
        start = torch.cumsum(cnt, 0) - cnt
        local = torch.arange(P, device=dev) - torch.repeat_interleave(start, cnt)
        nxr = torch.repeat_interleave(nx, cnt)
        tx = x0[gid] + local % nxr
        ty = y0[gid] + local // nxr
        tid = ty * tw + tx
        # sort by tile, then by depth (stable two-pass sort)
        o1 = torch.argsort(depth.detach()[gid], stable=True)
        gid, tid = gid[o1], tid[o1]
        o2 = torch.argsort(tid, stable=True)
        gid, tid = gid[o2], tid[o2]
        tx, ty = tid % tw, tid // tw
        ly, lx = torch.meshgrid(torch.arange(TILE, device=dev), torch.arange(TILE, device=dev), indexing="ij")
        px = (tx[:, None] * TILE + lx.reshape(1, -1)).float() + 0.5
        py = (ty[:, None] * TILE + ly.reshape(1, -1)).float() + 0.5
        first = torch.zeros(P, dtype=torch.bool, device=dev)
        if P:
            first[0] = True
            first[1:] = tid[1:] != tid[:-1]
        seg_start = torch.cummax(torch.where(first, torch.arange(P, device=dev), torch.zeros_like(tid)), 0).values

    dx = px - means2d[gid, 0:1]
    dy = py - means2d[gid, 1:2]
    cg = conic[gid]
    power = -0.5 * (cg[:, 0:1] * dx * dx + cg[:, 2:3] * dy * dy) - cg[:, 1:2] * dx * dy
    alpha = (opac[gid, None] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
    alpha = torch.where(alpha < 1.0 / 255.0, torch.zeros_like(alpha), alpha)
    log1m = torch.log1p(-alpha).double()
    cs = torch.cumsum(log1m, 0)
    excl = cs - log1m
    logT = (excl - excl[seg_start]).float()
    w = alpha * torch.exp(logT)                                        # [P, 256]
    ntile = tw * th
    col = torch.zeros(ntile, TILE * TILE, 3, device=dev).index_add(0, tid, w.unsqueeze(-1) * rgb[gid, None, :])
    acc = torch.zeros(ntile, TILE * TILE, device=dev).index_add(0, tid, w)
    dep = torch.zeros(ntile, TILE * TILE, device=dev).index_add(0, tid, w * depth[gid, None])

    def untile(x):
        x = x.view(th, tw, TILE, TILE, -1).permute(4, 0, 2, 1, 3).reshape(-1, th * TILE, tw * TILE)
        return x[:, :H, :W]

    col, acc, dep = untile(col), untile(acc)[0], untile(dep)[0]
    if bg.dim() == 1:
        bg = bg.view(3, 1, 1)
    img = col + (1 - acc).unsqueeze(0) * bg
    return img, acc, dep


_EXT = None


def _ext():
    """Compile (once, cached by torch) the OpenMP CPU rasterizer in cpu_raster.cpp."""
    global _EXT
    if _EXT is None:
        import os
        from torch.utils.cpp_extension import load
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_raster.cpp")
        _EXT = load("splat_cpu_raster", [src], extra_cflags=["-O3", "-fopenmp", "-march=native"],
                    extra_ldflags=["-fopenmp"], verbose=False)
    return _EXT


def bin_tiles(means2d, radius, depth, valid, H, W):
    """Ids of Gaussians sorted by (tile, depth) and each tile's [start, end) range."""
    with torch.no_grad():
        tw, th = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
        u, v, r = means2d[:, 0], means2d[:, 1], radius
        on = valid & (u + r >= 0) & (u - r < W) & (v + r >= 0) & (v - r < H) & (r > 0)
        x0 = ((u - r) / TILE).floor().clamp(0, tw - 1).long()
        x1 = ((u + r) / TILE).floor().clamp(0, tw - 1).long()
        y0 = ((v - r) / TILE).floor().clamp(0, th - 1).long()
        y1 = ((v + r) / TILE).floor().clamp(0, th - 1).long()
        idx = torch.nonzero(on).squeeze(1)
        nx, ny = (x1 - x0 + 1)[idx], (y1 - y0 + 1)[idx]
        cnt = nx * ny
        P = int(cnt.sum())
        gid = torch.repeat_interleave(idx, cnt)
        start = torch.cumsum(cnt, 0) - cnt
        local = torch.arange(P) - torch.repeat_interleave(start, cnt)
        nxr = torch.repeat_interleave(nx, cnt)
        tid = (y0[gid] + local // nxr) * tw + x0[gid] + local % nxr
        key = tid.double() * 1e6 + torch.argsort(torch.argsort(depth[gid])).double() * (1e6 / max(P, 1))
        order = torch.argsort(key)
        gid, tid = gid[order], tid[order]
        counts = torch.bincount(tid, minlength=tw * th)
        end = torch.cumsum(counts, 0)
        ranges = torch.stack([end - counts, end], 1).contiguous()
        return gid.contiguous(), ranges


class _Composite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means2d, conic, rgb, opac, bg, gids, ranges, H, W):
        args = [t.contiguous().float() for t in (means2d, conic, rgb, opac)]
        bg = bg.contiguous().float()
        img, Tf, nc = _ext().forward(*args, gids, ranges, bg, H, W)
        ctx.save_for_backward(*args, bg, gids, ranges, Tf, nc)
        ctx.HW = (H, W)
        return img, Tf

    @staticmethod
    def backward(ctx, gimg, gTf):
        m, co, c, o, bg, gids, ranges, Tf, nc = ctx.saved_tensors
        H, W = ctx.HW
        gTf = torch.zeros_like(Tf) if gTf is None else gTf.contiguous()
        gm, gco, gc, go, gbg = _ext().backward(m, co, c, o, gids, ranges, bg, Tf, nc, gimg.contiguous(), gTf, H, W)
        return gm, gco, gc, go, gbg, None, None, None, None


def rasterize_cpu(means2d, conic, radius, depth, rgb, opac, valid, H, W, bg):
    """Fast path: same output as rasterize() (no depth map), using the compiled kernel."""
    if bg.dim() == 1:
        bg = bg.view(3, 1, 1).expand(3, H, W)
    gids, ranges = bin_tiles(means2d.detach(), radius, depth.detach(), valid, H, W)
    img, Tf = _Composite.apply(means2d, conic, rgb, opac, bg, gids, ranges, H, W)
    return img, 1 - Tf, None


def ssim(x, y, win=11):
    """x, y: [B,3,H,W] in [0,1]. Mean SSIM map (Gaussian window)."""
    g = torch.exp(-((torch.arange(win) - win // 2) ** 2).float() / (2 * 1.5 ** 2))
    g = (g / g.sum())
    k = (g[:, None] * g[None, :]).expand(3, 1, win, win).contiguous()
    pad = win // 2
    mu_x = F.conv2d(x, k, padding=pad, groups=3)
    mu_y = F.conv2d(y, k, padding=pad, groups=3)
    sxx = F.conv2d(x * x, k, padding=pad, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, k, padding=pad, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, k, padding=pad, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))


def save_ply(g, path):
    """Write the standard 3DGS .ply (loads in SuperSplat, antimatter15/splat, etc.)."""
    import numpy as np
    with torch.no_grad():
        n = g.n
        k = (g.sh_degree + 1) ** 2 - 1
        rest = g.sh_rest.transpose(1, 2).reshape(n, -1)               # channel-major, like the reference
        cols = [g.means, torch.zeros(n, 3), g.sh_dc.squeeze(1), rest, g.opacity_logit,
                g.log_scales, F.normalize(g.quats, dim=-1)]
        data = torch.cat(cols, 1).cpu().numpy().astype(np.float32)
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
             + [f"f_rest_{i}" for i in range(3 * k)] + ["opacity", "scale_0", "scale_1", "scale_2",
                                                      "rot_0", "rot_1", "rot_2", "rot_3"])
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {nm}\n" for nm in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())
