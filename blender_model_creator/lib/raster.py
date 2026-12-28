"""Gaussian splat rasterizer for the CPU: forward and backward pass, compiled by Numba, so no C++
compiler is needed. Same math as the reference rasterizer of Kerbl et al. 2023: project each Gaussian
to an ellipse, bin into 16x16 tiles, sort by depth, composite front to back."""
import math

import numba as nb
import numpy as np
import torch
import torch.nn.functional as F

TILE, A_MIN, A_MAX, T_MIN = 16, 1 / 255, 0.99, 1e-4
FM = {"contract", "reassoc", "nsz", "arcp"}


@nb.njit(parallel=True, cache=True, fastmath=FM)
def _forward(m, co, c, o, gids, rg, bg, H, W):
    img = np.empty((3, H, W), np.float32)
    Tf = np.empty((H, W), np.float32)
    nc = np.empty((H, W), np.int32)
    tw, th = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    for t in nb.prange(tw * th):
        tx, ty = t % tw, t // tw
        s, e = rg[t, 0], rg[t, 1]
        for y in range(ty * TILE, min(H, (ty + 1) * TILE)):
            for x in range(tx * TILE, min(W, (tx + 1) * TILE)):
                T = np.float32(1)
                c0 = c1 = c2 = np.float32(0)
                last = 0
                for j in range(s, e):
                    g = gids[j]
                    dx, dy = np.float32(x + 0.5) - m[g, 0], np.float32(y + 0.5) - m[g, 1]
                    p = np.float32(-0.5) * (co[g, 0] * dx * dx + co[g, 2] * dy * dy) - co[g, 1] * dx * dy
                    if p > 0 or p < -6:                         # beyond that alpha is under 1/255
                        continue
                    a = min(np.float32(A_MAX), o[g] * math.exp(p))
                    if a < A_MIN:
                        continue
                    nt = T * (1 - a)
                    if nt < T_MIN:
                        break
                    w = a * T
                    c0 += w * c[g, 0]
                    c1 += w * c[g, 1]
                    c2 += w * c[g, 2]
                    T = np.float32(nt)
                    last = j - s + 1
                img[0, y, x], img[1, y, x], img[2, y, x] = c0 + T * bg[0, y, x], c1 + T * bg[1, y, x], c2 + T * bg[2, y, x]
                Tf[y, x] = T
                nc[y, x] = last
    return img, Tf, nc


@nb.njit(parallel=True, cache=True, fastmath=FM)
def _backward(m, co, c, o, gids, rg, bg, Tf, nc, gI, gT, H, W, threads):
    N = m.shape[0]
    B = np.zeros((threads, N, 9), np.float32)
    gb = np.empty((3, H, W), np.float32)
    tw, th = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    for t in nb.prange(tw * th):
        G = B[nb.get_thread_id()]
        tx, ty = t % tw, t // tw
        s = rg[t, 0]
        for y in range(ty * TILE, min(H, (ty + 1) * TILE)):
            for x in range(tx * TILE, min(W, (tx + 1) * TILE)):
                Tl = Tf[y, x]
                d0, d1, d2 = gI[0, y, x], gI[1, y, x], gI[2, y, x]
                gb[0, y, x], gb[1, y, x], gb[2, y, x] = Tl * d0, Tl * d1, Tl * d2
                bgdot = bg[0, y, x] * d0 + bg[1, y, x] * d1 + bg[2, y, x] * d2 + gT[y, x]
                T = Tl
                a0 = a1 = a2 = l0 = l1 = l2 = la = np.float32(0)
                for j in range(s + nc[y, x] - 1, s - 1, -1):
                    g = gids[j]
                    dx, dy = np.float32(x + 0.5) - m[g, 0], np.float32(y + 0.5) - m[g, 1]
                    A, Bc, C = co[g, 0], co[g, 1], co[g, 2]
                    p = np.float32(-0.5) * (A * dx * dx + C * dy * dy) - Bc * dx * dy
                    if p > 0 or p < -6:
                        continue
                    gv = np.float32(math.exp(p))
                    raw = o[g] * gv
                    a = min(np.float32(A_MAX), raw)
                    if a < A_MIN:
                        continue
                    T = T / (1 - a)
                    w = a * T
                    G[g, 5] += w * d0
                    G[g, 6] += w * d1
                    G[g, 7] += w * d2
                    a0, a1, a2 = la * l0 + (1 - la) * a0, la * l1 + (1 - la) * a1, la * l2 + (1 - la) * a2
                    l0, l1, l2 = c[g, 0], c[g, 1], c[g, 2]
                    dA = ((l0 - a0) * d0 + (l1 - a1) * d1 + (l2 - a2) * d2) * T - Tl / (1 - a) * bgdot
                    la = a
                    if raw > A_MAX:
                        continue
                    G[g, 8] += gv * dA
                    dp = dA * raw
                    G[g, 0] += dp * (A * dx + Bc * dy)
                    G[g, 1] += dp * (C * dy + Bc * dx)
                    G[g, 2] -= dp * np.float32(0.5) * dx * dx
                    G[g, 3] -= dp * dx * dy
                    G[g, 4] -= dp * np.float32(0.5) * dy * dy
    out = np.zeros((N, 9), np.float32)
    for i in nb.prange(N):
        for t in range(threads):
            for q in range(9):
                out[i, q] += B[t, i, q]
    return out, gb


@nb.njit(cache=True)
def _bin(u, v, r, order, ok, H, W):
    """Gaussian ids per tile, near to far, and each tile's [start, end)."""
    tw, th = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    count = np.zeros(tw * th + 1, np.int64)
    box = np.zeros((len(u), 4), np.int32)
    for g in range(len(u)):
        if not ok[g] or u[g] + r[g] < 0 or u[g] - r[g] >= W or v[g] + r[g] < 0 or v[g] - r[g] >= H:
            box[g, 1] = -1
            continue
        x0, x1 = max(0, int((u[g] - r[g]) // TILE)), min(tw - 1, int((u[g] + r[g]) // TILE))
        y0, y1 = max(0, int((v[g] - r[g]) // TILE)), min(th - 1, int((v[g] + r[g]) // TILE))
        box[g] = np.array([x0, x1, y0, y1], np.int32)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                count[y * tw + x + 1] += 1
    start = np.cumsum(count)
    fill = start.copy()
    gids = np.empty(start[-1], np.int64)
    for g in order:
        if box[g, 1] < 0:
            continue
        for y in range(box[g, 2], box[g, 3] + 1):
            for x in range(box[g, 0], box[g, 1] + 1):
                t = y * tw + x
                gids[fill[t]] = g
                fill[t] += 1
    rg = np.empty((tw * th, 2), np.int64)
    rg[:, 0], rg[:, 1] = start[:-1], start[1:]
    return gids, rg


class _Composite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, co, c, o, bg, gids, rg, H, W):
        a = [t.detach().contiguous().numpy() for t in (m, co, c, o)]
        b = bg.detach().contiguous().numpy()
        img, Tf, nc = _forward(*a, gids, rg, b, H, W)
        ctx.args = (a, gids, rg, b, Tf, nc, H, W)
        return torch.from_numpy(img), torch.from_numpy(Tf)

    @staticmethod
    def backward(ctx, gI, gT):
        a, gids, rg, b, Tf, nc, H, W = ctx.args
        gT = torch.zeros(H, W) if gT is None else gT
        g, gb = _backward(*a, gids, rg, b, Tf, nc, gI.contiguous().numpy(), gT.contiguous().numpy(), H, W, nb.get_num_threads())
        g = torch.from_numpy(g)
        return g[:, 0:2], g[:, 2:5], g[:, 5:8], g[:, 8], torch.from_numpy(gb), None, None, None, None


def rasterize(uv, conic, radius, depth, rgb, opacity, H, W, bg):
    """uv [N,2], conic [N,3], rgb [N,3], opacity [N], bg [3,H,W] -> picture [3,H,W], cover [H,W]."""
    z = depth.detach().numpy()
    gids, rg = _bin(*(t.detach().contiguous().numpy() for t in (uv[:, 0], uv[:, 1], radius)), np.argsort(z), z > 0.2, H, W)
    img, T = _Composite.apply(uv, conic, rgb, opacity, bg, gids, rg, H, W)
    return img, 1 - T


def ssim(x, y, win=11):
    g = torch.exp(-((torch.arange(win) - win // 2) ** 2).float() / 4.5)
    g = g / g.sum()
    p = win // 2

    def blur(t):
        return F.conv2d(F.conv2d(t, g.view(1, 1, 1, -1).expand(3, 1, 1, win), padding=(0, p), groups=3),
                        g.view(1, 1, -1, 1).expand(3, 1, win, 1), padding=(p, 0), groups=3)
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    return ((2 * mx * my + 1e-4) * (2 * sxy + 9e-4)) / ((mx**2 + my**2 + 1e-4) * (sxx + syy + 9e-4))
