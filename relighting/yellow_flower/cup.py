"""Cup of bracts and stem, grown unevenly, after the photographs in ../../yellow_flower/reference/ (never seen by the scan).

    from cup import grow, height, soup  # sun.py shows it: python sun.py --cup

What makes the real ones look alive, and is copied here: no two bracts are equally wide or long; tips bend outwards by different
amounts, some twist, all end in a dry dark point; paler tips of a second row show between them; the cup is a little lopsided and
sits askew on its stem; ribs run unevenly and fade; the skin is waxy, bumpy and blotched, not one green.
"""
import os

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates

from petal_textures import WORK, B

BRACTS = 14


def noise(p, cell, seed):
    """Smooth random field in space, about -1 to 1, with bumps of about `cell` mm."""
    q = np.random.default_rng(seed).normal(size=(24, 24, 24))
    return map_coordinates(q, np.moveaxis(np.asarray(p) / cell, -1, 0), order=3, mode="grid-wrap") * 0.9


def layers(p, seed, cells, sizes):
    return sum(a * noise(p, c, seed + i) for i, (c, a) in enumerate(zip(cells, sizes)))


def mix(a, b, k):
    k = np.clip(k, 0, 1)[..., None]
    return np.asarray(a) * (1 - k) + np.asarray(b) * k


def normals(P, wrap=False, out=None):
    if wrap:
        b = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    else:
        b = np.gradient(P, axis=1)
    n = np.cross(np.gradient(P, axis=0), b)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return n if out is None else n * np.where((n * out).sum(-1).mean() < 0, -1, 1)


def grow(z_ray, seed=11):
    """[(name, points [n, m, 3], colour [n, m, 3], closed?, outward)] in mm; z_ray: height at which the petals leave the head."""
    rng, parts = np.random.default_rng(seed), []
    knots = [0, 0.05, 0.13, 0.27, 0.42, 0.58, 0.74, 0.88, 1]
    R0 = PchipInterpolator(knots, [1.15, 1.55, 2.45, 3.80, 4.70, 5.20, 5.42, 5.60, 5.80])
    Z0 = PchipInterpolator(knots, [-5.45, -5.32, -5.02, -4.25, -3.30, -2.42, -1.72, -1.20, -0.80])
    f = rng.uniform(0, 2 * np.pi, 4)
    lean = np.radians(5.5)

    def askew(P):
        """The whole cup: not round, a little higher on one side, and bumpy."""
        th, d = np.arctan2(P[..., 1], P[..., 0]), P[..., 2:] - (z_ray - 0.9)
        k = np.clip(-d[..., 0] / 1.2, 0, 1)                     # the rim must keep holding the petals
        s = 1 + k * (0.045 * np.cos(2 * th + f[0]) + 0.035 * np.cos(3 * th + f[1]) + 0.02 * np.cos(5 * th + f[2]) + 0.05 * noise(P, 3.5, 5))
        Q = P.copy()
        Q[..., :2] *= s[..., None]
        Q[..., 0] += -d[..., 0] * np.sin(lean) * np.cos(f[3]) * k
        Q[..., 1] += -d[..., 0] * np.sin(lean) * np.sin(f[3]) * k
        Q[..., 2] += k * 0.28 * np.cos(th + f[3])
        return Q

    width = rng.uniform(0.72, 1.35, BRACTS)
    edge = np.r_[0, np.cumsum(width / width.sum())] * 2 * np.pi + 0.3
    ns, nw = 84, 29
    s, w = np.linspace(0, 1, ns), np.linspace(-1, 1, nw)
    dn = np.stack([np.gradient(Z0(s), s), -np.gradient(R0(s), s)], 1)
    dn /= np.linalg.norm(dn, axis=1, keepdims=True)
    split = rng.uniform(0.50, 0.68, BRACTS + 1); split[-1] = split[0]
    for row in (1, 0):                                          # the inner row first
        for k in range(BRACTS):
            a, b = edge[k], edge[k + 1]
            if row:
                a, b = (a + b) / 2, b + (edge[(k + 1) % BRACTS + 1] - edge[(k + 1) % BRACTS]) / 2
            c, full = (a + b) / 2, (b - a) / 2
            cut = np.where(w < 0, split[k], split[k + 1])[None]
            open_ = np.clip((s[:, None] - cut) / (1 - cut), 0, 1)   # 0 joined to its neighbour, 1 at the tip
            tip = np.clip((s - 0.55) / 0.45, 0, 1)
            sharp, long = rng.uniform(1.25, 2.1), rng.uniform(-0.55, 0.65) - 0.15 * row
            flare = (rng.gamma(2.0, 0.42) if not row else 0.05) + 0.05
            twist, bend = rng.normal(0, 0.35), rng.normal(0, 0.10)
            half = np.where(open_ > 0, 1 - open_**sharp, 1.0) * full * (0.985 if not row else 0.85) + 0.004
            th = c + half * w + bend * tip[:, None] ** 2
            rr = R0(s)[:, None] - 0.24 * row + (flare * tip**2.2)[:, None] + twist * w[None] * tip[:, None] ** 2 * 0.5
            zz = Z0(s)[:, None] + ((long - 0.35 * flare) * tip**1.6)[:, None]
            # ribs: one in the middle, a few beside it, each strong somewhere and gone elsewhere
            out = 0.13 * (1 - w[None] ** 2) * np.interp(s, [0, 0.2, 0.6, 1], [0.1, 1, 0.9, 0.3])[:, None]
            ribs = np.zeros((ns, nw))
            for j in range(1 + rng.integers(2, 5)):
                at = rng.normal(0, 0.05) if j == 0 else rng.uniform(-0.85, 0.85)
                wave = at + 0.10 * np.interp(s, np.linspace(0, 1, 6), rng.normal(0, 1, 6))
                strong = np.clip(np.interp(s, np.linspace(0, 1, 6), rng.uniform(-0.2, 1.1, 6)), 0, 1)
                ribs += (0.17 if j == 0 else 0.07) * strong[:, None] * np.exp(-((w[None] - wave[:, None]) / (0.13 if j == 0 else 0.07)) ** 2)
            ribs *= np.interp(s, [0, 0.1, 0.8, 1], [0.35, 1, 0.8, 0])[:, None]
            seam = np.exp(-((1 - np.abs(w)) / 0.10) ** 2)[None] * (open_ == 0) * np.interp(s, [0, 0.12, 1], [0.15, 1, 1])[:, None]
            out = out + ribs - rng.uniform(0.05, 0.12) * seam
            P = np.stack([(rr + out * dn[:, :1]) * np.cos(th), (rr + out * dn[:, :1]) * np.sin(th), z_ray + zz + out * dn[:, 1:]], -1)
            o = np.stack([dn[:, :1] * np.cos(th), dn[:, :1] * np.sin(th), np.broadcast_to(dn[:, 1:], th.shape)], -1)
            P = askew(P + o * layers(P, 20, (1.5, 0.62, 0.27), (0.075, 0.038, 0.014))[..., None])
            # colour
            blot, fine = layers(P, 40, (2.2, 0.8), (0.6, 0.4)), layers(P, 50, (0.33, 0.16), (0.6, 0.5))
            g = np.tile(np.array([0.30, 0.38, 0.085]) * rng.uniform(0.80, 1.15), (ns, nw, 1)) * np.exp(0.20 * blot + 0.13 * fine)[..., None]
            g = mix(g, [0.52, 0.55, 0.22], 0.55 * np.clip(1 - s[:, None] / 0.45, 0, 1) + 0.25 * blot)
            g = mix(g, [0.54, 0.57, 0.24], ribs / 0.16 * 0.6)
            g = mix(g, [0.15, 0.21, 0.035], 0.6 * seam)
            g = mix(g, [0.58, 0.58, 0.30], np.clip((np.abs(w)[None] - 0.78) / 0.2, 0, 1) * (open_ > 0.03) * 0.7)
            g = mix(g, [0.34, 0.16, 0.07], np.clip(noise(P, 0.9, 60) - 0.75, 0, 1) * 1.1 * tip[:, None])       # a reddish flush here and there
            for _ in range(rng.integers(2, 10)):
                i, j = rng.integers(ns // 5, ns - 8), rng.integers(2, nw - 2)
                far = np.linalg.norm(P - P[i, j], axis=-1)
                g = mix(g, [0.07, 0.05, 0.02], np.exp(-(far / rng.uniform(0.04, 0.10)) ** 2) * rng.uniform(0.4, 0.9))
            dry = rng.uniform(0.90, 0.96)
            g = mix(g, [0.10, 0.055, 0.025], np.clip((s[:, None] + 0.02 * fine - dry) / 0.035, 0, 1) * 0.92)
            if row:
                g = mix(g, [0.60, 0.60, 0.26], np.full((ns, nw), 0.55))
                q = int(ns * 0.62); P, g, o = P[q:] - 0.10 * o[q:], g[q:], o[q:]
            parts.append((f"Bract {'inner ' if row else ''}{k + 1:02d} (assumed)", P, g, False, o))
    # what closes the head: the floor under the florets, and the inside of the cup
    a = np.arange(64) / 64 * 2 * np.pi
    rt = np.linspace(1, 0.002, 14)[:, None]
    P = np.stack([5.4 * rt * np.cos(a), 5.4 * rt * np.sin(a), np.repeat(z_ray - 0.1 + 0.9 * np.sqrt(1 - rt**2), 64, 1)], -1)
    parts.append(("Receptacle top (assumed)", P, np.tile([0.80, 0.40, 0.01], (14, 64, 1)) * np.exp(0.2 * noise(P, 0.5, 70))[..., None], True, np.tile([0, 0, 1.0], (14, 64, 1))))
    zf = np.linspace(0, 1, 16)[:, None]
    r, z = np.interp(zf, [0, 0.35, 1], [1.2, 3.55, 4.85]), np.interp(zf, [0, 0.35, 1], [-4.9, -3.75, -1.6]) + z_ray
    P = askew(np.stack([r * np.cos(a), r * np.sin(a), np.repeat(z, 64, 1)], -1))
    parts.append(("Receptacle (assumed)", P, np.tile([0.36, 0.42, 0.12], (16, 64, 1)), True, np.stack([np.cos(a), np.sin(a), 0 * a], -1)[None].repeat(16, 0)))

    # stem: ribs that wander, a slight kink, thick and thin places, and a swollen neck
    n, m = 210, 80
    zf, a = np.linspace(0, 1, n), np.arange(m) / m * 2 * np.pi
    lift = np.array([np.sin(lean) * np.cos(f[3]), np.sin(lean) * np.sin(f[3])]) * 4.4
    zz = z_ray - 5.0 - zf * 31
    mid = np.stack([lift[0] + 1.9 * zf**1.6 + 0.35 * np.sin(5.1 * zf + 0.4) * zf + 0.10 * np.sin(17 * zf), lift[1] - 1.1 * zf**2 + 0.30 * np.sin(6.3 * zf) * zf + 0.08 * np.sin(23 * zf + 1)], 1)
    r = (0.78 + 0.55 * np.exp(-zf / 0.028) + 0.13 * np.exp(-zf / 0.14)) * (1 + 0.05 * np.interp(zf, np.linspace(0, 1, 15), rng.normal(0, 1, 15)))
    lines = 0.0
    for j in range(8):
        at = j / 8 * 2 * np.pi + rng.normal(0, 0.18) + 0.22 * np.interp(zf, np.linspace(0, 1, 9), rng.normal(0, 1, 9))
        d = np.angle(np.exp(1j * (a[None] - at[:, None])))
        lines = lines + rng.uniform(0.05, 0.12) * np.clip(np.interp(zf, np.linspace(0, 1, 9), rng.uniform(0.2, 1.2, 9)), 0, 1)[:, None] * np.exp(-(d / rng.uniform(0.16, 0.26)) ** 2)
    o = np.stack([np.cos(a), np.sin(a), 0 * a], -1)[None].repeat(n, 0)
    P = np.concatenate([mid[:, None] + o[..., :2] * r[:, None, None], np.repeat(zz[:, None, None], m, 1)], -1)
    P = P + o * (lines - 0.04 + layers(P, 80, (1.2, 0.45, 0.2), (0.045, 0.022, 0.008)))[..., None]
    blot, fine = layers(P, 90, (2.5, 0.9), (0.6, 0.4)), layers(P, 95, (0.33, 0.16), (0.6, 0.5))
    g = np.tile([0.23, 0.31, 0.065], (n, m, 1)) * np.exp(0.22 * blot + 0.13 * fine)[..., None]
    g = mix(g, [0.46, 0.51, 0.20], lines / 0.10 * 0.55)
    g = mix(g, [0.52, 0.55, 0.24], np.exp(-zf / 0.04)[:, None] * 0.8 * np.ones(m))
    g = mix(g, [0.30, 0.15, 0.07], np.clip(noise(P * [1, 1, 0.4], 1.1, 97) - 0.8, 0, 1) * 1.0)
    parts.append(("Stem (assumed)", P, g, True, o))
    return parts


def soup(parts):
    """All parts as one mesh: vertices, normals, colours, triangles."""
    V, N, C, Q, n0 = [], [], [], [], 0
    for _, P, g, wrap, o in parts:
        n, m = P.shape[:2]
        i, j = [q.ravel() for q in np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing="ij")]
        k = (j + 1) % m
        V.append(P.reshape(-1, 3)); N.append(normals(P, wrap, o).reshape(-1, 3)); C.append(np.clip(g, 0.004, 0.95).reshape(-1, 3))
        Q.append(np.concatenate([np.stack([i * m + j, i * m + k, (i + 1) * m + k], 1), np.stack([i * m + j, (i + 1) * m + k, (i + 1) * m + j], 1)]) + n0)
        n0 += n * m
    return [np.concatenate(q) for q in (V, N, C, Q)]


def height(fr):
    """Where the petals leave the head."""
    from petal_textures import DISC
    return fr(np.array([DISC], float), np.array([0.083]))[0, 2]
