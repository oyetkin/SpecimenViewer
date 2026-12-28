"""The flower under a simulated sun, ray by ray, to compare with the photographs.

    python sun.py --save                # the whole flower as triangles, work/sunlit_flower.npz
    python sun.py                       # after relief.py: work/sun_match.png and the numbers (10 seconds); --cup: the underside, work/cup.png
"""
import os
import sys

import numpy as np
from PIL import Image

from cup import grow, height, soup
from petal_textures import REF, TU, TV, WORK, B, T, load
from build_scene import linear, srgb
from relief import PAINT, SHADE, SUN, frame, unit
from scene import UNIT, Rays, load_scene, orbit, to_view, AX

SKY = 0.117 * np.array([0.61, 0.80, 1.0])                       # on the open paper


def sunlit_scene(S=None):
    """The scene's triangles with the petals replaced by the ones with relief. Normals of petals come from relief.py."""
    S = S or load_scene()
    z, prof = np.load(os.path.join(WORK, "relief.npz")), np.load(os.path.join(WORK, "albedo.npz"))
    V, N, C, Q, n0 = [], [], [], [], 0
    for p in T:
        P = z[f"{p}/P"].astype(float)
        P = P + frame(P)[2] * z[f"{p}/bump"][..., None]
        n = z[f"{p}/n"].astype(float)
        P, claw = B.rooted(P)
        n = np.concatenate([np.repeat(n[:1], claw, 0), n])
        m = len(P)
        a, b = [q.ravel() for q in np.meshgrid(np.arange(m - 1), np.arange(TV - 1), indexing="ij")]
        quad = np.concatenate([np.stack([a * TV + b, a * TV + b + 1, (a + 1) * TV + b + 1], 1), np.stack([a * TV + b, (a + 1) * TV + b + 1, (a + 1) * TV + b], 1)])
        V.append(to_view(P).reshape(-1, 3)); N.append(n.reshape(-1, 3) @ AX.T); Q.append(quad + n0)
        c = PAINT * np.exp((prof["profile"][:, None] + z[f"{p}/veins"])[..., None] * [0.35, 1.0, 1.6])
        c = np.concatenate([np.repeat(c[:1], claw, 0), c])
        C.append(c.reshape(-1, 3)); n0 += m * TV
    rest = S["tri"][S["kind"] == 1]
    used, inv = np.unique(rest, return_inverse=True)
    np_ = n0
    V.append(S["v"][used]); N.append(S["n"][used]); C.append(S["top"][used]); Q.append(inv.reshape(-1, 3) + n0)
    n0 += len(used)
    cv, cn, cc, cq = soup(grow(height(B.Frame())))
    V.append(to_view(cv)); N.append(cn @ AX.T); C.append(cc); Q.append(cq + n0)
    v, n, c, tri = [np.concatenate(q) for q in (V, N, C, Q)]
    kind = np.r_[np.zeros(np_, int), np.ones(len(used), int), np.full(len(cv), 2)]
    area = np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1) / 2
    return dict(S, v=v.astype(np.float32), n=n.astype(np.float32), top=c.astype(np.float32), low=c.astype(np.float32), tri=tri.astype(np.int32), petal=kind == 0, kind=kind[tri[:, 0]], area=area.astype(np.float32))


def render(rays, S, R, t, f, cx, cy, W, H, to_sun, sun=SUN, shade=SHADE, shadows=True, paper=None, ss=2, soft=0.0046, seed=0):
    x, y = np.meshgrid((np.arange(W * ss) + 0.5) / ss, (np.arange(H * ss) + 0.5) / ss)
    d = unit(np.stack([(x - cx) / f, (y - cy) / f, np.ones_like(x)], -1).reshape(-1, 3) @ R).astype(np.float32)
    o = np.broadcast_to((-R.T @ t).astype(np.float32), d.shape).copy()
    q = rays.scene.run(o, d, output=1)
    ok = q["primID"] >= 0
    out, X, N = np.zeros((len(d), 3)), np.zeros((len(d), 3)), np.zeros((len(d), 3))
    rng = np.random.default_rng(seed)
    i, w1, w2 = S["tri"][q["primID"][ok]], q["u"][ok, None], q["v"][ok, None]
    mix = lambda a: a[i[:, 0]] * (1 - w1 - w2) + a[i[:, 1]] * w1 + a[i[:, 2]] * w2
    X[ok], N[ok], c = mix(S["v"]), unit(mix(S["n"])), mix(S["top"])
    away = (N[ok] * d[ok]).sum(1) > 0
    n_seen = np.where(away[:, None], -N[ok], N[ok])
    k = np.zeros(len(d), bool)
    if paper is not None:                                       # (point, normal) of the sheet
        s = ((paper[0] - o) @ paper[1]) / (d @ paper[1])
        k = ~ok & (s > 0)
        X[k] = o[k] + d[k] * s[k, None]
        N[k] = paper[1]
    hit = ok | k
    L = unit(to_sun + rng.normal(0, soft, (hit.sum(), 3)))
    side = np.sign((N[hit] * L).sum(1, keepdims=True))
    v = np.ones(hit.sum())
    if shadows:
        v = (rays.scene.run((X[hit] + side * N[hit] * 0.06 / UNIT + L * 0.12 / UNIT).astype(np.float32), L.astype(np.float32), output=1)["primID"] < 0).astype(float)
    V = np.zeros(len(d)); V[hit] = v
    LL = np.zeros((len(d), 3)); LL[hit] = L
    nl = (n_seen * LL[ok]).sum(1)
    through = np.clip(-nl, 0, None)[:, None] * V[ok, None] * np.where(S["petal"][i[:, 0]], 0.35, 0)[:, None] * [1, 0.72, 0.3]
    out[ok] = c * (shade + sun * (np.clip(nl, 0, None)[:, None] * V[ok, None] + through))
    if paper is not None:
        out[k] = 0.80 * (SKY + sun / np.array([2.12, 2.36, 2.3]) * 2.35 * np.clip(LL[k] @ paper[1], 0, None)[:, None] * V[k, None]) / 0.80 * 0.72
    im = srgb(np.clip(out, 0, 1)).reshape(H, ss, W, ss, 3).mean((1, 3))
    return im, ok.reshape(H, ss, W, ss).mean((1, 3))


def cup_views(S, size=640):
    """The underside close up, in a sun over the viewer's shoulder."""
    rays, ims = Rays(S), []
    for spin, elev, dist in ((0, -38, 2.6), (120, -20, 2.6), (240, -62, 2.6)):
        R, t = orbit(spin, elev, dist)
        t = t + [0, -0.02, 0]
        sun = R.T @ unit(np.array([-0.6, -0.65, -0.6]))
        im, m = render(rays, S, R, t, 2.255 * size, size / 2, size / 2, size, size, sun, sun=np.array([1.05, 1.0, 0.92]) * 1.15, shade=np.array([0.27, 0.26, 0.24]), soft=0.03)
        ims.append(im * m[..., None] + 0.09 * (1 - m[..., None]))
    Image.fromarray((np.hstack(ims).clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(WORK, "cup.png"))


def main():
    S = sunlit_scene()
    if "--save" in sys.argv:                                    # for train_yellow.py --sunlit
        return np.savez(os.path.join(WORK, "sunlit_flower.npz"), **S)
    if "--cup" in sys.argv:
        return cup_views(S)
    rays, fr = Rays(S), B.Frame()
    ims, _ = load()
    R, t, f = S["cam_R"][REF], -S["cam_R"][REF] @ S["cam_c"][REF], float(S["f"])
    origin = to_view(fr(np.array([[383.5, 511.5]]), np.zeros(1)))[0]
    paper = (origin, np.array([0, -1.0, 0]))
    cam = (R, t, f, 383.5, 511.5, 768, 1024)
    a, m = render(rays, S, *cam, S["to_sun"], paper=paper)
    b, _ = render(rays, S, *cam, S["to_sun"], paper=paper, shadows=False)
    photo = ims[REF] / 255.0
    e = lambda q, k: -10 * np.log10(((q - photo)[k] ** 2).mean())
    lit = (m > 0.99) & (photo[..., 1] > 0.62) & (np.abs(a - b).max(-1) < 0.02)
    print(f"where the sun reaches: {e(a, lit):.1f} dB ({lit.sum() / (m > 0.99).sum():.0%} of the flower); whole flower with its shadows: {e(a, m > 0.99):.1f} dB")
    box = np.s_[190:890, 40:730]
    Image.fromarray((np.hstack([photo[box], a[box], b[box]]) * 255).astype(np.uint8)).save(os.path.join(WORK, "sun_match.png"))


if __name__ == "__main__":
    main()
