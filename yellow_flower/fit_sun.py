"""Sun direction, and petal heights corrected so that every petal's shadow falls where the photo shows it.

    python fit_sun.py [--show /tmp/shadows.png]       # writes fit/shape.npz (about a minute)

Seen from the sun, a shadow edge on the paper and the petal edge that casts it are the same point. That gives the
heights a second measurement from a very different direction, strongest at the petal edges, where parallax is weakest.
"""
import argparse
import os

import cv2
import numpy as np
from scipy.optimize import minimize

from cameras import C, F, H, HERE, REF, W, load, yellow
from fit_heights import NU, NV, bern, depth, ray
from petals import T

# Which petals can have cast which shadow edge (regions of the middle photo, by eye: the shadow is the same fan of
# petals as the flower, turned a little), and the one clear petal-on-petal shadow.
SLIVER = np.array([(92, 100), (95, 170), (100, 200), (108, 235), (116, 270), (119, 290)], float)
ON_PETAL = [("03", "04", [(549, 303), (535, 306), (525, 308), (515, 313), (508, 322), (505, 335), (503, 350), (500, 365), (497, 380), (492, 395), (483, 408), (475, 425)]),
            ("05", "06", [(513, 478), (512, 487), (511, 495), (509, 504), (507, 512), (504, 520), (500, 528)]),
            ("04", "06", [(512, 466), (513, 470)]),
            ("03", "06", [(435, 446), (442, 446), (449, 446), (456, 445), (462, 444)])]


def caster(x, y):
    mid = np.interp(y, SLIVER[:, 1], SLIVER[:, 0])
    if x < 52 and 195 < y < 295:
        return "01" if y < 230 + x * 50 / 48 else "15"
    if y < 292 and x < mid:
        return "01 02"
    if y < 292 and x < 172 and (y < 105 or x < 130):
        return "03"
    if y < 254 and 170 <= x < 212:
        return "04"
    if y < 256 and 212 <= x < 318 or (300 < y < 352 and 280 < x < 318):
        return "05"
    if 562 < y < 650 and 120 < x < 190:
        return "09"
    if x < 140 and 420 < y < 540:
        return "late 08 09 10 11 12 13 14"
    return None


def on_paper(ref):
    """Bare paper that is not in the phone's own shade: here a pixel says for sure whether a petal shades it."""
    near = cv2.dilate(yellow(ref).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ok = ~near
    ok[395:665, 195:610] = False
    ok[690:] = False
    return ok


def shadow(ref):
    return cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), (0, 0), 1.2) < 118


def shadow_edges(ref):
    """[(x, y, casters)] along the edges of the shadow on bare paper."""
    ok = on_paper(ref)
    cs, _ = cv2.findContours(shadow(ref).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [(x, y, k) for c in cs if len(c) > 60 for x, y in c[::3, 0]
            if 3 < x < W - 4 and 3 < y < H - 4 and ok[y, x] and (k := caster(x, y))]


def direction(az, el, n):
    """Unit vector along the light: az in the picture (where shadows point), el above the paper."""
    d = np.array([np.cos(az), np.sin(az), 0.0])
    d -= n * (d @ n)
    return d / np.linalg.norm(d) * np.cos(el) + n * np.sin(el)


def height(k, u, v):
    return np.einsum("ni,nj,ij->n", bern(NU, u), bern(NV, v), k.reshape(NU, NV))


def edge(left, right, k, paper, m=240):
    """The outline of a petal in space: points, their rays / dX by dh, and the basis row for k."""
    f = np.linspace(0, 1, m)
    px = np.concatenate([[np.interp(f * 199, np.arange(200), s[:, j]) for j in (0, 1)] for s in (left, right[::-1])], 1).T
    u, v = np.r_[f, f[::-1]], np.r_[np.zeros(m), np.ones(m)]
    B = np.einsum("ni,nj->nij", bern(NU, u), bern(NV, v)).reshape(2 * m, -1)
    r = ray(*px.T)
    z = 1 / (r @ paper)
    return r * ((1 - B @ k) * z)[:, None], -r * z[:, None], B


SUN = 18.7                                      # what the clock allows is 16 to 20 degrees


STIFF = 0.015                                   # how far a petal may bend from its parallax shape, per spline step
LIT = 0.7                                       # weight of "this spot of the flower is in the sun"


def coarse(fit, ref, paper, seconds=40):
    """First guess: sun, and shift, tilt and twist of every petal, by laying the whole cast shadow over the real one."""
    import cma
    S, w, h = 4, W // 4, H // 4
    small = lambda a: cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    val = small(on_paper(ref)) > 0.7
    dark = small(shadow(ref)) > 0.5
    D, L = dark & val, ~dark & val
    far = np.minimum(cv2.distanceTransform((~D).astype(np.uint8), 2, 3), 12)
    f, n = np.linspace(0, 1, 40), paper / np.linalg.norm(paper)
    E = {p: edge(fit[f"{p}/left"], fit[f"{p}/right"], fit[f"{p}/k"][:NU * NV], paper, 40) for p in T}
    gu, gv = [np.array([np.r_[[0] * 3, np.linspace(0, 1, m - 2), [1] * 3][i + 1:i + 4].mean() for i in range(m)]) for m in (NU, NV)]
    basis = np.stack([np.ones((NU, NV)), np.repeat(gu[:, None], NV, 1), np.repeat(gv[None] - 0.5, NU, 0)], -1).reshape(-1, 3)
    sc = np.r_[6, 1.0, np.tile([0.004, 0.006, 0.006], len(T))]

    def cost(q):
        q = q * sc
        d = direction(np.radians(208 + q[0]), np.radians(SUN + q[1]), n)
        m = np.zeros((h, w), np.uint8)
        for i, p in enumerate(T):
            X = E[p][0] + E[p][1] * (E[p][2] @ (basis @ q[2 + 3 * i:5 + 3 * i]))[:, None]
            Y = X + ((1 - X @ paper) / (d @ paper))[:, None] * d
            cv2.fillPoly(m, [np.round(np.clip((F * Y[:, :2] / Y[:, 2:] + C) / S, -900, 900) * 16).astype(np.int32)], 1, shift=4)
        miss = D & (m == 0)
        gap = np.minimum(cv2.distanceTransform((m == 0).astype(np.uint8), 2, 3), 12)[miss].sum() if miss.any() else 0
        return (far[(m > 0) & L].sum() + gap) / 60 + 0.5 * ((q / sc) ** 2).sum()

    es = cma.CMAEvolutionStrategy(np.zeros(len(sc)), 0.4, dict(seed=2, popsize=24, maxiter=2500, verbose=-9, timeout=seconds))
    es.optimize(cost)
    q = es.result.xbest * sc
    print(f"coarse: cost {es.result.fbest:.1f}, sun {208 + q[0]:.1f} {SUN + q[1]:.2f}")
    return dict(sun=(208 + q[0], SUN + q[1]), shift={p: basis @ q[2 + 3 * i:5 + 3 * i] for i, p in enumerate(T)})


def bending(sigma_u, sigma_v):
    """Penalty matrix on the second differences of a height change, along and across the petal: keeps petals from folding."""
    def diff(m):
        return np.eye(m)[:-2] - 2 * np.eye(m)[1:-1] + np.eye(m)[2:]
    a, b = np.kron(diff(NU), np.eye(NV)) / sigma_u, np.kron(np.eye(NU), diff(NV)) / sigma_v
    return a.T @ a + b.T @ b


def solve(fit, ref, paper, start, rounds=70, trust=4.0, stiff=STIFF, lit=LIT, log=True):
    n = paper / np.linalg.norm(paper)
    k0 = {p: fit[f"{p}/k"][:NU * NV].copy() for p in T}
    ks = {p: k + start["shift"][p] for p, k in k0.items()}
    E = shadow_edges(ref)
    pts = np.array([e[:2] for e in E], float)
    who = np.array([e[2] for e in E], dtype=object)
    bare = on_paper(ref) & ~shadow(ref)
    dark = on_paper(ref) & (cv2.erode(shadow(ref).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    gy, gx = np.mgrid[2:660:7, 2:330:7]
    dark = np.stack([gx[dark[gy, gx]], gy[dark[gy, gx]]], 1).astype(float)
    stiffness = bending(stiff, stiff)
    allc = pts.copy()
    on = np.full(len(E), "paper", dtype=object)
    for rec, cas, p in ON_PETAL:
        p = np.array(p, float)
        pts, who, on = np.r_[pts, p], np.r_[who, np.array([cas] * len(p), object)], np.r_[on, np.full(len(p), rec)]
    from petals import inverse
    Br = {}
    for rec in set(on) - {"paper"}:
        m = inverse((fit[f"{rec}/left"], fit[f"{rec}/right"]), W, H)
        q = np.array([m[int(y), int(x)] for x, y in pts[on == rec]])
        ok = np.isfinite(q[:, 0])
        q = np.where(ok[:, None], q, [0.5, 0.95])
        Br[rec] = np.zeros((len(on), NU * NV))
        Br[rec][on == rec] = np.einsum("ni,nj->nij", bern(NU, q[:, 0]), bern(NV, q[:, 1])).reshape(len(q), -1)
    # spots that the sun reaches in the photo: on the petals, and all over the disc
    nshade = len(pts)
    g = cv2.GaussianBlur(ref[..., 1], (0, 0), 1.0)
    lp, lon, lB = [], [], []
    gu, gv = [q.ravel() for q in np.meshgrid(np.linspace(0.28, 0.92, 16), np.linspace(0.12, 0.88, 7), indexing="ij")]
    from petals import DISC, ON_TOP, patch
    cover = {p: np.zeros((H, W), bool) for p in T}
    for up, low in ON_TOP:
        cover[low] |= np.isfinite(inverse((fit[f"{up}/left"], fit[f"{up}/right"]), W, H)[..., 0])
    for p in T:
        q = patch((fit[f"{p}/left"], fit[f"{p}/right"]), gu, gv)
        k = np.round(q).astype(int)
        ok = (g[k[:, 1], k[:, 0]] > 165) & ~cover[p][k[:, 1], k[:, 0]]
        lp.append(q[ok]); lon += [p] * ok.sum()
        lB.append(np.einsum("ni,nj->nij", bern(NU, gu[ok]), bern(NV, gv[ok])).reshape(-1, NU * NV))
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = np.concatenate([np.stack([DISC[0] + q * np.cos(ang), DISC[1] + q * np.sin(ang)], 1) for q in (15, 35, 55, 66)])
    lp.append(rim); lon += ["disc"] * len(rim); lB.append(np.zeros((len(rim), NU * NV)))
    pts, on, lB = np.concatenate([pts] + lp), np.r_[on, lon], np.concatenate(lB)
    who = np.r_[who, np.array(["lit"] * len(lon), object)]
    for rec in list(T) + ["disc"]:
        old = Br.get(rec, np.zeros((nshade, NU * NV)))
        new = np.zeros((len(on), NU * NV))
        new[:nshade] = old
        new[nshade:][on[nshade:] == rec] = lB[on[nshade:] == rec]
        Br[rec] = new
    r = ray(*pts.T)
    z = 1 / (r @ paper)
    sun = np.radians(start["sun"])
    names = sorted(T)
    at = {p: i * NU * NV for i, p in enumerate(names)}
    N = len(names) * NU * NV + 2
    for it in range(rounds):
        d = direction(*sun, n)
        e1 = np.cross(d, n); e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        V = np.stack([e1, e2])                                  # the sun's view
        A, g = np.zeros((N, N)), np.zeros(N)
        for p in names:                                         # parallax, trusted `trust` times less than its own estimate
            s = slice(at[p], at[p] + NU * NV)
            I = fit[f"{p}/info"] / trust**2
            A[s, s] += I
            g[s] -= I @ (ks[p] - k0[p])
            A[s, s] += stiffness
            g[s] -= stiffness @ (ks[p] - k0[p])
        A[-2, -2] += 1 / np.radians(8) ** 2
        A[-1, -1] += 1 / np.radians(1.0) ** 2
        g[-1] -= (sun[1] - np.radians(SUN)) / np.radians(1.0) ** 2
        cost, cost_on = [], []
        sig = 2.0 / F * (1 + 8 * max(0, 1 - it / 30))           # coarse to fine, about 2 pixels in the end
        ed = {p: edge(fit[f"{p}/left"], fit[f"{p}/right"], ks[p], paper) for p in names}

        def pull(p, j, Y, wt, rec="paper", m=None, keep=True):
            """Point j[i] of petal p's outline and the shaded point Y[i] should coincide as seen from the sun."""
            nonlocal A, g
            X, dX, B = ed[p]
            q, y = X @ V.T, Y @ V.T
            tan = q[np.minimum(j + 2, len(q) - 1)] - q[np.maximum(j - 2, 0)]
            nr = np.stack([tan[:, 1], -tan[:, 0]], 1) / (np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12)
            e = ((y - q[j]) * nr).sum(1)
            if keep:
                cost.append(np.abs(e) * F)
            w = wt / (1 + (e / (3 * sig)) ** 2) / sig**2 / 6
            J = np.zeros((len(e), N))
            J[:, at[p]:at[p] + NU * NV] = -((dX[j] @ V.T) * nr).sum(1)[:, None] * B[j]
            if rec != "paper":
                J[:, at[rec]:at[rec] + NU * NV] += ((-r[m] * z[m][:, None]) @ V.T * nr).sum(1)[:, None] * Br[rec][m]
            for a in (0, 1):                                    # turning the sun turns the view
                s2 = sun.copy(); s2[a] += 1e-4
                d2 = direction(*s2, n)
                f1 = np.cross(d2, n); f1 /= np.linalg.norm(f1)
                J[:, N - 2 + a] = (((Y - X[j]) @ (np.stack([f1, np.cross(d2, f1)]) - V).T / 1e-4) * nr).sum(1)
            A += (J * w[:, None]).T @ J
            g -= J.T @ (w * e)

        for label in sorted(set(who) - {"lit"}):
            cand = label.split()
            if cand[0] == "late":
                if it < 40:
                    continue
                cand = cand[1:]
            for rec in sorted(set(on[who == label])):
                m = (who == label) & (on == rec)
                hr = np.zeros(m.sum()) if rec == "paper" else Br[rec][m] @ ks[rec]
                Y = r[m] * ((1 - hr) * z[m])[:, None]
                y = Y @ V.T
                dist = np.stack([((y[:, None] - (ed[p][0] @ V.T)[None]) ** 2).sum(-1) for p in cand])
                near = dist.min(2).argmin(0)
                for i, p in enumerate(cand):
                    c = near == i
                    if c.any():
                        mm = np.nonzero(m)[0][c]
                        if rec == "paper":
                            pull(p, dist[i][c].argmin(1), Y[c], np.ones(c.sum()))
                        else:
                            pull(p, dist[i].argmin(1), Y, np.ones(len(Y)) * 4, rec, m)
                            cost_on.append((rec, p, np.median(cost[-1])))
                            break
        # no petal may shade a spot that is lit: push its outline aside
        if it > 15:
            nlit = 0
            for rec in sorted(set(on[nshade:])):
                m = np.nonzero((who == "lit") & (on == rec))[0]
                hr = np.full(len(m), 0.094) if rec == "disc" else Br[rec][m] @ ks[rec]
                Y = r[m] * ((1 - hr) * z[m])[:, None]
                y = Y @ V.T
                for p in names:
                    if p == rec:
                        continue
                    q = ed[p][0] @ V.T
                    poly = (q * 1e5).astype(np.float32)[:, None]
                    inside = np.array([cv2.pointPolygonTest(poly, tuple(float(c) for c in a), False) > 0 for a in y * 1e5])
                    j = ((y[:, None] - q[None]) ** 2).sum(-1).argmin(1)
                    bad = inside & (((ed[p][0][j] - Y) @ d) < 0)
                    nlit += bad.sum()
                    if bad.any():
                        pull(p, j[bad], Y[bad], np.full(bad.sum(), lit), "paper" if rec == "disc" else rec, m[bad], keep=False)
            if log and it in (16, rounds - 1):
                print(f"   {nlit} of {len(on) - nshade} sunlit spots shaded by the model")
        # and no petal may shade paper that is lit
        Ya = ray(*allc.T); Ya = Ya / (Ya @ paper)[:, None]
        for p in names:
            X = ed[p][0]
            Y = X + ((1 - X @ paper) / (d @ paper))[:, None] * d
            q = np.round(F * Y[:, :2] / Y[:, 2:] + C).astype(int)
            ins = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < W) & (q[:, 1] < H)
            bad = np.nonzero(ins)[0]
            bad = bad[bare[q[bad, 1], q[bad, 0]]]
            if len(bad) and it > 5:
                D = ((q[bad][:, None] - allc[None]) ** 2).sum(-1)
                pull(p, bad, Ya[D.argmin(1)], np.full(len(bad), 0.5), keep=False)
        # and dark paper must be shaded by some petal: pull the nearest outline over it
        if it > 5:
            polys = {}
            for p in names:
                X = ed[p][0]
                Y = X + ((1 - X @ paper) / (d @ paper))[:, None] * d
                polys[p] = F * Y[:, :2] / Y[:, 2:] + C
            m = np.zeros((H, W), np.uint8)
            a = np.linspace(0, 2 * np.pi, 40)
            X = ray(DISC[0] + 74 * np.cos(a), DISC[1] + 74 * np.sin(a))
            X = X * ((1 - 0.094) / (X @ paper))[:, None]         # the disc casts a shadow too
            Y = X + ((1 - X @ paper) / (d @ paper))[:, None] * d
            for q in [*polys.values(), F * Y[:, :2] / Y[:, 2:] + C]:
                cv2.fillPoly(m, [np.round(np.clip(q, -2000, 2000) * 16).astype(np.int32)], 1, shift=4)
            miss = dark[m[dark[:, 1].astype(int), dark[:, 0].astype(int)] == 0]
            if len(miss):
                D = np.stack([((miss[:, None] - q[None]) ** 2).sum(-1) for q in polys.values()])
                Yd = ray(*miss.T); Yd = Yd / (Yd @ paper)[:, None]
                near = D.min(2).argmin(0)
                for i, p in enumerate(polys):
                    c = near == i
                    if c.any():
                        pull(p, D[i][c].argmin(1), Yd[c], np.full(c.sum(), 1.0), keep=False)
        st = np.linalg.solve(A, g)
        st *= min(1, 0.01 / np.abs(st[:-2]).max())
        for p in names:
            ks[p] += st[at[p]:at[p] + NU * NV]
        sun = sun + st[-2:]
        if log and it == rounds - 1:
            for rec, cas, c in cost_on:
                print(f"   shadow of {cas} on {rec}: {c:.1f} px off")
        if log and (it % 15 == 0 or it == rounds - 1):
            print(f"round {it}: shadow edges off by {np.median(np.concatenate(cost)):.1f} px (median, seen from the sun), sun {np.degrees(sun).round(2)}")
    return ks, k0, sun, n


def cast(ks, fit, sun, paper, n):
    m = np.zeros((H, W), np.uint8)
    d = direction(*sun, n)
    out = {}
    for p in T:
        X = edge(fit[f"{p}/left"], fit[f"{p}/right"], ks[p], paper)[0]
        Y = X + ((1 - X @ paper) / (d @ paper))[:, None] * d
        q = F * Y[:, :2] / Y[:, 2:] + C
        out[p] = q
        cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 1, shift=4)
    return m > 0, out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--show")
    a = a.parse_args()
    ims, _ = load()
    ref = ims[REF]
    paper = np.load(os.path.join(HERE, "fit/cameras.npz"))["paper"]
    fit = dict(np.load(os.path.join(HERE, "fit/heights.npz")))
    ks, k0, sun, n = solve(fit, ref, paper, coarse(fit, ref, paper))
    for p in T:
        dk = ks[p] - k0[p]
        if np.abs(dk).max() > 0:
            print(p, "changed by", np.abs(dk).mean().round(4), "largest", np.abs(dk).max().round(4))
    np.savez(os.path.join(HERE, "fit/shape.npz"), sun=direction(*sun, n), sun_deg=np.degrees(sun),
             **{f"{p}/k": k for p, k in ks.items()}, **{f"{p}/{s}": fit[f"{p}/{s}"] for p in T for s in ("left", "right")})
    m, _ = cast(ks, fit, sun, paper, n)
    ok = on_paper(ref)
    print(f"shadow on bare paper: {(m & ok & shadow(ref)).sum() / ((m | shadow(ref)) & ok).sum():.3f} overlap (1 is perfect)")
    if a.show:
        import colorsys
        from PIL import Image
        m, out = cast(ks, fit, sun, paper, n)
        big = cv2.resize(ref, None, fx=2, fy=2)
        for p, q in out.items():
            col = [int(255 * c) for c in colorsys.hsv_to_rgb((int(p) * 0.38) % 1, 0.9, 1)]
            cv2.polylines(big, [np.round(q * 32).astype(np.int32)], True, col, 1, cv2.LINE_AA, 4)
            cv2.putText(big, p, tuple(int(v) for v in np.clip(q[240] * 2, 5, 1900)), 0, 0.8, col, 2)
        for x, y, k in shadow_edges(ref):
            cv2.circle(big, (2 * int(x), 2 * int(y)), 2, (0, 255, 0), -1)
        Image.fromarray(big[:1500, :1300]).save(a.show)


if __name__ == "__main__":
    main()
