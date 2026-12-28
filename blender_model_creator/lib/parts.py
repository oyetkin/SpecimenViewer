"""From marks in pictures to 3D starting surfaces: triangulates the points of every part and lays a grid of
B-spline control points through them. Lengths are rig units (picture height = 2)."""
import math

import cv2
import numpy as np

from . import scan
from .surfaces import tube_cp, unit

UP = np.array([0.0, -1.0, 0.0])                             # rig y points down


def locate(spec, rig, frames_of_views, px):
    """Triangulate every point. Returns {part: [positions], [widths]} and a report for the review."""
    out, report = {}, []
    for p in spec["parts"]:
        P, w, worst, bad = [], [], 0.0, ""
        for q in p["points"]:
            obs = [(frames_of_views[o["view"] - 1], o["x"] * px, o["y"] * px) for o in q["seen"]
                   if 1 <= o["view"] <= len(frames_of_views)]
            if len(obs) < 2:
                bad = f"point '{q['what']}' is marked in fewer than 2 views"
                break
            X, e = scan.triangulate(rig, obs, robust=8)
            # leave out marks that clearly belong to something else, if enough remain
            keep = e < max(12 * px * 2, 2.5 * np.median(e))
            if 3 <= keep.sum() < len(obs):
                X, _ = scan.triangulate(rig, [o for o, k in zip(obs, keep) if k], robust=8)
            P.append(X)
            w.append(max(q["width_px"], 1.0) * px / (rig["size"][1] / 2))
            worst = max(worst, float(np.median(e) / px))
        if not bad and (len(P) < 2 or np.linalg.norm(P[-1] - P[0]) < 0.004):
            bad = "its points fall on one spot"
        if bad:
            report.append(f"{p['name']}: LEFT OUT, {bad}")
            continue
        out[p["name"]] = (np.array(P), np.array(w))
        report.append(f"{p['name']}: {worst:.0f} px")
    return out, report


def refine_rig(spec, rig, frames_of_views, px):
    """The marks follow single points right round the turn, which settles the axis, its tilt and the camera
    height better than outlines or short tracks can."""
    from scipy.optimize import least_squares
    obs = [[(frames_of_views[o["view"] - 1], o["x"] * px, o["y"] * px) for o in q["seen"] if 1 <= o["view"] <= len(frames_of_views)]
           for p in spec["parts"] for q in p["points"]]
    obs = [o for o in obs if len(o) >= 4]
    if len(obs) < 8:
        return rig
    names, scale = ("elev_deg", "tilt_deg", "axis_x"), np.array([5.0, 5.0, 0.03])
    x0 = np.array([rig[n] for n in names])
    err = lambda q: np.concatenate([scan.triangulate(dict(rig, **dict(zip(names, x0 + q * scale))), o)[1] for o in obs])
    r = least_squares(err, np.zeros(3), loss="soft_l1", f_scale=3.0, diff_step=0.02)
    new = dict(rig, **{n: float(v) for n, v in zip(names, x0 + r.x * scale)})
    print(f"  rig from {len(obs)} marked points ({np.median(err(np.zeros(3))):.1f} -> {np.median(err(r.x)):.1f} px): "
          f"axis at {0.5 + new['axis_x'] * rig['size'][1] / rig['size'][0] / 2:.3f}, tilt {new['tilt_deg']:+.1f}, "
          f"camera height {new['elev_deg']:+.1f} deg")
    return new


def resample(P, w, n):
    """n points evenly spaced along the path."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    if len(P) >= 3:
        from scipy.interpolate import PchipInterpolator
        return PchipInterpolator(s + np.arange(len(s)) * 1e-9, P)(t), np.interp(t, s, w)
    return np.stack([np.interp(t, s, P[:, i]) for i in range(3)], 1), np.interp(t, s, w)


def blade(P, w, centre, axis, nu, nv):
    """Sheet through base, middle and tip, cupped towards the axis of its flower."""
    b, t = P[0], P[-1]
    m = P[len(P) // 2] if len(P) > 2 else (b + t) / 2
    wm = w[len(w) // 2] if len(w) > 2 else w.max()
    out = m - centre
    out = out - axis * (out @ axis)
    if np.linalg.norm(out) < 0.15 * np.linalg.norm(t - b):
        out = t - centre - axis * ((t - centre) @ axis)
    if np.linalg.norm(out) < 1e-3:
        out = np.array([0, 0, -1.0])
    along = unit(t - b)
    side = np.cross(axis, unit(out))
    side = unit(side - along * (side @ along)) if np.linalg.norm(side - along * (side @ along)) > 0.1 else unit(np.cross(along, out))
    n = unit(np.cross(side, along))
    inward = n if n @ (axis - unit(out)) > 0 else -n
    c = 2 * m - (b + t) / 2
    wb, wt = min(w[0], wm), min(w[-1], wm)
    cp = np.zeros((nu, nv, 3))
    for j, v in enumerate(np.linspace(0, 1, nv)):
        p = (1 - v) ** 2 * b + 2 * v * (1 - v) * c + v * v * t
        ww = np.interp(v, [0, 0.5, 1], [wb, wm * 1.1, max(wt, 0.25 * wm)])
        ww = max(ww, wm * 1.1 * (4 * v * (1 - v)) ** 0.6)
        for i, u in enumerate(np.linspace(-1, 1, nu)):
            cp[i, j] = p + side * u * ww / 2 + inward * 0.12 * wm * (u * u - 0.3) * math.sin(math.pi * v)
    return cp, -inward


def mount_masks(spec, frames, sil, rig, view_frames, px, located):
    """Which outline pixels show the mount: nearer in colour to the marked mount spots than to the parts."""
    lab = lambda k: cv2.cvtColor(cv2.GaussianBlur(frames[k], (0, 0), 1.2), cv2.COLOR_RGB2LAB).astype(np.float32)
    W, H = rig["size"]

    def patch(k, x, y, r):
        x, y = int(np.clip(x, r, W - r - 1)), int(np.clip(y, r, H - r - 1))
        return lab(k)[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3)
    mount = [patch(view_frames[o["view"] - 1], o["x"] * px, o["y"] * px, 6) for o in spec["mount"]["samples"]
             if 1 <= o["view"] <= len(view_frames)]
    if len(mount) < 3:
        return None
    mount = np.concatenate(mount)
    part = [patch(view_frames[o["view"] - 1], o["x"] * px, o["y"] * px, 1) for p in spec["parts"] if p["name"] in located
            for q in p["points"][1:] for o in q["seen"] if 1 <= o["view"] <= len(view_frames)]
    part = np.concatenate(part)
    km = lambda a, n: cv2.kmeans(a, min(n, len(a)), None, (3, 40, 0.1), 3, cv2.KMEANS_PP_CENTERS)[2]
    cv2.setRNGSeed(0)
    cm, cp = km(mount, 6), km(part, 12)
    weight = np.array([0.35, 1.0, 1.0], np.float32)         # light and shade say little, hue says a lot
    out = {}
    for k in range(0, len(frames), max(1, len(frames) // 48)):
        a = lab(k).reshape(-1, 1, 3)
        dm = (((a - cm[None]) * weight) ** 2).sum(-1).min(1)
        dp = (((a - cp[None]) * weight) ** 2).sum(-1).min(1)
        m = ((dm < dp).reshape(H, W) & sil[k]).astype(np.uint8)
        out[k] = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    return out


def mount_surface(masks, rig, sil, lit, nu=110, nv=30):
    """The mount as a height map over a polar grid around the turntable axis."""
    views = sorted(masks)
    r_all = np.linspace(0.02, min(1.15, scan.reach(rig)), 40)
    ph = 2 * math.pi * np.arange(0, nu, 2) / nu
    ys = np.arange(-0.6, 1.0, 0.0125)
    R, PH, Y = np.meshgrid(r_all, ph, ys, indexing="ij")
    P = np.stack([R * np.cos(PH), Y, R * np.sin(PH)], -1).reshape(-1, 3).astype(np.float32)
    W, H = rig["size"]
    judged, inside, clay = (np.zeros(len(P), np.float32) for _ in range(3))
    for k in views:
        x, y, _ = scan.project(rig, P, k)
        xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        xi, yi = np.where(ok, xi, 0), np.where(ok, yi, 0)
        ok &= lit[yi, xi]
        judged += ok
        inside += ok & sil[k][yi, xi]
        clay += ok & masks[k][yi, xi]
    good = ((judged >= 0.2 * len(views)) & (inside >= 0.95 * judged) & (clay >= 0.45 * judged)).reshape(R.shape)
    # the top of the mount is the first level from which the mount continues downwards
    solid = good & np.roll(good, -1, 2) & np.roll(good, -2, 2)
    has = solid.any(2)
    h = np.where(has, ys[solid.argmax(2)], np.nan)
    share = has.mean(1)
    if share.max() < 0.3:
        return None
    rmax = r_all[np.nonzero(share > 0.4)[0].max()]
    # fill gaps from neighbours, then smooth
    known = has.astype(np.float32)
    a, wsum = np.nan_to_num(h).astype(np.float32) * known, known
    for s in (1, 2, 4, 8, 16):
        pad = lambda q: cv2.GaussianBlur(np.concatenate([q[:, -28:], q, q[:, :28]], 1), (0, 0), s)[:, 28:-28]
        b, w = pad(a), pad(wsum)
        fill = np.isnan(h) & (w > 0.05)
        h[fill] = (b / np.maximum(w, 1e-6))[fill]
    h = np.where(np.isnan(h), np.nanmedian(h), h).astype(np.float32)
    h = cv2.medianBlur(np.concatenate([h[:, -5:], h, h[:, :5]], 1), 5)[:, 5:-5]
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((r_all, np.r_[ph, 2 * math.pi]), np.concatenate([h, h[:, :1]], 1))
    rr, pp = np.linspace(0.02, rmax, nv), 2 * math.pi * np.arange(nu) / nu
    cp = np.zeros((nu, nv, 3))
    for j, r in enumerate(rr):
        cp[:, j] = np.stack([r * np.cos(pp), f(np.stack([np.full(nu, r), pp], 1)), r * np.sin(pp)], 1)
    # below what was measured the sides simply go on down, past the lower edge of the picture; the fit shapes them
    last = cp[:, -1:]
    for t in np.linspace(0, 1, 7)[1:]:
        ring = last * [1 + 0.16 * math.sin(t * math.pi / 2), 1, 1 + 0.16 * math.sin(t * math.pi / 2)]
        ring[..., 1] = last[..., 1] + np.maximum(1.45 - last[..., 1], 0.1) * t**1.3
        cp = np.concatenate([cp, ring], 1)
    print(f"mount: top measured on {has.mean():.0%} of the height map, radius {rmax:.2f}")
    return cp


def colours_at(spec_part, frames, view_frames, px):
    c = [frames[view_frames[o["view"] - 1]][int(np.clip(o["y"] * px, 0, frames.shape[1] - 1)),
                                            int(np.clip(o["x"] * px, 0, frames.shape[2] - 1))]
         for q in spec_part["points"][1:] for o in q["seen"] if 1 <= o["view"] <= len(view_frames)]
    return (np.median(np.array(c, float), 0) / 255).clip(0.05, 0.95).tolist() if c else [0.5, 0.5, 0.5]


def build(spec, rig, frames, sil, lit, view_frames, px):
    """Starting surfaces: name -> dict(kind, cp, colour, outside, periodic, size, hair)."""
    where, report = locate(spec, rig, view_frames, px)
    parts, groups = {}, {}
    for p in spec["parts"]:
        if p["name"] in where and p["shape"] == "blade":
            groups.setdefault(p["group"], []).append(p["name"])
    for p in spec["parts"]:
        n = p["name"]
        if n not in where:
            continue
        P, w = where[n]
        length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        per, outside = True, (0, 0, 0)
        if p["shape"] == "blade":
            g = groups[p["group"]]
            if len(g) >= 3:
                centre = np.mean([where[q][0][0] for q in g], 0)
                axis = unit(np.mean([unit(where[q][0][-1] - where[q][0][0]) for q in g], 0) + 1e-6)
                if axis @ (np.mean([where[q][0][-1] for q in g], 0) - centre) < 0:
                    axis = -axis
            else:                                           # a lone leaf: its inner side faces the axis and up
                centre, axis = np.array([0, P[0, 1], 0]), UP
            small = max(length, w.max()) < 0.2
            cp, outside = blade(P, w, centre, axis, *((7, 8) if small else (9, 10)))
            per = False
        elif p["shape"] == "tube":
            q, r = resample(P, w, max(5, len(P)))
            cp = tube_cp(q, r / 2 * 1.05, 8)
        else:
            q, _ = resample(P[[0, -1]], w[[0, -1]], 9)
            s = np.linspace(0, 1, 9)
            r = w.max() / 2 * 1.12 * np.sqrt(np.maximum(1 - (2 * s - 1) ** 2, 0.02))
            cp = tube_cp(q, r, 10)
        parts[n] = dict(kind=p["surface"], shape=p["shape"], cp=cp, colour=colours_at(p, frames, view_frames, px), outside=outside,
                        periodic=per, size=[float(w.max()) * (1 if p["shape"] == "blade" else math.pi), length], hair=p["hair_px"] * px / (rig["size"][1] / 2))
    if spec["mount"]["present"]:
        masks = mount_masks(spec, frames, sil, rig, view_frames, px, where)
        cp = mount_surface(masks, rig, sil, lit) if masks else None
        if cp is None:
            report.append("mount: could not be separated from the specimen by colour")
        else:
            c = [frames[view_frames[o["view"] - 1]][int(np.clip(o["y"] * px, 0, frames.shape[1] - 1)),
                                                    int(np.clip(o["x"] * px, 0, frames.shape[2] - 1))]
                 for o in spec["mount"]["samples"] if 1 <= o["view"] <= len(view_frames)]
            parts["mount"] = dict(kind="mount", shape="mount", cp=cp, colour=(np.median(c, 0) / 255).clip(0.05, 0.95).tolist(),
                                  outside=(0, -1, 0), periodic=True, size=[2.0, 1.0], hair=0.0)
    return parts, report
