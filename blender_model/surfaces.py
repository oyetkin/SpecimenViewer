"""B-spline surface patches shared by the fit (PyTorch) and the Blender build."""
import json
import math

import numpy as np


def bspline_basis(n, samples, degree=3, periodic=False):
    """[len(samples), n] weights of n control points; samples in 0..1."""
    x = np.asarray(samples, float)
    if periodic:
        out = np.zeros((len(x), n))
        s = x * n
        i = np.floor(s).astype(int)
        t = s - i
        w = [(1 - t) ** 3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6]
        for j in range(4):
            np.add.at(out, (np.arange(len(x)), (i + j - 1) % n), w[j])
        return out
    from scipy.interpolate import BSpline
    k = min(degree, n - 1)
    t = np.concatenate([np.zeros(k), np.linspace(0, 1, n - k + 1), np.ones(k)])
    return BSpline.design_matrix(np.clip(x, 0, 1 - 1e-9), t, k).toarray()


def d_basis(n, samples, periodic):
    e = 1e-4
    s = np.asarray(samples, float)
    if periodic:
        return (bspline_basis(n, (s + e) % 1, periodic=True) - bspline_basis(n, (s - e) % 1, periodic=True)) / (2 * e)
    a, b = np.clip(s - e, 0, 1), np.clip(s + e, 0, 1)
    return (bspline_basis(n, b) - bspline_basis(n, a)) / (b - a)[:, None]


def round_tip(v, start=0.62):
    """Half width (0..1) of a leaf patch along v: 1, then an elliptic arc that closes the tip, so a
    rectangular control grid still gives a rounded petal. Returns width and its slope."""
    t = np.clip((np.asarray(v, float) - start) / (1 - start), 0, 0.999)
    w = (1 - t**2.5) ** 0.5
    return w, np.where(t > 0, -0.5 * 2.5 * t**1.5 / w / (1 - start), 0.0)


def patch_basis(nu, nv, us, vs, periodic):
    """Weights of the nu x nv control points at every (u, v) sample: ([U, V, nu], [V, nv]) for the
    point, and the pieces needed for the two tangents. Leaf patches (not periodic) are narrowed by
    round_tip."""
    us, vs = np.asarray(us, float), np.asarray(vs, float)
    w, dw = (np.ones(len(vs)), np.zeros(len(vs))) if periodic else round_tip(vs)
    ue = us[:, None] if periodic else 0.5 + (us[:, None] - 0.5) * w[None]
    ue = np.broadcast_to(ue, (len(us), len(vs))).ravel()
    shape = (len(us), len(vs), nu)
    bu = bspline_basis(nu, ue, periodic=periodic).reshape(shape)
    du = d_basis(nu, ue, periodic).reshape(shape)
    slope = np.zeros((len(us), len(vs))) if periodic else (us[:, None] - 0.5) * dw[None]
    return bu, du * w[None, :, None], du * slope[..., None], bspline_basis(nv, vs), d_basis(nv, vs, False)


def unit(v):
    return v / np.linalg.norm(v)


def tube_cp(path, radii, nu):
    path = np.asarray(path, float)
    tan = np.gradient(path, axis=0)
    cp = np.zeros((nu, len(path), 3))
    ref = np.array([0.0, 0.0, 1.0])
    for j in range(len(path)):
        d = unit(tan[j])
        a = unit(np.cross(d, ref))
        b = np.cross(d, a)
        for i in range(nu):
            ph = 2 * math.pi * i / nu
            cp[i, j] = path[j] + radii[j] * (math.cos(ph) * a + math.sin(ph) * b)
    return cp


def evaluate(cp, periodic, us, vs):
    """Points and unnormalised du x dv normals of a patch on a (u, v) grid."""
    bu, du, su, bv, dv = patch_basis(cp.shape[0], cp.shape[1], us, vs, periodic)
    c, cv = np.einsum("bj,ijk->ibk", bv, cp), np.einsum("bj,ijk->ibk", dv, cp)
    p = np.einsum("abi,ibk->abk", bu, c)
    pu = np.einsum("abi,ibk->abk", du, c)
    pv = np.einsum("abi,ibk->abk", bu, cv) + np.einsum("abi,ibk->abk", su, c)
    return p, np.cross(pu, pv)


class ScanView:
    """The scan camera in NumPy: projects surface samples and keeps a depth buffer, to tell which
    part and side every pixel of a scan frame shows."""

    def __init__(self, fit, density=260):
        self.rig = json.loads(str(fit["rig"]))
        self.names = [str(n) for n in fit["names"]]
        self.P, self.N, self.info = {}, {}, {}
        for n in self.names:
            i = self.info[n] = json.loads(str(fit[f"{n}/info"]))
            d = density * 3 if i["kind"] == "putty" else density
            us = np.arange(d) / d if i["periodic"] else (np.arange(d) + 0.5) / d
            p, nr = evaluate(fit[f"{n}/cp"].astype(float), i["periodic"], us, (np.arange(d) + 0.5) / d)
            nr = nr * i["flip"] / (np.linalg.norm(nr, axis=-1, keepdims=True) + 1e-12)
            self.P[n], self.N[n] = p.reshape(-1, 3), nr.reshape(-1, 3)

    def project(self, P, N, k):
        """Pixel x, y, depth and cosine to the viewer (positive = outer side faces the camera)."""
        r = self.rig
        a, e = math.radians(r["tilt_deg"]), math.radians(r["elev_deg"])
        th = 2 * math.pi * k / r["per_turn_refined"]
        ca, sa, ce, se, ct, st = math.cos(a), math.sin(a), math.cos(e), math.sin(e), math.cos(th), math.sin(th)
        R = (np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
             @ np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]]))
        W, H = r["size"]
        D = 1 / math.tan(math.radians(r["fov_deg"]) / 2)
        X = P @ R.T + np.array([r["axis_x"], 0, D])
        f = H / 2 * D
        view = -X / np.linalg.norm(X, axis=1, keepdims=True)
        return f * X[:, 0] / X[:, 2] + W / 2, f * X[:, 1] / X[:, 2] + H / 2, X[:, 2], ((N @ R.T) * view).sum(1)

    def buffers(self, k):
        """Depth and label (2 * part index + side, -1 = backdrop) images for scan frame k."""
        W, H = self.rig["size"]
        depth, label = np.full(H * W, np.inf), np.full(H * W, -1)
        for i, n in enumerate(self.names):
            x, y, z, c = self.project(self.P[n], self.N[n], k)
            xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            px, z, side = (yi * W + xi)[ok], z[ok], (c[ok] < 0).astype(int)
            o = np.argsort(-z)                                              # nearest written last
            px, z, side = px[o], z[o], side[o]
            best = np.full(H * W, np.inf)
            lab = np.full(H * W, -1)
            best[px], lab[px] = z, 2 * i + side
            near = best < depth
            depth[near], label[near] = best[near], lab[near]
        return depth.reshape(H, W), label.reshape(H, W)
