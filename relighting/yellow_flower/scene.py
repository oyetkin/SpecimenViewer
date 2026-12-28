"""The yellow flower as plain triangles with de-lit colours, and rays against them.

    python scene.py                     # work/albedo.npz -> work/flower.npz, images/ check picture (about a minute)

Shapes come from the Blender model (../../yellow_flower), the petals' colour from delight.py. Paper, tape and the sun
that the model was built with are left out. Coordinates: 1 unit = 24 mm, y down, the middle of the flower head at the origin,
as in the other splats' viewers.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from disc import floret_colours
from petal_textures import HERE, WORK, B, T

UNIT = 24.0
CENTRE = np.array([0, 0, 9.0])                                  # mm
AX = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])             # scene (z up) -> viewer (y down)


def to_view(p):
    return (p - CENTRE) @ AX.T / UNIT


def calm(P, u):
    """Take the horns off the petals. From above, the height of a petal's tip hardly shows, and the fit of the Blender model
    let some tips stand up like thorns. Points move along the line of sight of the middle photo, so the view from there stays
    the same; the petal keeps its broad curve, lean and grooves, with slopes that a petal can have."""
    from scipy.ndimage import gaussian_filter1d as smooth
    cam = CAMERA[0]
    z = P[..., 2]
    w = np.linalg.norm(P[:, -1, :2] - P[:, 0, :2], axis=1)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, P.shape[1] // 2, :2], axis=0), axis=1))]
    x = np.linspace(-0.5, 0.5, P.shape[1])[None] * np.maximum(w, 0.3)[:, None]
    c = z.mean(1)
    k = (u > 0.03) & (u < 0.86)
    q = np.polynomial.Polynomial.fit(along[k], c[k], 4)
    e = np.searchsorted(u, 0.86)
    mid = q(along)
    mid[e:] = mid[e] + np.tanh(q.deriv()(along[e]) / 0.35) * 0.35 * (along[e:] - along[e]) - 0.012 * (along[e:] - along[e]) ** 2
    start = np.clip(u / 0.12, 0, 1)
    mid = c * (1 - start) + mid * start
    lean = (z * x).sum(1) / (x * x).sum(1)
    lean[e:] = lean[e]
    lean = smooth(0.35 * np.tanh(lean / 0.35), 6, mode="nearest")
    rest = z - c[:, None] - ((z * x).sum(1) / (x * x).sum(1))[:, None] * x
    lim = 0.09 * np.maximum(w, 0.3)[:, None] * np.interp(u, [0.8, 1], [1, 0])[:, None] + 1e-6
    rest = smooth(lim * np.tanh(rest / lim), 3, axis=0, mode="nearest")
    new = mid[:, None] + lean[:, None] * x + rest
    return cam + (P - cam) * ((cam[2] - new) / (cam[2] - z))[..., None]


CAMERA = [None]
_grid = B.petal_grid


def calm_grid(fr, *a, **k):
    CAMERA[0] = np.array(fr.camera(8 * 17 + 8))[:3, 3]
    P, px, u, v = _grid(fr, *a, **k)
    return calm(P, u), px, u, v


def clean_scene():
    """The Blender scene of ../../yellow_flower with calm petals and clean paint, in soft light, without paper, tape and sun."""
    import math

    import bpy
    B.petal_grid = calm_grid
    alb = np.load(os.path.join(WORK, "albedo.npz"))
    old = B.load_paint()
    fl = np.load(os.path.join(B.HERE, "fit/disc.npz"))["florets"]
    florets = floret_colours(fl)
    paint = {p: (B.srgb(alb[f"{p}/albedo"]) * 255).round().astype(np.uint8) for p in T}
    light = dict(sun=1.5, sun_color=(1, 1, 1), sky=0.62, sky_color=(1, 1, 1))
    sc, fr = B.build(light, paint | {"florets": florets, "tint": old["tint"]}, B.load_relief())
    for ob in list(bpy.data.collections["Surroundings"].objects):
        if ob.type == "MESH":
            bpy.data.objects.remove(ob)
    sun = bpy.data.objects["Sun"]                               # a very wide lamp from above and a little to the left: no shadow has an edge
    sun.data.angle = math.radians(120)
    sun.rotation_euler = B.Vector((0.45, -0.35, -1)).to_track_quat("Z", "Y").to_euler()
    sun.name = sun.data.name = "Soft lamp"
    return sc, fr


def build():
    import bpy
    sc, fr = clean_scene()
    alb = np.load(os.path.join(WORK, "albedo.npz"))
    paint = {p: alb[f"{p}/albedo"] for p in T}
    dg = bpy.context.evaluated_depsgraph_get()
    V, N, C, D, Q, K, n0, hairs = [], [], [], [], [], [], 0, None
    for coll in ("Petals", "Disc florets", "Assumed parts"):
        for ob in bpy.data.collections[coll].objects:
            if ob.type == "CURVE":
                hairs = np.array([[q.co[:3] for q in sp.points] for sp in ob.data.splines])
                continue
            e = ob.evaluated_get(dg)
            me = e.to_mesh()
            me.calc_loop_triangles()
            M = np.array(ob.matrix_world)
            v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v)
            nr = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("normal", nr)
            tri = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get("vertices", tri)
            v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            nr = nr.reshape(-1, 3) @ np.linalg.inv(M[:3, :3])
            nr /= np.linalg.norm(nr, axis=1, keepdims=True) + 1e-12
            if coll == "Petals":
                p = ob.name.split()[1]
                a = paint[p]
                low = B.linear(B.under_petal(B.srgb(a), np.random.default_rng(int(p))))
                lay = me.uv_layers["Photo"].data
                lu = np.empty(len(lay) * 2); lay.foreach_get("uv", lu)
                lv = np.empty(len(me.loops), int); me.loops.foreach_get("vertex_index", lv)
                uv = np.zeros((len(v), 2)); uv[lv] = lu.reshape(-1, 2)
                import cv2
                x, y = (uv[:, 0] * a.shape[1] - 0.5).astype(np.float32), ((1 - uv[:, 1]) * a.shape[0] - 0.5).astype(np.float32)
                pick = lambda im: cv2.remap(im.astype(np.float32), x[None], y[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
                c, d, kind = pick(a), pick(low), 0
            elif coll == "Disc florets":
                q = (v - M[:3, 3]) @ (M[:3, 2] / np.linalg.norm(M[:3, 2]))      # deeper orange towards the foot of a floret
                k = np.clip((q.max() - q) / (0.45 * np.ptp(q)), 0, 1)[:, None]
                c = np.array(ob.color[:3]) * np.array([0.95, 0.72, 0.5]) ** k
                d, kind = c, 1
            else:
                at = me.color_attributes.get("Tone")
                if at is None:
                    c = np.tile([0.80, 0.40, 0.01], (len(v), 1))
                else:
                    c = np.empty(len(at.data) * 4); at.data.foreach_get("color", c); c = c.reshape(-1, 4)[:, :3]
                d, kind = c, 2
            V.append(v); N.append(nr); C.append(c); D.append(d); Q.append(tri.reshape(-1, 3) + n0); K.append(np.full(len(tri) // 3, kind))
            n0 += len(v)
            e.to_mesh_clear()
    v, n, tri = to_view(np.concatenate(V)), np.concatenate(N) @ AX.T, np.concatenate(Q)
    area = np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1) / 2
    g = area > 1e-10
    cam = np.array([np.array(fr.camera(i)) for i in range(len(fr.w))])
    out = dict(v=v, n=n, top=np.concatenate(C), low=np.concatenate(D), tri=tri[g], kind=np.concatenate(K)[g], area=area[g],
               hairs=to_view(hairs), cam_c=to_view(cam[:, :3, 3]), cam_R=np.stack([cam[:, :3, 0] @ AX.T, -cam[:, :3, 1] @ AX.T, -cam[:, :3, 2] @ AX.T], 1),
               f=fr.f, to_sun=-fr.sun @ AX.T)
    np.savez_compressed(os.path.join(WORK, "flower.npz"), **{k: np.asarray(x, np.int32 if k in ("tri", "kind") else np.float32) for k, x in out.items()})
    return out


class Rays:
    def __init__(self, S):
        import trimesh
        from embreex import rtcore_scene as rtcs
        from embreex.mesh_construction import TriangleMesh
        self.S, self.scene = S, rtcs.EmbreeScene()
        TriangleMesh(self.scene, S["v"][S["tri"]].astype(np.float32))

    def blocked(self, o, d):
        return self.scene.run(o.astype(np.float32), d.astype(np.float32), query="OCCLUDED") >= 0

    def hit(self, o, d):
        """Colour (linear, of the side that is seen) and cover for rays."""
        S = self.S
        q = self.scene.run(o.astype(np.float32), d.astype(np.float32), output=1)
        t, ok = q["primID"], q["primID"] >= 0
        i, w1, w2 = S["tri"][t[ok]], q["u"][ok, None], q["v"][ok, None]
        mix = lambda a: a[i[:, 0]] * (1 - w1 - w2) + a[i[:, 1]] * w1 + a[i[:, 2]] * w2
        up = (mix(S["n"]) * d[ok]).sum(1, keepdims=True) < 0
        c = np.zeros((len(o), 3), np.float32)
        c[ok] = np.where(up, mix(S["top"]), mix(S["low"]))
        return c, ok

    def picture(self, R, t, f, cx, cy, W, H, ss=2):
        """Unlit picture and cover through a camera X_cam = R X + t. Averaged in display space, like the splats are blended."""
        x, y = np.meshgrid((np.arange(W * ss) + 0.5) / ss, (np.arange(H * ss) + 0.5) / ss)
        d = np.stack([(x - cx) / f, (y - cy) / f, np.ones_like(x)], -1).reshape(-1, 3) @ R
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = np.broadcast_to(-R.T @ t, d.shape)
        c, a = self.hit(o, d)
        box = lambda q: q.reshape(H, ss, W, ss, -1).mean((1, 3))
        return box(B.srgb(c) * a[:, None]).astype(np.float32), box(a.astype(np.float32))[..., 0]


def load_scene(name="flower"):
    return dict(np.load(os.path.join(WORK, name + ".npz")))


def orbit(spin, elev, dist=6.0):
    """Camera of the web viewer: X_cam = Rx(elev) Ry(spin) X + (0, 0, dist)."""
    a, e = np.radians(spin), np.radians(elev)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return Rx @ Ry, np.array([0, 0, dist])


if __name__ == "__main__":
    import time

    from PIL import Image
    S = build()
    print(len(S["v"]), "corners", len(S["tri"]), "triangles, area by part (mm2)", [round(float(S["area"][S["kind"] == k].sum() * UNIT**2)) for k in range(3)])
    S = load_scene()
    r, t0 = Rays(S), time.time()
    row = []
    for s, e in ((0, 90), (0, 45), (30, 20), (200, 0), (0, -50)):
        R, t = orbit(s, e)
        im, a = r.picture(R, t, 2.255 * 560, 280, 280, 560, 560)
        row.append(im + 0.12 * (1 - a[..., None]))
    i = 8 * 17 + 8
    im, a = r.picture(S["cam_R"][i], -S["cam_R"][i] @ S["cam_c"][i], float(S["f"]), 383.5, 511.5, 768, 1024)
    print("rays: %.1f s" % (time.time() - t0))
    Image.fromarray((np.hstack(row) * 255).clip(0, 255).astype(np.uint8)).save(os.path.join(WORK, "scene.png"))
    Image.fromarray(((im + 0.12 * (1 - a[..., None])) * 255).clip(0, 255).astype(np.uint8)).save(os.path.join(WORK, "scene_photo.png"))
