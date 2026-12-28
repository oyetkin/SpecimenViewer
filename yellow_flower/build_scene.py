"""Build the Blender scene of the yellow flower (Euryops pectinatus) from the fitted shapes.

    pip install bpy                                 # Blender 5.x as a Python module
    python build_scene.py --out yellow_flower.blend

Millimetres. The paper is the plane z = 0, the foot of the disc is the origin, +x is right and +y up in the photos.
The camera, the sun and the sky are those of the middle photo; camera_at(scene, frame, i) moves the camera to photo i.
The size is a guess from the species: the flower is taken to be 48 mm across.
"""
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from petals import DISC, T                                                   # noqa: E402

W, H, REF = 768, 1024, 8 * 17 + 8
SPAN = 48.0                                     # mm, tip to tip
NU, NV = 7, 5


# ---- shapes shared with the fit
def bern(n, x):
    from scipy.interpolate import BSpline
    k = np.r_[[0] * 3, np.linspace(0, 1, n - 2), [1] * 3]
    return np.nan_to_num(BSpline.design_matrix(np.clip(x, 0, 1 - 1e-9), k, 3).toarray())


class Frame:
    """Photo pixels plus height above the paper -> millimetres in the scene."""

    def __init__(self):
        c = np.load(os.path.join(HERE, "fit/cameras.npz"))
        self.f, self.paper, self.w, self.t = float(c["f"]), c["paper"], c["w"], c["t"]
        n = self.paper / np.linalg.norm(self.paper)
        ez = -n
        ex = np.array([1.0, 0, 0]) - n * n[0]
        ex /= np.linalg.norm(ex)
        self.A = np.stack([ex, np.cross(ez, ex), ez])           # camera axes -> scene axes
        s = np.load(os.path.join(HERE, "fit/shape.npz"))
        self.sun = self.A @ s["sun"]
        tips = np.array([(s[f"{p}/left"][-1]) for p in T], float)
        far = np.linalg.norm(tips[:, None] - tips[None], axis=-1).max()
        self.mm = SPAN / (far / self.f * 0.87)
        self.o = np.zeros(3)
        self.o = self(np.array([DISC], float), np.zeros(1))[0]

    def __call__(self, px, h):
        r = np.concatenate([(px - [(W - 1) / 2, (H - 1) / 2]) / self.f, np.ones((len(px), 1))], 1)
        X = r * ((1 - h) / (r @ self.paper))[:, None]
        return X @ self.A.T * self.mm - self.o

    def camera(self, i):
        import cv2
        R = cv2.Rodrigues(self.w[i])[0]
        c = -R.T @ self.t[i]                                    # where the camera is
        M = np.eye(4)
        for k, ax in enumerate((R[0], -R[1], -R[2])):
            M[:3, k] = self.A @ ax
        M[:3, 3] = self.A @ c * self.mm - self.o
        return Matrix(M.tolist())


def petal_grid(fr, s, p, mu=170, mv=81, relief=None):
    """Points of a petal [mu, mv, 3], and the photo pixel of each. The base is led in under the disc florets."""
    u = np.linspace(0, 1, mu)
    u = 1 - (1 - u) ** 1.15                                     # finer towards the tip
    v = np.linspace(0, 1, mv)
    L, Rr = s[f"{p}/left"], s[f"{p}/right"]
    side = [np.stack([np.interp(u * 199, np.arange(200), q[:, j]) for j in (0, 1)], 1) for q in (L, Rr)]
    px = side[0][:, None] + (side[1] - side[0])[:, None] * v[None, :, None]
    h = np.einsum("ai,bj,ij->ab", bern(NU, u), bern(NV, v), s[f"{p}/k"].reshape(NU, NV))
    if relief is not None:
        h = h + relief(u, v)
    # the very end is a few pixels of steep edge in every photo: carry the petal on along a gentle curve instead,
    # and let both edges end in the same point
    k = np.searchsorted(u, 0.95)
    slope = np.clip((h[k] - h[np.searchsorted(u, 0.80)]).mean() / 0.15, -0.03, 0.03)
    on = h[k] + slope * (u[k:, None] - u[k])
    on = on + (on.mean(1, keepdims=True) - on) * ((u[k:, None] - u[k]) / (1 - u[k])) ** 2
    mixin = np.clip((u[k:, None] - u[k]) / 0.03, 0, 1)
    h[k:] = h[k:] * (1 - mixin) + on * mixin
    base = np.clip(1 - u[:, None] / 0.26, 0, 1) ** 1.3                 # the florets stand about a millimetre above the petals
    h = h * (1 - base) + np.minimum(h, 0.082) * base
    root = np.clip(1 - u[:, None] / 0.16, 0, 1) ** 1.2                 # and all of them leave the head just above the bracts
    h = h * (1 - root) + 0.0805 * root
    return fr(px.reshape(-1, 2), h.ravel()).reshape(mu, mv, 3), px, u, v


def rooted(P, n=8, r_in=3.0, z_in=None):
    """Add a claw that runs from the visible base of the petal inwards to the rim of the receptacle."""
    a = P[0]
    mid = a.mean(0)
    dirn = -mid[:2] / np.linalg.norm(mid[:2])
    end = np.array([*(-dirn * r_in), mid[2] - 0.7 if z_in is None else z_in])
    rows = []
    for k in np.linspace(0, 1, n + 1)[:-1]:
        c = end + (mid - end) * k
        rows.append(c + (a - mid) * (0.35 + 0.65 * k))
    return np.concatenate([np.array(rows), P], 0), n


def grid_mesh(name, P, uv=None, out=(0, 0, 1)):
    mu, mv = P.shape[:2]
    a, b = [q.ravel() for q in np.meshgrid(np.arange(mu - 1), np.arange(mv - 1), indexing="ij")]
    quads = np.stack([a * mv + b, a * mv + b + 1, (a + 1) * mv + b + 1, (a + 1) * mv + b], 1)
    q = P.reshape(-1, 3)
    n = np.cross(q[quads[:, 1]] - q[quads[:, 0]], q[quads[:, 3]] - q[quads[:, 0]])
    if (n @ np.asarray(out, float)).mean() < 0:                 # this side out: the upper one if nothing else is said
        quads = quads[:, ::-1]
    me = bpy.data.meshes.new(name)
    me.from_pydata(q.tolist(), [], quads.tolist())
    if uv is not None:
        lay = me.uv_layers.new(name="Photo")
        lay.data.foreach_set("uv", uv.reshape(-1, 2)[quads.ravel()].ravel().astype(np.float32))
    me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    me.update()
    return me


# ---- materials
def nodes(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links


def image_from(name, arr, colorspace="sRGB"):
    a = np.asarray(arr)
    a = a.astype(np.float32) / 255 if a.dtype == np.uint8 else a.astype(np.float32)
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=False, float_buffer=False)
    im.colorspace_settings.name = colorspace
    im.pixels.foreach_set(np.concatenate([a[::-1], np.ones((h, w, 1), np.float32)], 2).ravel())
    im.update()
    im.pack()
    return im


def leafy(name, color, trans=0.4, rough=0.45, spec=0.35, image=None, trans_tint=(1.0, 0.85, 0.25), bump=0.0, bump_scale=6.0, per_object=False):
    """Reflecting plus letting light through: petals, florets, green parts."""
    m, N, L = nodes(name)
    pr = N["Principled BSDF"]
    pr.inputs["Roughness"].default_value = rough
    pr.inputs["Specular IOR Level"].default_value = spec
    tr, ms = N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
    ms.inputs[0].default_value = trans
    if image is not None or per_object:
        tx = N.new("ShaderNodeObjectInfo" if per_object else "ShaderNodeTexImage")
        if image is not None:
            tx.image, tx.extension, tx.interpolation = image, "EXTEND", "Cubic"
        mx = N.new("ShaderNodeMix")
        mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
        mx.inputs["Factor"].default_value = 1.0
        cin = [i for i in mx.inputs if i.type == "RGBA"]
        cin[1].default_value = (*trans_tint, 1)
        L.new(tx.outputs["Color"], pr.inputs["Base Color"])
        L.new(tx.outputs["Color"], cin[0])
        L.new([o for o in mx.outputs if o.type == "RGBA"][0], tr.inputs["Color"])
    else:
        pr.inputs["Base Color"].default_value = (*color, 1)
        tr.inputs["Color"].default_value = (*[c * t for c, t in zip(color, trans_tint)], 1)
    if bump:
        nz, bp, co = N.new("ShaderNodeTexNoise"), N.new("ShaderNodeBump"), N.new("ShaderNodeTexCoord")
        nz.inputs["Scale"].default_value = bump_scale
        bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, 0.05
        L.new(co.outputs["Object"], nz.inputs["Vector"])
        L.new(nz.outputs[0], bp.inputs["Height"])
        L.new(bp.outputs["Normal"], pr.inputs["Normal"])
    L.new(pr.outputs[0], ms.inputs[1])
    L.new(tr.outputs[0], ms.inputs[2])
    L.new(ms.outputs[0], N["Material Output"].inputs["Surface"])
    return m


def under_petal(paint, rng):
    """The lower side of a petal, never photographed: the paint of the upper side, a little duller and greener towards the
    base, with the fine parallel veins that such petals show from below (reference/)."""
    h, w = paint.shape[:2]
    u, v = np.linspace(0, 1, h)[:, None], np.linspace(-1, 1, w)[None]
    c = linear(paint.astype(np.float32) / 255 if paint.dtype == np.uint8 else paint)
    lines = np.zeros((h, w))
    for q, d in ((-0.62, 0.7), (-0.32, 1.0), (0.0, 0.8), (0.31, 1.0), (0.63, 0.7), (-0.47, 0.35), (0.16, 0.35), (-0.15, 0.35), (0.48, 0.35), (0.82, 0.4), (-0.81, 0.4)):
        q = q + 0.02 * np.sin(u * rng.uniform(4, 9) + rng.uniform(0, 6))
        lines += d * np.exp(-((v - q) / 0.022) ** 2) * np.interp(u, [0, 0.06, 0.8, 0.97], [0.5, 1, 0.8, 0])
    soft = 1 - 0.30 * np.clip(lines, 0, 1) + 0.03 * cloud(rng, (h, w), (14, 1.2))
    c = c * soft[..., None] * [0.90, 0.88, 1.0]
    green = 0.45 * np.clip(1 - u / 0.22, 0, 1) ** 1.5 * np.ones((1, w))
    return srgb(blend(c, [0.42, 0.44, 0.03], green))


def two_sided(m, image):
    """Give a petal's material another picture for the lower side. The node "Turned" is set to 1 while the mesh is turned over (baking)."""
    N, L = m.node_tree.nodes, m.node_tree.links
    tx = next(n for n in N if n.type == "TEX_IMAGE")
    uses = [q.to_socket for q in tx.outputs["Color"].links]
    lo, geo, val, sub, ab, mx = (N.new(k) for k in ("ShaderNodeTexImage", "ShaderNodeNewGeometry", "ShaderNodeValue", "ShaderNodeMath", "ShaderNodeMath", "ShaderNodeMix"))
    lo.image, lo.extension, lo.interpolation = image, "EXTEND", "Cubic"
    val.name = "Turned"
    val.outputs[0].default_value = 0
    sub.operation, ab.operation = "SUBTRACT", "ABSOLUTE"
    mx.data_type = "RGBA"
    L.new(geo.outputs["Backfacing"], sub.inputs[0]); L.new(val.outputs[0], sub.inputs[1]); L.new(sub.outputs[0], ab.inputs[0]); L.new(ab.outputs[0], mx.inputs["Factor"])
    cin = [i for i in mx.inputs if i.type == "RGBA"]
    L.new(tx.outputs["Color"], cin[0]); L.new(lo.outputs["Color"], cin[1])
    for q in uses:
        L.new([o for o in mx.outputs if o.type == "RGBA"][0], q)


def link(coll, me, mat=None, parent=None):
    ob = me if isinstance(me, bpy.types.Object) else bpy.data.objects.new(me.name, me)
    coll.objects.link(ob)
    if mat:
        ob.data.materials.append(mat)
    if parent:
        ob.parent = parent
    return ob


# ---- disc florets
def bud_mesh(name, rng):
    """A closed floret: a tube that ends in five petal lobes folded shut, seen as a slightly five-sided dome."""
    m, k = 30, 26
    t = np.linspace(0, 1, k)
    prof_z = np.r_[np.linspace(-3.4, -0.35, 9)[:-1], np.sin(np.linspace(-0.3, np.pi / 2, k - 8))]
    prof_r = np.r_[np.full(8, 0.72), np.cos(np.linspace(-0.3, np.pi / 2, k - 8))]
    prof_r[:9] = np.linspace(0.6, prof_r[8], 9)
    a = np.arange(m) / m * 2 * np.pi
    seam = np.abs(np.cos(2.5 * a)) ** 0.7                       # five shallow seams that meet at the top
    top = np.clip((prof_z - 0.1) / 0.9, 0, 1)
    rr = prof_r[:, None] * (1 - 0.10 * top[:, None] * (1 - seam[None]))
    zz = prof_z[:, None] - 0.06 * top[:, None] * (1 - seam[None])
    P = np.stack([rr * np.cos(a), rr * np.sin(a), np.broadcast_to(zz, rr.shape)], -1)
    P += rng.normal(0, 0.006, P.shape)
    return tube_mesh(name, P)


def tube_mesh(name, P):
    k, m = P.shape[:2]
    a, b = [q.ravel() for q in np.meshgrid(np.arange(k - 1), np.arange(m), indexing="ij")]
    b1 = (b + 1) % m
    me = bpy.data.meshes.new(name)
    me.from_pydata(P.reshape(-1, 3).tolist(), [], np.stack([a * m + b, a * m + b1, (a + 1) * m + b1, (a + 1) * m + b], 1).tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.update()
    return me


def open_mesh(name, rng):
    """An open floret: a tube, five pointed lobes bent outwards, and the column of anthers with a forked style."""
    verts, faces = [], []

    def grid(P, closed=False):
        o, (a, b) = len(verts), P.shape[:2]
        verts.extend(P.reshape(-1, 3).tolist())
        for i in range(a - 1):
            for j in range(b if closed else b - 1):
                j1 = (j + 1) % b
                faces.append((o + i * b + j, o + i * b + j1, o + (i + 1) * b + j1, o + (i + 1) * b + j))
    m = 25
    a = np.arange(m) / m * 2 * np.pi
    z = np.linspace(-3.6, 0, 8)
    r = np.interp(z, [-3.6, -1.6, 0], [0.42, 0.5, 0.86])
    grid(np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(z[:, None], m, 1)], -1), True)
    for k in range(5):
        c = (k + 0.5) / 5 * 2 * np.pi
        bend, long = rng.uniform(0.6, 1.4), rng.uniform(1.0, 1.4)
        s, w = np.linspace(0, 1, 8), np.linspace(-1, 1, 5)
        ang = np.linspace(0.25, 0.25 + bend, 8)                 # leaning out more and more
        out = 0.86 + np.r_[0, np.cumsum(np.sin(ang[1:]))] * long / 7
        up = np.r_[0, np.cumsum(np.cos(ang[1:]))] * long / 7
        half = 0.56 * (1 - s**1.6) ** 0.9 + 0.02
        P = np.stack([out[:, None] * np.cos(c) - half[:, None] * w * np.sin(c), out[:, None] * np.sin(c) + half[:, None] * w * np.cos(c),
                      up[:, None] + 0.12 * (w**2) * (1 - s[:, None])], -1)
        grid(P)
    top = rng.uniform(1.0, 1.9)
    z = np.array([-0.6, 0.2, top * 0.7, top, top + 0.12])
    r = np.array([0.2, 0.26, 0.3, 0.24, 0.02])
    a = np.arange(9) / 9 * 2 * np.pi
    grid(np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(z[:, None], 9, 1)], -1), True)
    if rng.random() < 0.5:
        for sgn in (-1, 1):                                     # the two arms of the style
            s = np.linspace(0, 1, 7)
            cx, cz = sgn * 0.55 * np.sin(s * 1.9), top + 0.6 * s - 0.35 * s**2
            b = np.arange(6) / 6 * 2 * np.pi
            rr = 0.1 * (1 - 0.4 * s)
            grid(np.stack([cx[:, None] + rr[:, None] * np.cos(b), rr[:, None] * np.sin(b), cz[:, None] + 0 * b], -1), True)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    me.update()
    return me


TINT = (1.0, 0.62, 0.1)                         # what a petal does to light that passes through it
FLORET = ((0.86, 0.42, 0.006), (0.90, 0.58, 0.008))


def disc_florets(coll, fr, rng, colors=None):
    d = np.load(os.path.join(HERE, "fit/disc.npz"))
    fl = d["florets"]
    top = fr(fl[:, :2], fl[:, 4])
    foot = np.array([0, 0, top[:, 2].mean() - 7.0])             # florets fan out from a point well below
    unit = fr.mm / fr.f * 0.9                                   # mm per pixel up there
    mats = [leafy("Bud", (1, 1, 1), 0.45, 0.6, 0.15, trans_tint=(1, 0.65, 0.2), bump=0.06, bump_scale=9, per_object=True),
            leafy("Open floret", (1, 1, 1), 0.60, 0.6, 0.15, trans_tint=(1, 0.75, 0.25), per_object=True)]
    buds = [bud_mesh(f"Bud shape {i}", rng) for i in range(4)]
    opens = [open_mesh(f"Open floret shape {i}", rng) for i in range(9)]
    for group, m in ((buds, mats[0]), (opens, mats[1])):
        for me in group:
            me.materials.append(m)
    for i, (x, y, kind, size, h) in enumerate(fl):
        me = (buds if kind == 0 else opens)[rng.integers(4 if kind == 0 else 9)]
        ob = bpy.data.objects.new(f"{'Bud' if kind == 0 else 'Open floret'} {i + 1:03d}", me)
        r = size * unit * (1 if kind == 0 else rng.uniform(0.85, 1.1))
        out = Vector(top[i] - foot).normalized()
        lean = 0.75 if kind == 0 else 1.0
        out = (Vector((0, 0, 1)).lerp(out, lean) + Vector(rng.normal(0, 0.03 if kind == 0 else 0.10, 3))).normalized()
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = out.to_track_quat("Z", "Y") @ Vector((0, 0, 1)).rotation_difference(Vector((0, 0, 1)))
        ob.rotation_quaternion = ob.rotation_quaternion @ Matrix.Rotation(rng.uniform(0, 6.28), 3, "Z").to_quaternion()
        ob.scale = (r, r, r * (1.0 if kind == 0 else 1.05))
        ob.location = Vector(top[i]) - out * r * (0.95 if kind == 0 else 1.1)
        coll.objects.link(ob)
        ob.color = (*(colors[i] if colors is not None else FLORET[int(kind)]), 1)
    return top


# ---- never photographed: cup of joined bracts, stem. Built after the photographs in reference/
BRACTS = 13


def toned(name, trans, rough, spec, bump, scale):
    """Leafy material that takes its colour from the mesh (attribute "Tone")."""
    m = leafy(name, (0.4, 0.48, 0.16), trans, rough, spec, trans_tint=(0.95, 1.0, 0.35), bump=bump, bump_scale=scale)
    N, L = m.node_tree.nodes, m.node_tree.links
    at = N.new("ShaderNodeAttribute")
    at.attribute_name = "Tone"
    L.new(at.outputs["Color"], N["Principled BSDF"].inputs["Base Color"])
    tr = next(n for n in N if n.type == "BSDF_TRANSLUCENT")
    L.new(at.outputs["Color"], tr.inputs["Color"])
    return m


def tone(me, c):
    at = me.color_attributes.new("Tone", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.concatenate([np.clip(c, 0, 1).reshape(-1, 3), np.ones((c.size // 3, 1))], 1).ravel().astype(np.float32))
    return me


def blend(a, b, k):
    return np.asarray(a) * (1 - k[..., None]) + np.asarray(b) * k[..., None]


def cloud(rng, shape, cell):
    """Soft random field, about -1 to 1."""
    from scipy.ndimage import gaussian_filter
    q = gaussian_filter(rng.normal(size=shape), cell)
    return q / (2 * q.std() + 1e-9)


def underside(coll, z_ray, rng):
    skin = toned("Bract", 0.22, 0.62, 0.22, 0.35, 14)
    bark = toned("Stem", 0.10, 0.58, 0.25, 0.35, 12)
    a = np.arange(48) / 48 * 2 * np.pi
    rt = np.linspace(1, 0.002, 12)                              # what shows between the florets: more floret
    top = np.stack([5.4 * rt[:, None] * np.cos(a), 5.4 * rt[:, None] * np.sin(a), np.repeat((z_ray - 0.1 + 0.9 * np.sqrt(1 - rt**2))[:, None], 48, 1)], -1)
    link(coll, tube_mesh("Receptacle top (assumed)", top), leafy("Under the florets", (0.80, 0.40, 0.01), 0.3, 0.6, 0.1))
    zf = np.linspace(0, 1, 14)                                  # the inside of the cup, closed so that no light leaks through
    r, z = np.interp(zf, [0, 0.35, 1], [1.3, 3.8, 4.9]), np.interp(zf, [0, 0.35, 1], [-4.7, -3.7, -1.7]) + z_ray
    inner = tube_mesh("Receptacle (assumed)", np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(z[:, None], 48, 1)], -1))
    link(coll, tone(inner, np.tile([0.36, 0.42, 0.12], (14 * 48, 1))), skin)

    # Bracts: joined for the lower two thirds, free pointed tips. s runs from the stem to the tip, w across.
    ns, nw = 72, 27
    s, w = np.linspace(0, 1, ns), np.linspace(-1, 1, nw)
    knots = [0, 0.05, 0.13, 0.27, 0.42, 0.58, 0.74, 0.88, 1]
    from scipy.interpolate import PchipInterpolator
    R0, Z0 = PchipInterpolator(knots, [1.18, 1.75, 2.75, 4.05, 4.85, 5.25, 5.45, 5.65, 5.95]), PchipInterpolator(knots, [-5.25, -5.22, -5.0, -4.3, -3.35, -2.45, -1.75, -1.25, -0.85])
    dn = np.stack([np.gradient(Z0(s), s), -np.gradient(R0(s), s)], 1)
    dn /= np.linalg.norm(dn, axis=1, keepdims=True)             # outward normal of the profile (radius, height)
    down = []
    for k in range(BRACTS):
        c = (k + 0.5) / BRACTS * 2 * np.pi
        free = np.clip((s - 0.60) / 0.40, 0, 1)
        long, flare, twist = rng.uniform(-0.45, 0.25), rng.uniform(-0.15, 0.55), rng.normal(0, 0.05)
        full = np.pi / BRACTS
        half = full * np.where(free > 0, (1 - free ** rng.uniform(1.15, 1.5)) * 0.99 + 0.012, 1.0)
        th = c + half[:, None] * w + (twist * free**2)[:, None]
        rr, zz = R0(s) + flare * free**2, z_ray + Z0(s) + (long + 0.1 * flare) * free
        rib = np.exp(-(w / 0.17) ** 2) * np.interp(s, [0, 0.1, 0.35, 0.8, 1], [0, 0.10, 0.20, 0.13, 0.02])[:, None]
        side = sum(np.exp(-((np.abs(w) - q) / 0.07) ** 2) for q in (0.42, 0.68)) * np.interp(s, [0.1, 0.3, 0.8, 1], [0, 0.035, 0.03, 0])[:, None]
        belly = 0.09 * (1 - w**2) * np.interp(s, [0, 0.2, 0.6, 1], [0.1, 1, 1, 0.2])[:, None]
        seam = -0.08 * np.exp(-((1 - np.abs(w)) / 0.09) ** 2) * np.interp(s, [0, 0.1, 0.6, 0.66], [0.2, 1, 1, 0])[:, None]
        wave = 0.05 * cloud(rng, (ns, nw), 5) * np.minimum(1, (1 - np.abs(w)) * 4)
        out = rib + side + belly + seam + wave
        rr2, zz2 = rr[:, None] + out * dn[:, :1], zz[:, None] + out * dn[:, 1:]
        P = np.stack([rr2 * np.cos(th), rr2 * np.sin(th), zz2], -1)
        # colour: pale yellow-green, paler ribs, darker seams, thin light margins, dark points, a few gland specks
        g = np.tile([0.30, 0.37, 0.065], (ns, nw, 1)) * (1 + 0.12 * cloud(rng, (ns, nw), 3))[..., None] * rng.uniform(0.92, 1.08)
        g = blend(g, [0.47, 0.49, 0.14], np.clip(rib / 0.2, 0, 1) * 0.75)
        g = blend(g, [0.44, 0.49, 0.18], np.clip(side / 0.035, 0, 1) * 0.35)
        g = blend(g, [0.18, 0.25, 0.035], np.clip(-seam / 0.08, 0, 1) * 0.65)
        g = blend(g, [0.50, 0.53, 0.22], np.clip(1 - s / 0.16, 0, 1)[:, None] * np.ones(nw) * 0.6)
        g = blend(g, [0.55, 0.56, 0.30], np.clip((np.abs(w) - 0.80) / 0.2, 0, 1)[None] * (free > 0.05)[:, None] * 0.6)
        g = blend(g, [0.60, 0.62, 0.50], np.clip(0.10 + 0.22 * cloud(rng, (ns, nw), 2), 0, 0.4) * np.interp(s, [0, 0.5, 1], [1, 0.8, 0.4])[:, None])     # white down
        speck = np.zeros((ns, nw))
        for _ in range(rng.integers(3, 9)):
            i, j = rng.integers(ns // 4, ns - 6), rng.integers(3, nw - 3)
            speck[i, j] = rng.uniform(0.4, 0.8)
        g = blend(g, [0.07, 0.06, 0.02], speck)
        g = blend(g, [0.085, 0.05, 0.022], np.clip((s - rng.uniform(0.93, 0.96)) / 0.03, 0, 1)[:, None] * np.ones(nw) * 0.9)
        ob = link(coll, tone(grid_mesh(f"Bract {k + 1:02d} (assumed)", P, out=np.array([np.cos(c), np.sin(c), -0.8])), g), skin)
        sol = ob.modifiers.new("Thickness", "SOLIDIFY")
        sol.thickness, sol.offset = 0.10, -1
        down.append(P[6:-8].reshape(-1, 3))

    # Stem: ribbed, a little bent, widening into the cup. It goes on below the paper, so that the flower can be seen from below.
    n, m = 110, 72
    zf, a = np.linspace(0, 1, n), np.arange(m) / m * 2 * np.pi
    z = z_ray - 5.05 - zf * 30
    r = 0.80 + 0.62 * np.exp(-zf / 0.022) + 0.10 * np.exp(-zf / 0.12)
    phase = 0.5 * np.sin(zf * 3)
    ribs = 0.075 * np.abs(np.cos(3.5 * (a[None] + phase[:, None]))) ** 1.6 + 0.012 * cloud(rng, (n, m), 3)
    P = np.stack([(r[:, None] * (0.95 + ribs)) * np.cos(a) + (1.9 * zf**1.7)[:, None], (r[:, None] * (0.95 + ribs)) * np.sin(a) - (0.8 * zf**2)[:, None], np.repeat(z[:, None], m, 1)], -1)
    g = np.tile([0.23, 0.32, 0.05], (n, m, 1)) * (1 + 0.10 * cloud(rng, (n, m), 4))[..., None]
    g = blend(g, [0.42, 0.48, 0.17], np.clip((ribs - 0.03) / 0.045, 0, 1) * 0.6)
    g = blend(g, [0.50, 0.54, 0.24], np.exp(-zf / 0.03)[:, None] * np.ones(m) * 0.8)
    g = blend(g, [0.58, 0.61, 0.50], np.clip(0.10 + 0.2 * cloud(rng, (n, m), 2), 0, 0.4))
    link(coll, tone(tube_mesh("Stem (assumed)", P[::-1]), g[::-1]), bark)
    down.append(P[4:].reshape(-1, 3) + np.random.default_rng(1).normal(0, 0.02, (P[4:].size // 3, 3)))
    fluff(coll, down, z_ray, rng)


def fluff(coll, places, z_ray, rng, per_part=520):
    """The short white hairs of E. pectinatus on cup and stem."""
    cu = bpy.data.curves.new("Down (assumed)", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", 0.007, 0
    for q in places:
        own = q.mean(0) if q is places[-1] else np.array([0, 0, z_ray - 1.5])
        for p in q[rng.integers(0, len(q), per_part * (4 if q is places[-1] else 1))]:
            o = p - (np.array([p[0] * 0 + 1.9 * np.clip((z_ray - 5.05 - p[2]) / 30, 0, 1) ** 1.7, 0, p[2]]) if q is places[-1] else own)
            o = o / np.linalg.norm(o) + rng.normal(0, 0.55, 3)
            o /= np.linalg.norm(o)
            long, sag = rng.uniform(0.12, 0.42), rng.normal(0, 0.10, 3)
            sp = cu.splines.new("POLY")
            sp.points.add(2)
            for i, k in enumerate((0, 0.5, 1)):
                x = p + o * long * k + sag * k**2
                sp.points[i].co = (*x, 1)
                sp.points[i].radius = 1 - 0.7 * k
    link(coll, bpy.data.objects.new("Down (assumed)", cu), leafy("Down", (0.80, 0.80, 0.72), 0.5, 0.6, 0.3, trans_tint=(1, 1, 0.95)))


# ---- surroundings
def paper_sheet(coll, fr, tex=None):
    half, me = 90.0, bpy.data.meshes.new("Paper")
    if tex is None:
        me.from_pydata([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)], [], [(0, 1, 2, 3)])
    m, N, L = nodes("Paper")
    pr = N["Principled BSDF"]
    pr.inputs["Base Color"].default_value = (0.74, 0.735, 0.725, 1)
    pr.inputs["Roughness"].default_value, pr.inputs["Specular IOR Level"].default_value = 0.85, 0.15
    nz, bp, co = N.new("ShaderNodeTexNoise"), N.new("ShaderNodeBump"), N.new("ShaderNodeTexCoord")
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 2.2, 9
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = 0.22, 0.05
    L.new(co.outputs["Object"], nz.inputs["Vector"]); L.new(nz.outputs[0], bp.inputs["Height"]); L.new(bp.outputs["Normal"], pr.inputs["Normal"])
    return link(coll, me, m)


def tape(coll, fr):
    """The clear block with tape that holds the stem: corners from the photo, thickness assumed."""
    px = np.array([(199, 655), (610, 612), (588, 402), (330, 402), (203, 470)], float)
    P = fr(px, np.zeros(len(px)))
    n = len(P)
    v = np.r_[P, P + [0, 0, 1.2]]
    me = bpy.data.meshes.new("Clear block with tape")
    me.from_pydata(v.tolist(), [], [tuple(range(n, 2 * n)), tuple(range(n))[::-1]] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)])
    me.update()
    import bmesh
    b = bmesh.new(); b.from_mesh(me); bmesh.ops.recalc_face_normals(b, faces=b.faces); b.to_mesh(me); b.free()
    m, N, L = nodes("Tape")
    pr = N["Principled BSDF"]
    pr.inputs["Base Color"].default_value = (0.42, 0.40, 0.34, 1)
    pr.inputs["Roughness"].default_value = 0.35
    nz, bp, co, rp = N.new("ShaderNodeTexNoise"), N.new("ShaderNodeBump"), N.new("ShaderNodeTexCoord"), N.new("ShaderNodeValToRGB")
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 0.5, 6
    rp.color_ramp.elements[0].color, rp.color_ramp.elements[1].color = (0.30, 0.28, 0.22, 1), (0.52, 0.50, 0.44, 1)
    rp.color_ramp.elements[0].position, rp.color_ramp.elements[1].position = 0.35, 0.65
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = 0.3, 0.2
    L.new(co.outputs["Object"], nz.inputs["Vector"]); L.new(nz.outputs[0], bp.inputs["Height"]); L.new(bp.outputs["Normal"], pr.inputs["Normal"])
    L.new(nz.outputs[0], rp.inputs[0]); L.new(rp.outputs[0], pr.inputs["Base Color"])
    ob = link(coll, me, m)
    ob.modifiers.new("Round edges", "BEVEL").width = 0.25
    return ob


def window_edge(coll, fr, line=((0, 800), (260, 1024))):
    """The edge of whatever cut off the sunlight at the lower left. The half-shade in the photo is about 17 mm wide,
    which puts the edge 1.9 m up the sunbeam. `line`: two photo pixels on the middle of the half-shade."""
    a, b = fr(np.array(line, float), np.zeros(2))
    along = (b - a) / np.linalg.norm(b - a)
    up = -fr.sun
    out = np.cross(along, up)
    out /= np.linalg.norm(out)
    if out @ (fr(np.array([(0, 1023.0)]), np.zeros(1))[0] - a) < 0:
        out = -out
    m = a + up * 1900
    P = [m - along * 1400, m + along * 1400, m + along * 1400 + out * 1100, m - along * 1400 + out * 1100]
    me = bpy.data.meshes.new("Edge that cuts the sunlight")
    me.from_pydata([tuple(q) for q in P], [], [(0, 1, 2, 3)])
    ob = link(coll, me, leafy("Edge", (0.05, 0.05, 0.05), 0.0))
    ob.visible_diffuse = ob.visible_glossy = ob.visible_transmission = ob.visible_camera = False
    return ob


LIGHT = dict(sun=7.2, sun_color=(1.0, 0.93, 0.82), sky=0.05, sky_color=(0.75, 0.87, 1.0))


def load_paint():
    f = os.path.join(HERE, "fit/paint.npz")
    return dict(np.load(f)) if os.path.exists(f) else {}


def load_light():
    f = os.path.join(HERE, "fit/light.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def load_relief():
    f = os.path.join(HERE, "fit/relief.npz")
    if not os.path.exists(f):
        return None
    r = np.load(f)
    return {p: (lambda u, v, R=r[p]: bern(R.shape[0], u) @ R @ bern(R.shape[1], v).T) for p in r.files}


def build(light=None, paint=None, relief=None, seed=5):
    paint = paint or {}
    lt = dict(LIGHT, **(light or {}))
    fr = Frame()
    s = np.load(os.path.join(HERE, "fit/shape.npz"))
    rng = np.random.default_rng(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.name = "Yellow flower scan"
    sc.unit_settings.system, sc.unit_settings.scale_length, sc.unit_settings.length_unit = "METRIC", 0.001, "MILLIMETERS"
    G = {}
    for g in ("Petals", "Disc florets", "Assumed parts", "Surroundings"):
        G[g] = bpy.data.collections.new(g)
        sc.collection.children.link(G[g])
    for p in T:
        P, px, u, v = petal_grid(fr, s, p, relief=(relief or {}).get(p))
        P, extra = rooted(P)
        # texture coordinates: across the petal, along the petal
        uu = np.r_[np.full(extra, 0.0), u]
        uv = np.stack(np.broadcast_arrays(v[None], 1 - uu[:, None]), -1)
        im = image_from(f"Petal {p}", paint[p]) if p in paint else None
        mat = leafy(f"Petal {p}", (0.89, 0.66, 0.004), 0.36, 0.55, 0.15, image=im, trans_tint=paint.get("tint", TINT))
        if im:
            two_sided(mat, image_from(f"Petal {p} below (assumed)", (under_petal(np.asarray(paint[p]), np.random.default_rng(int(p))) * 255).round().astype(np.uint8)))
        mat.node_tree.nodes["Principled BSDF"].inputs["Specular Tint"].default_value = (1.0, 0.8, 0.05, 1)   # the phone shows no white sheen
        ob = link(G["Petals"], grid_mesh(f"Petal {p}", P, uv), mat)
    top = disc_florets(G["Disc florets"], fr, rng, paint.get("florets"))
    underside(G["Assumed parts"], fr(np.array([DISC], float), np.array([0.083]))[0, 2], rng)
    paper_sheet(G["Surroundings"], fr)
    tape(G["Surroundings"], fr)
    window_edge(G["Surroundings"], fr)

    li = bpy.data.lights.new("Sun", "SUN")
    li.energy, li.color, li.angle = lt["sun"], lt["sun_color"], math.radians(0.53)
    so = link(G["Surroundings"], bpy.data.objects.new("Sun", li))
    so.rotation_euler = Vector(-fr.sun).to_track_quat("Z", "Y").to_euler()
    so.location = Vector(-fr.sun) * 120
    w = bpy.data.worlds.new("Sky")
    w.use_nodes = True
    b = w.node_tree.nodes["Background"]
    b.inputs[0].default_value, b.inputs[1].default_value = (*lt["sky_color"], 1), lt["sky"]
    sc.world = w

    cam = bpy.data.cameras.new("Phone")
    cam.sensor_fit, cam.sensor_height, cam.sensor_width = "VERTICAL", 24, 18
    cam.lens = fr.f / H * 24
    cam.clip_start, cam.clip_end = 1, 3000
    sc.camera = link(G["Surroundings"], bpy.data.objects.new("Phone", cam))
    sc.camera.matrix_world = fr.camera(REF)
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising = 64, True
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces = 8, 5
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    sc.view_settings.view_transform = "Standard"
    sc.render.use_persistent_data = True
    return sc, fr


def camera_at(sc, fr, i):
    """Put the camera where photo i was taken (their order is that of the file names)."""
    sc.camera.matrix_world = fr.camera(i)


def render(sc, scale=1.0, samples=None, path=None):
    """Render the scene; returns linear RGB [H, W, 3]."""
    path = path or f"/tmp/_yellow_{os.getpid()}.exr"
    sc.render.resolution_percentage = int(round(scale * 100))
    if samples:
        sc.cycles.samples = samples
    s = sc.render.image_settings
    s.file_format, s.color_mode, s.color_depth = "OPEN_EXR", "RGB", "16"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path, check_existing=False)
    w, h = im.size
    a = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, -1)[::-1, :, :3].copy()
    bpy.data.images.remove(im)
    os.remove(path)
    return a


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(HERE, "yellow_flower.blend"))
    p.add_argument("--preview")
    a = p.parse_args()
    sc, fr = build(load_light(), load_paint(), load_relief())
    print("scale: 1 camera height =", round(fr.mm, 1), "mm; sun", np.degrees(np.arcsin(-fr.sun[2])).round(1), "deg up")
    if a.preview:
        from PIL import Image
        Image.fromarray((srgb(render(sc, 1.0, 24)) * 255).astype(np.uint8)).save(a.preview)
    else:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), compress=True)
