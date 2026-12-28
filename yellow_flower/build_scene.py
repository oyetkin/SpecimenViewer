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


def grid_mesh(name, P, uv=None, thick=None):
    mu, mv = P.shape[:2]
    a, b = [q.ravel() for q in np.meshgrid(np.arange(mu - 1), np.arange(mv - 1), indexing="ij")]
    quads = np.stack([a * mv + b, a * mv + b + 1, (a + 1) * mv + b + 1, (a + 1) * mv + b], 1)
    q = P.reshape(-1, 3)
    n = np.cross(q[quads[:, 1]] - q[quads[:, 0]], q[quads[:, 3]] - q[quads[:, 0]])
    if n[:, 2].mean() < 0:                                      # upper side out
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


# ---- never photographed: green cup, bracts, stem
def underside(coll, z_ray, rng):
    green = leafy("Bract", (0.13, 0.22, 0.045), 0.18, 0.5, 0.35, trans_tint=(0.9, 1, 0.4), bump=0.25, bump_scale=5)
    pale = leafy("Stem", (0.20, 0.27, 0.08), 0.1, 0.5, 0.35, trans_tint=(0.9, 1, 0.4), bump=0.3, bump_scale=4)
    a = np.arange(48) / 48 * 2 * np.pi
    zs = np.array([-0.2, 0.2, 0.8, 1.8, 3.0, 4.2, 5.0, 5.35]) + z_ray - 5.6
    rs = np.array([1.1, 1.5, 2.2, 3.0, 3.7, 4.1, 4.3, 3.9])
    zf, t = np.linspace(0, 1, 30), np.linspace(0, 1, 8)
    r, z = np.interp(zf, t, rs), np.interp(zf, t, zs)
    ribs = 1 + 0.02 * np.cos(13 * a)
    link(coll, tube_mesh("Receptacle (assumed)", np.stack([r[:, None] * ribs * np.cos(a), r[:, None] * ribs * np.sin(a), np.repeat(z[:, None], 48, 1)], -1)), green)
    rt = np.linspace(1, 0.002, 12)                              # what shows between the florets: more floret
    top = np.stack([5.4 * rt[:, None] * np.cos(a), 5.4 * rt[:, None] * np.sin(a), np.repeat((z_ray - 0.1 + 0.9 * np.sqrt(1 - rt**2))[:, None], 48, 1)], -1)
    link(coll, tube_mesh("Receptacle top (assumed)", top), leafy("Under the florets", (0.80, 0.40, 0.01), 0.3, 0.6, 0.1))
    for k in range(13):                                         # one row of bracts, joined at the foot as in Euryops
        c = (k + rng.uniform(-0.03, 0.03)) / 13 * 2 * np.pi
        s, w = np.linspace(0, 1, 18), np.linspace(-1, 1, 9)
        long = rng.uniform(5.3, 6.1)
        ang = np.interp(s, [0, 0.3, 0.8, 1], [0.95, 0.5, 0.12, 0.35])
        out = 1.6 + np.r_[0, np.cumsum(np.sin(ang[1:]))] * long / 17
        up = z_ray - 5.55 + np.r_[0, np.cumsum(np.cos(ang[1:]))] * long / 17
        half = np.interp(s, [0, 0.25, 0.6, 0.85, 1], [0.42, 0.85, 1.05, 0.62, 0.03])
        o = out[:, None] + 0.12 - 0.16 * w**2
        P = np.stack([o * np.cos(c) - half[:, None] * w * np.sin(c), o * np.sin(c) + half[:, None] * w * np.cos(c), np.repeat(up[:, None], 9, 1)], -1)
        ob = link(coll, grid_mesh(f"Bract {k + 1:02d} (assumed)", P), green)
        ob.modifiers.new("Thickness", "SOLIDIFY").thickness = 0.12
    n = 24
    zf = np.linspace(0, 1, n)
    z = z_ray - 5.4 - zf * (z_ray - 5.4 + 0.3)
    r = 1.15 + 0.25 * np.exp(-zf * 9)
    a = np.arange(28) / 28 * 2 * np.pi
    P = np.stack([r[:, None] * (1 + 0.03 * np.cos(7 * a)) * np.cos(a) + 0.25 * np.sin(zf * 2)[:, None], r[:, None] * (1 + 0.03 * np.cos(7 * a)) * np.sin(a), np.repeat(z[:, None], 28, 1)], -1)
    link(coll, tube_mesh("Stem (assumed)", P[::-1]), pale)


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
