"""Build the Blender scene of the purple flower from the fitted surfaces.

    pip install bpy            # Blender 5.x as a Python module (or: blender -b -P build_scene.py --)
    python build_scene.py --fit fit/purple_flower.npz --out purple_flower.blend

The scene is in millimetres (1 Blender unit = 1 mm, flower 3 mm tall) and is set up like the scan:
the camera, lamps and backdrop stand still and the empty "Turntable" carries the flower and the
putty. pose(scene, theta, elev) puts it at a scan angle, with the camera raised by elev degrees.
"""
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from surfaces import bspline_basis, patch_basis, tube_cp                     # noqa: E402

FLOOR = 1.32                    # rig units below the axis centre: the table under the putty
WALL = 5.0                      # rig units behind the axis: the backdrop
LAMPS = {                       # direction from the specimen (Blender axes: +x right, +y away, +z up), size
    "Key left": ((-1.0, -0.15, 0.55), 1.2), "Left behind": ((-0.9, 0.8, 0.5), 1.5),
    "Left front": ((-0.8, -0.7, 0.3), 1.0),
    "Front": ((-0.15, -1.0, 0.35), 1.5), "Right": ((1.0, -0.2, 0.4), 1.5),
    "Right behind": ((0.8, 0.9, 0.5), 1.5), "Top": ((0.0, 0.1, 1.0), 1.5)}


def to_blender(p, s):
    """Rig (x right, y down, z away) -> Blender (x right, y away, z up), in mm."""
    p = np.asarray(p, float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1) * s


def image_from(name, arr, colorspace="sRGB"):
    """arr [H, W, 3] uint8 or float 0..1, first row at the top."""
    a = np.asarray(arr)
    a = a.astype(np.float32) / 255 if a.dtype == np.uint8 else a.astype(np.float32)
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=False)
    im.colorspace_settings.name = colorspace
    im.pixels.foreach_set(np.concatenate([a[::-1], np.ones((h, w, 1), np.float32)], 2).ravel())
    im.update()
    im.pack()
    return im


def patch_mesh(name, cp, periodic, flip, scale, mu, mv):
    nu, nv = cp.shape[:2]
    us = np.arange(mu) / mu if periodic else np.linspace(0, 1, mu)
    vs = np.linspace(0, 1, mv)
    bu, _, _, bv, _ = patch_basis(nu, nv, us, vs, periodic)
    P = np.einsum("abi,bj,ijk->abk", bu, bv, cp)
    nq = mu if periodic else mu - 1
    a, b = np.meshgrid(np.arange(nq), np.arange(mv - 1), indexing="ij")
    a, b = a.ravel(), b.ravel()
    a1 = (a + 1) % mu
    quads = np.stack([a * mv + b, a1 * mv + b, a1 * mv + b + 1, a * mv + b + 1], 1)
    u0, u1 = us[a], np.where(a + 1 < mu, us[np.minimum(a + 1, mu - 1)], 1.0)
    uv = np.stack([np.stack([vs[b], u0], 1), np.stack([vs[b], u1], 1), np.stack([vs[b + 1], u1], 1),
                   np.stack([vs[b + 1], u0], 1)], 1)
    # du x dv keeps its sign under to_blender (a proper rotation): flip < 0 turns the outer side out
    if flip < 0:
        quads, uv = quads[:, ::-1], uv[:, ::-1]
    me = bpy.data.meshes.new(name)
    me.from_pydata(to_blender(P, scale).reshape(-1, 3).tolist(), [], quads.tolist())
    lay = me.uv_layers.new(name="UVMap")
    lay.data.foreach_set("uv", uv.reshape(-1).astype(np.float32))
    me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    me.update()
    return me


def two_sided_material(name, albedo, kind):
    """Principled + translucent, with separate outer and inner albedo maps (Geometry > Backfacing)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    pr = N.new("ShaderNodeBsdfPrincipled")
    geo = N.new("ShaderNodeNewGeometry")
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    L.new(geo.outputs["Backfacing"], mix.inputs["Factor"])
    for side, sock in ((0, "A"), (1, "B")):
        t = N.new("ShaderNodeTexImage")
        # texture rows = u, columns = v; UV x = v, y = u from the bottom row, so flip rows
        t.image = image_from(f"{name}_{'outer' if side == 0 else 'inner'}", albedo[side].transpose(1, 2, 0)[::-1])
        t.extension = "EXTEND"
        t.interpolation = "Cubic"
        L.new(t.outputs["Color"], [i for i in mix.inputs if i.identifier == f"{sock}_Color"][0])
    col = [o for o in mix.outputs if o.identifier == "Result_Color"][0]
    L.new(col, pr.inputs["Base Color"])
    rough, trans, spec, bump = {"petal": (0.42, 0.35, 0.5, 0.0), "sepal": (0.5, 0.25, 0.4, 0.15),
                                "putty": (0.42, 0.0, 0.5, 0.25), "tube": (0.45, 0.4, 0.4, 0.0),
                                "stamen": (0.5, 0.25, 0.4, 0.0), "stem": (0.5, 0.2, 0.4, 0.1)}[kind]
    pr.inputs["Roughness"].default_value = rough
    pr.inputs["Specular IOR Level"].default_value = spec
    if bump:
        nz = N.new("ShaderNodeTexNoise")
        co = N.new("ShaderNodeTexCoord")
        nz.inputs["Scale"].default_value = {"sepal": 14.0, "putty": 5.0, "stem": 14.0}[kind]
        nz.inputs["Detail"].default_value = 6
        bp = N.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.05
        L.new(co.outputs["Object"], nz.inputs["Vector"])
        L.new(nz.outputs[0], bp.inputs["Height"])
        L.new(bp.outputs["Normal"], pr.inputs["Normal"])
    if trans:
        tr = N.new("ShaderNodeBsdfTranslucent")
        L.new(col, tr.inputs["Color"])
        ms = N.new("ShaderNodeMixShader")
        ms.inputs[0].default_value = trans
        L.new(pr.outputs[0], ms.inputs[1])
        L.new(tr.outputs[0], ms.inputs[2])
        L.new(ms.outputs[0], out.inputs["Surface"])
    else:
        L.new(pr.outputs[0], out.inputs["Surface"])
    return m


def simple_material(name, rgb, rough=0.5, trans=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    pr = N["Principled BSDF"]
    pr.inputs["Base Color"].default_value = (*rgb, 1)
    pr.inputs["Roughness"].default_value = rough
    if trans:
        tr, ms = N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
        tr.inputs["Color"].default_value = (*rgb, 1)
        ms.inputs[0].default_value = trans
        L.new(pr.outputs[0], ms.inputs[1])
        L.new(tr.outputs[0], ms.inputs[2])
        L.new(ms.outputs[0], N["Material Output"].inputs["Surface"])
    return m


def add(scene, me, parent=None, mat=None, collection=None):
    ob = me if isinstance(me, bpy.types.Object) else bpy.data.objects.new(me.name, me)
    (collection or scene.collection).objects.link(ob)
    if parent:
        ob.parent = parent
    if mat:
        ob.data.materials.append(mat)
    return ob


def hairs(name, fit, parts, scale, rng):
    """Short white hairs on the sepal margins and blades and on the stem (visible in the photos,
    too thin to fit, so they are scattered at random)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.0035
    cu.bevel_resolution = 1

    def hair(p, d, bend, length):
        q = [p, p + d * length * 0.5 + bend * length * 0.12, p + d * length + bend * length * 0.4]
        s = cu.splines.new("POLY")
        s.points.add(2)
        for i, (pt, r) in enumerate(zip(to_blender(np.array(q), scale), (1.0, 0.75, 0.2))):
            s.points[i].co = (*pt, 1)
            s.points[i].radius = r

    for n in parts:
        cp = fit[f"{n}/cp"]
        info = json.loads(str(fit[f"{n}/info"]))
        per = info["periodic"]
        nu, nv = cp.shape[:2]
        for j in range(170 if not per else 90):
            v = rng.uniform(0.12, 0.99) if not per else rng.uniform(0.55, 0.95)
            margin = not per and j < 110
            u = float(rng.integers(0, 2)) if margin else rng.uniform(0.03, 0.97)
            bu, du, su, bv, dv = patch_basis(nu, nv, [u], [v], per)
            c, cv = np.einsum("j,ijk->ik", bv[0], cp), np.einsum("j,ijk->ik", dv[0], cp)
            p, pu, pv = bu[0, 0] @ c, du[0, 0] @ c, bu[0, 0] @ cv + su[0, 0] @ c
            nr = np.cross(pu, pv) * info["flip"]
            nr /= np.linalg.norm(nr) + 1e-9
            tip = pv / (np.linalg.norm(pv) + 1e-9)
            d = (pu / (np.linalg.norm(pu) + 1e-9) * (1 if u > 0.5 else -1)) if margin else nr
            d = d + 0.35 * nr + rng.normal(0, 0.25, 3)
            hair(p, d / np.linalg.norm(d), tip, rng.uniform(0.016, 0.034))
    return cu


def camera_matrix(rig, elev_extra, scale):
    a, e = math.radians(rig["tilt_deg"]), math.radians(rig["elev_deg"] + elev_extra)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    R = Rz @ Rx
    D = 1 / math.tan(math.radians(rig["fov_deg"]) / 2)
    c = -R.T @ np.array([rig["axis_x"], 0, D])
    M = np.eye(4)
    for i, ax in enumerate((R[0], -R[1], -R[2])):
        M[:3, i] = to_blender(ax, 1.0)
    M[:3, 3] = to_blender(c, scale)
    return Matrix(M.tolist())


def pose(scene, theta_deg, elev_deg=0.0):
    rig = json.loads(scene["rig"])
    tb = bpy.data.objects["Turntable"]
    tb.animation_data_clear()                                   # keyframes would override the angle
    tb.rotation_euler = (0, 0, -math.radians(theta_deg))
    scene.camera.matrix_world = camera_matrix(rig, elev_deg, scene["mm_per_unit"])


def smooth_plate(path, degree=4):
    """The empty backdrop as a low-order polynomial: removes the leftovers of the flower."""
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB").resize((105, 140), Image.BOX), np.float32) / 255
    h, w = a.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    x, y = x / (w - 1) * 2 - 1, y / (h - 1) * 2 - 1
    A = np.stack([x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)], -1).reshape(h * w, -1)
    out = np.zeros_like(a)
    for c in range(3):
        W = np.ones(h * w)
        for _ in range(8):
            k = np.linalg.lstsq(A * W[:, None], a[..., c].ravel() * W, rcond=None)[0]
            r = np.abs(A @ k - a[..., c].ravel())
            W = 1 / np.sqrt(np.maximum(r, 0.01))
        out[..., c] = (A @ k).reshape(h, w)
    return np.clip(out, 0, 1)


def backdrop(scene, rig, scale, plate):
    """Curved sheet: glowing wall (the photographed backdrop) running into a pale matt table."""
    R, half = 1.6, 9.0
    prof = [(WALL, -9.0 + i * (FLOOR - R + 9.0) / 24) for i in range(25)]
    prof += [(WALL - R + R * math.cos(t), FLOOR - R + R * math.sin(t)) for t in np.linspace(0, math.pi / 2, 25)[1:]]
    prof += [(z, FLOOR) for z in np.linspace(WALL - R, -14, 30)[1:]]
    prof = np.array(prof)
    xs = np.linspace(-half, half, 41)
    P = np.stack([np.stack([np.full(len(prof), x), prof[:, 1], prof[:, 0]], 1) for x in xs])
    nx, ny = P.shape[:2]
    a, b = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    a, b = a.ravel(), b.ravel()
    quads = np.stack([a * ny + b, (a + 1) * ny + b, (a + 1) * ny + b + 1, a * ny + b + 1], 1)
    me = bpy.data.meshes.new("Backdrop and table")
    me.from_pydata(to_blender(P, scale).reshape(-1, 3).tolist(), [], quads.tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    # UV = where the scan camera sees each point, so the wall shows the photographed gradient
    M = np.array(camera_matrix(rig, 0, scale).inverted())
    v = to_blender(P, scale).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    f = 1 / math.tan(math.radians(rig["fov_deg"]) / 2)
    d = np.maximum(-v[:, 2], 1e-3)
    W, H = rig["size"]
    uv = np.stack([0.5 + 0.5 * f * v[:, 0] / d * H / W, 0.5 + 0.5 * f * v[:, 1] / d], 1).clip((0.02, 0.15), 0.98)
    lay = me.uv_layers.new(name="Scan camera")
    lay.data.foreach_set("uv", uv[quads.ravel()].ravel().astype(np.float32))
    wall = np.clip((FLOOR - 0.03 - P[..., 1].ravel()) / 0.35, 0, 1)
    at = me.attributes.new("wall", "FLOAT", "POINT")
    at.data.foreach_set("value", (wall * wall * (3 - 2 * wall)).astype(np.float32))
    m = bpy.data.materials.new("Backdrop")
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    pr = N["Principled BSDF"]
    pr.inputs["Base Color"].default_value = (0.75, 0.75, 0.72, 1)
    pr.inputs["Roughness"].default_value = 0.8
    pr.inputs["Emission Color"].default_value = (0.75, 0.75, 0.70, 1)   # the table glows a little, so it
    pr.inputs["Emission Strength"].default_value = 0.25                 # meets the wall without a dark band
    em, tx, atn, ms = (N.new(k) for k in ("ShaderNodeEmission", "ShaderNodeTexImage", "ShaderNodeAttribute",
                                          "ShaderNodeMixShader"))
    tx.image = image_from("backdrop_plate", plate)
    tx.extension = "EXTEND"
    atn.attribute_name = "wall"
    L.new(tx.outputs["Color"], em.inputs["Color"])
    L.new(atn.outputs["Fac"], ms.inputs[0])
    L.new(pr.outputs[0], ms.inputs[1])
    L.new(em.outputs[0], ms.inputs[2])
    L.new(ms.outputs[0], N["Material Output"].inputs["Surface"])
    return add(scene, me, mat=m)


def lamps(scene, scale):
    from mathutils import Vector
    for n, (d, size) in LAMPS.items():
        li = bpy.data.lights.new(n, "AREA")
        li.shape = "DISK"
        li.size = size * scale
        li.energy = 0.0
        ob = add(scene, bpy.data.objects.new(n, li))
        v = Vector(d).normalized()
        ob.location = v * 4.0 * scale
        ob.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
    w = bpy.data.worlds.new("Room light")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    scene.world = w


def set_lights(scene, gains):
    """gains: lamp name -> radiant power in mW; "Room light" -> background strength."""
    for n in LAMPS:
        bpy.data.lights[n].energy = float(gains.get(n, 0.0))
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = float(gains.get("Room light", 0.0))


def aperture_mask(folder, size):
    """Soft-edged eyepiece circle, fitted to the black corners of the scan frames."""
    import glob
    from PIL import Image
    from scipy.optimize import least_squares
    fs = sorted(glob.glob(os.path.join(folder, "Frame*.png")))[::32]
    lum = np.max([np.asarray(Image.open(f).convert("L"), np.float32) for f in fs], 0)
    H, W = lum.shape
    yy, xx = np.mgrid[0:H, 0:W]
    s = slice(None, None, 4)
    t, X, Y = np.minimum(lum / 60, 1)[s, s], xx[s, s], yy[s, s]
    fun = lambda q: (1 / (1 + np.exp((np.hypot(X - q[0], Y - q[1]) - q[2]) / 2.0)) - t).ravel()
    q = min((least_squares(fun, (cx, 0.45 * H, r), loss="soft_l1", diff_step=1e-3)
             for cx in (0.3 * W, 0.4 * W, 0.5 * W) for r in (0.45 * H, 0.52 * H, 0.6 * H)), key=lambda o: o.cost).x
    print(f"eyepiece circle: centre ({q[0]:.0f}, {q[1]:.0f}) radius {q[2]:.0f} px")
    m = 1 / (1 + np.exp((np.hypot(xx - q[0], yy - q[1]) - q[2]) / 1.5))
    return np.repeat(m[..., None], 3, 2).astype(np.float32)


def build(fit_path, plate_path, frames, gains=None):
    """gains: contents of fit/lights.json (lamp powers and paint gains)."""
    fit = dict(np.load(fit_path))
    tex = os.path.join(os.path.dirname(fit_path), "textures.npz")   # sharper paint from bake_textures.py
    if os.path.exists(tex):
        fit.update({f"{n}/albedo": t for n, t in np.load(tex).items()})
    rig = json.loads(str(fit["rig"]))
    names = [str(n) for n in fit["names"]]
    # physical scale: the flower (stem foot to highest petal tip) is 3 mm tall
    top = min(fit[f"{n}/cp"][..., 1].min() for n in names if n.startswith("petal"))
    foot = max(fit[f"{n}/cp"][..., 1].max() for n in names if n.startswith("sepal"))
    scale = float(3.0 / (foot - top))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.name = "Purple flower scan"
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 0.001
    sc.unit_settings.length_unit = "MILLIMETERS"
    sc["mm_per_unit"], sc["rig"] = scale, json.dumps(rig)
    tb = add(sc, bpy.data.objects.new("Turntable", None))
    groups = {}
    for g in ("Flower", "Mount", "Assumed parts"):
        groups[g] = bpy.data.collections.new(g)
        sc.collection.children.link(groups[g])
    for n in names:
        info = json.loads(str(fit[f"{n}/info"]))
        k = info["kind"]
        cp = fit[f"{n}/cp"].astype(float)
        if k == "stamen":                                       # keep the fitted centre line, tidy the outline
            cp = tube_cp(cp.mean(0), [0.02, 0.02, 0.018, 0.015, 0.012] if "filament" in n else
                         [0.012, 0.025, 0.028, 0.025, 0.012], 8)
        if k == "putty":                                        # carry the outermost ring down to the table
            # the fit overdoes creases it only sees edge-on: smooth them over about 0.03 rig units
            # (many points on the small inner rings, few on the outer ones)
            m, ph = cp.shape[0], 2 * np.pi * np.arange(cp.shape[0]) / cp.shape[0]
            r = np.hypot(cp[..., 0], cp[..., 2]).mean(0)
            ring = np.stack([np.cos(ph)[:, None] * r, np.zeros_like(cp[..., 1]), np.sin(ph)[:, None] * r], -1)
            off = cp - ring
            lag = np.minimum(np.arange(m), m - np.arange(m))
            for j in range(len(r)):
                wt = np.exp(-0.5 * (lag * 2 * np.pi * max(r[j], 0.004) / m / 0.03) ** 2)
                off[:, j] = np.fft.ifft(np.fft.fft(off[:, j], axis=0) * np.fft.fft(wt / wt.sum())[:, None], axis=0).real
            off[:, 1:-1] = 0.5 * off[:, 1:-1] + 0.25 * (off[:, 2:] + off[:, :-2])
            cp = ring + off
            alb = fit[f"{n}/albedo"].astype(np.float32)
            bv = bspline_basis(cp.shape[1], (np.arange(alb.shape[-1]) + 0.5) / alb.shape[-1])
            bu = bspline_basis(cp.shape[0], np.arange(alb.shape[-2]) / alb.shape[-2], periodic=True)
            y = np.einsum("ai,bj,ij->ab", bu, bv, cp[..., 1])
            unseen = np.clip((y - 0.85) / 0.12, 0, 1)            # below the frame: no photo, plain colour
            alb = alb * (1 - unseen) + np.median(alb, (2, 3), keepdims=True) * unseen
            last = cp[:, -1:]
            skirt = []
            for g in (0.4, 0.8, 1.0):
                r = last.copy()
                r[..., 1] = last[..., 1] + (np.maximum(FLOOR + 0.02, last[..., 1]) - last[..., 1]) * g
                r[..., [0, 2]] *= 1 + 0.05 * math.sin(g * math.pi) - 0.02 * g
                skirt.append(r)
            n_old = cp.shape[1]
            cp = np.concatenate([cp] + skirt, 1)
            extra = int(round(alb.shape[-1] * 3 / (n_old - 1)))
            alb = np.concatenate([alb, np.repeat(np.median(alb, (2, 3), keepdims=True), alb.shape[2], 2).repeat(extra, 3)], -1)
        else:
            alb = fit[f"{n}/albedo"].astype(np.float32)
        # the fit only knows light x paint; calibrate_lights.py settles the split, per part and side
        g = np.array((gains or {}).get("albedo gain", {}).get(n, [[1, 1, 1]] * 2)).reshape(2, 3, 1, 1)
        if k == "stamen":                                       # a few pixels wide: use the colour seen in frame 77
            alb = 0.25 * alb + 0.75 * 255 * np.array([0.80, 0.80, 0.80] if "filament" in n else
                                                     [0.76, 0.75, 0.58]).reshape(1, 3, 1, 1)
            g = np.ones((1, 3, 1, 1))
        alb = srgb(np.clip(linear(alb / 255) * g, 0, 0.9))
        dens = {"petal": (56, 72), "sepal": (56, 72), "putty": (240, 130), "tube": (64, 48)}.get(k, (24, 40))
        me = patch_mesh(n.replace("_", " ").capitalize(), cp, info["periodic"], info["flip"], scale, *dens)
        add(sc, me, tb, two_sided_material(me.name, alb, k), groups["Mount" if k == "putty" else "Flower"])
    rng = np.random.default_rng(1)
    hc = hairs("Hairs", fit, [n for n in names if n.startswith("sepal") or n == "stem"], scale, rng)
    add(sc, hc, tb, simple_material("Hair", (0.62, 0.68, 0.5), 0.4, 0.5), groups["Flower"])

    # Never photographed (the camera sat below the rim): a plain ovary and style close the throat.
    t = fit["tube/cp"].astype(float).mean(0)
    ax = (t[-1] - t[0]) / np.linalg.norm(t[-1] - t[0])
    from mathutils import Vector
    green = simple_material("Ovary", (0.2, 0.3, 0.07), 0.45, 0.15)
    for name, at, size in (("Ovary (assumed)", 0.55, (0.078, 0.05, 0.085)),
                           ("Receptacle (assumed)", 0.12, (0.085, 0.085, 0.05))):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1)
        ov = bpy.context.object
        ov.name = ov.data.name = name
        for c in ov.users_collection:
            c.objects.unlink(ov)
        ov.parent, ov.rotation_mode = tb, "QUATERNION"
        ov.rotation_quaternion = Vector(to_blender(ax, 1)).to_track_quat("Z", "Y")
        ov.scale = [v * scale for v in size]
        ov.location = to_blender(t[0] + (t[-1] - t[0]) * at, scale)
        ov.data.materials.append(green)
        ov.data.polygons.foreach_set("use_smooth", np.ones(len(ov.data.polygons), bool))
        groups["Assumed parts"].objects.link(ov)
    cu = bpy.data.curves.new("Style (assumed)", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", 0.013 * scale, 4
    sp = cu.splines.new("POLY")
    sp.points.add(3)
    s0 = t[0] + (t[-1] - t[0]) * 0.7
    for i, (h, r) in enumerate(((0, 1), (0.06, 0.8), (0.12, 0.8), (0.15, 1.5))):
        sp.points[i].co = (*to_blender(s0 + ax * h, scale), 1)
        sp.points[i].radius = r
    cu.use_fill_caps = True
    add(sc, cu, tb, simple_material("Style", (0.4, 0.38, 0.55), 0.5, 0.3), groups["Assumed parts"])

    backdrop(sc, rig, scale, smooth_plate(plate_path))
    lamps(sc, scale)
    cam = bpy.data.cameras.new("Microscope camera")
    cam.sensor_fit, cam.sensor_height, cam.sensor_width = "VERTICAL", 24, 18
    cam.angle = math.radians(rig["fov_deg"])
    cam.clip_start, cam.clip_end = 0.5, 1000
    D = 1 / math.tan(math.radians(rig["fov_deg"]) / 2)
    cam.dof.use_dof = True
    cam.dof.focus_distance = (D - 0.18) * scale
    # 0.45 rig units of lens opening gives the blur seen on the far petals
    cam.dof.aperture_fstop = cam.lens / (0.45 * scale) / 1.0
    sc.camera = add(sc, bpy.data.objects.new("Microscope camera", cam))
    sc.render.resolution_x, sc.render.resolution_y = rig["size"]
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 48
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 5, 4
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    sc.view_settings.view_transform = "Standard"
    sc.render.use_persistent_data = True
    image_from("eyepiece_mask", aperture_mask(frames, rig["size"]), "Non-Color").use_fake_user = True
    if gains:
        set_lights(sc, gains)
    # turntable animation: one turn, one Blender frame per scan frame
    step = 360 / rig["per_turn_refined"]
    sc.frame_start, sc.frame_end = 1, rig["frames"]
    tb.rotation_euler = (0, 0, 0)
    tb.keyframe_insert("rotation_euler", index=2, frame=1)
    tb.rotation_euler = (0, 0, -math.radians(step * (rig["frames"] - 1)))
    tb.keyframe_insert("rotation_euler", index=2, frame=rig["frames"])
    ad = tb.animation_data.action
    curves = ad.fcurves if hasattr(ad, "fcurves") else ad.layers[0].strips[0].channelbags[0].fcurves
    for kp in curves[0].keyframe_points:
        kp.interpolation = "LINEAR"
    sc.camera.matrix_world = camera_matrix(rig, 0, scale)
    sc.frame_set(1)
    return sc


def render_array(scene, path="/tmp/_blender_render.exr"):
    """Render and return linear RGB [H, W, 3]."""
    s = scene.render.image_settings
    s.file_format, s.color_mode, s.color_depth = "OPEN_EXR", "RGB", "16"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path, check_existing=False)
    w, h = im.size
    a = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(h, w, -1)[::-1, :, :3].copy()
    bpy.data.images.remove(im)
    return a


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def mask_array(size):
    im = bpy.data.images["eyepiece_mask"]
    a = np.empty(size[0] * size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(size[1], size[0], 4)[::-1, :, :1].copy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", default=os.path.join(HERE, "fit/purple_flower.npz"))
    p.add_argument("--plate", default=os.path.join(HERE, "../sdf_mesh/results/purple_flower/background_plate.png"))
    p.add_argument("--frames", default=os.path.join(HERE, "../examples/360_scan_purple_flower"))
    p.add_argument("--lights", default=os.path.join(HERE, "fit/lights.json"))
    p.add_argument("--out", default=os.path.join(HERE, "purple_flower.blend"))
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    gains = json.load(open(a.lights)) if os.path.exists(a.lights) else {"Key left": 20, "Room light": 0.5}
    build(a.fit, a.plate, a.frames, gains)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), compress=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
