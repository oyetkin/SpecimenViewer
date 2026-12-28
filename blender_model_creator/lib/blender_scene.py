"""Build the Blender scene from the fitted surfaces (or from the carved mesh), match its lamps to the
photographs, render the comparison picture and write the .blend and, if asked, the .ply.

    python lib/blender_scene.py WORK_FOLDER output.blend [--ply output.ply]

1 Blender unit = 1 mm. The scene is set up like the scan: camera, lamps and backdrop stand still and the
empty "Turntable" carries the specimen, animated through one turn, one Blender frame per scan frame.
"""
import argparse
import json
import math
import os
import sys
import tempfile
import warnings

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lib import ply                                                          # noqa: E402
from lib.surfaces import ScanView, patch_basis                               # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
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


# roughness, share of light passing through, specular level, fine bump
LOOK = {"petal": (0.42, 0.35, 0.5, 0.0), "sepal": (0.5, 0.25, 0.4, 0.15), "leaf": (0.5, 0.25, 0.4, 0.15),
        "stem": (0.5, 0.1, 0.4, 0.1), "stamen": (0.5, 0.15, 0.4, 0.0), "bud": (0.45, 0.1, 0.4, 0.05),
        "fruit": (0.5, 0.1, 0.4, 0.05), "mount": (0.42, 0.0, 0.5, 0.25), "other": (0.5, 0.0, 0.4, 0.0)}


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
    me["grid"] = [mu, mv, int(periodic)]                        # lets the .ply writer refine the mesh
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
    rough, trans, spec, bump = LOOK.get(kind, LOOK["other"])
    pr.inputs["Roughness"].default_value = rough
    pr.inputs["Specular IOR Level"].default_value = spec
    if bump:
        nz = N.new("ShaderNodeTexNoise")
        co = N.new("ShaderNodeTexCoord")
        nz.inputs["Scale"].default_value = 5.0 if kind == "mount" else 14.0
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
    """Hairs with the length seen in the photographs. They are too thin to fit one by one, so they are
    scattered at random: along the margins of sheets, all over round parts."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth, cu.bevel_resolution = 0.0022 * scale, 1
    for n in parts:
        cp, info = fit[f"{n}/cp"].astype(float), json.loads(str(fit[f"{n}/info"]))
        per, length = info["periodic"], info["hair"]
        count = int(np.clip(40 + 2500 * info["size"][0] * info["size"][1], 60, 700))
        for j in range(count):
            margin = not per and j < 0.65 * count
            v = rng.uniform(0.06, 0.97)
            u = float(rng.integers(0, 2)) if margin else rng.uniform(0.03, 0.97)
            bu, du, su, bv, dv = patch_basis(*cp.shape[:2], [u], [v], per)
            c, cv = np.einsum("j,ijk->ik", bv[0], cp), np.einsum("j,ijk->ik", dv[0], cp)
            p, pu, pv = bu[0, 0] @ c, du[0, 0] @ c, bu[0, 0] @ cv + su[0, 0] @ c
            unit = lambda a: a / (np.linalg.norm(a) + 1e-9)
            nr, tip = unit(np.cross(pu, pv) * info["flip"]), unit(pv)
            d = unit((unit(pu) * (1 if u > 0.5 else -1) if margin else nr) + 0.35 * nr + rng.normal(0, 0.25, 3))
            l = length * rng.uniform(0.6, 1.25)
            s = cu.splines.new("POLY")
            s.points.add(2)
            q = np.array([p, p + d * l * 0.5 + tip * l * 0.12, p + d * l + tip * l * 0.4])
            for i, (pt, r) in enumerate(zip(to_blender(q, scale), (1.0, 0.75, 0.2))):
                s.points[i].co = (*pt, 1)
                s.points[i].radius = r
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


def backdrop(scene, rig, scale, plate, FLOOR):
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


def smooth_mount(cp):
    """The fit overdoes creases it only sees edge-on: smooth them over about 0.03 rig units (many points on
    the small inner rings, few on the outer ones)."""
    m, ph = cp.shape[0], 2 * np.pi * np.arange(cp.shape[0]) / cp.shape[0]
    r = np.hypot(cp[..., 0], cp[..., 2]).mean(0)
    ring = np.stack([np.cos(ph)[:, None] * r, np.zeros_like(cp[..., 1]), np.sin(ph)[:, None] * r], -1)
    off = cp - ring
    lag = np.minimum(np.arange(m), m - np.arange(m))
    for j in range(len(r)):
        wt = np.exp(-0.5 * (lag * 2 * np.pi * max(r[j], 0.004) / m / 0.03) ** 2)
        off[:, j] = np.fft.ifft(np.fft.fft(off[:, j], axis=0) * np.fft.fft(wt / wt.sum())[:, None], axis=0).real
    off[:, 1:-1] = 0.5 * off[:, 1:-1] + 0.25 * (off[:, 2:] + off[:, :-2])
    return ring + off


def carved_mesh(scene, hull, scale, parent, collection):
    me = bpy.data.meshes.new("Specimen")
    me.from_pydata(to_blender(hull["V"], scale).tolist(), [], hull["F"].tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(hull["F"]), bool))
    at = me.color_attributes.new("Photographed colour", "BYTE_COLOR", "POINT")
    rgb = np.concatenate([hull["C"] / 255.0, np.ones((len(hull["C"]), 1))], 1).astype(np.float32)
    at.data.foreach_set("color_srgb", rgb.ravel())
    me.update()
    m = bpy.data.materials.new("Photographed colour")
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    a = N.new("ShaderNodeAttribute")
    a.attribute_name = "Photographed colour"
    em = N.new("ShaderNodeEmission")                        # the colours already contain the light of the scan
    L.new(a.outputs["Color"], em.inputs["Color"])
    L.new(em.outputs[0], N["Material Output"].inputs["Surface"])
    add(scene, me, parent, m, collection)


def build(work, gains=None):
    """gains: lamp powers and paint corrections found by match_lamps."""
    scan = np.load(os.path.join(work, "scan.npz"))
    about = json.load(open(os.path.join(work, "specimen.json")))
    fitted = os.path.exists(os.path.join(work, "fit.npz"))
    if fitted:
        fit = dict(np.load(os.path.join(work, "fit.npz")))
        fit.update({f"{n}/albedo": t for n, t in np.load(os.path.join(work, "textures.npz")).items()})
        rig = json.loads(str(fit["rig"]))
        names = [str(n) for n in fit["names"]]
        info = {n: json.loads(str(fit[f"{n}/info"])) for n in names}
        ys = np.concatenate([fit[f"{n}/cp"][..., 1].ravel() for n in names if n != "mount"])
        lowest = float(fit["mount/cp"][:, -1, 1].max()) if "mount" in names else float(ys.max())
    else:
        hull = dict(np.load(os.path.join(work, "hull.npz")))
        rig = json.loads(str(hull["rig"]))
        ys = hull["V"][:, 1]
        lowest = float(ys.max())
    scale = float(about["height_mm"] / (ys.max() - ys.min()))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.name = about["title"][:60] or "Specimen"
    sc.unit_settings.system, sc.unit_settings.scale_length, sc.unit_settings.length_unit = "METRIC", 0.001, "MILLIMETERS"
    sc["mm_per_unit"], sc["rig"], sc["identification"] = scale, json.dumps(rig), about["identification"]
    tb = add(sc, bpy.data.objects.new("Turntable", None))
    groups = {}
    for g in ("Specimen", "Mount"):
        groups[g] = bpy.data.collections.new(g)
        sc.collection.children.link(groups[g])
    if fitted:
        for n in names:
            i, cp = info[n], fit[f"{n}/cp"].astype(float)
            if n == "mount":
                cp = smooth_mount(cp)
            # the fit only knows light x paint; match_lamps settles the split, per part and side
            g = np.array((gains or {}).get("paint", {}).get(n, [[1, 1, 1]] * 2)).reshape(2, 3, 1, 1)
            alb = srgb(np.clip(linear(fit[f"{n}/albedo"].astype(np.float32) / 255) * g, 0, 0.9))
            f = lambda s, lo, hi: int(np.clip(round(s * 170), lo, hi))
            dens = (240, 150) if n == "mount" else (f(i["size"][0], 16, 72), f(i["size"][1], 16, 96))
            me = patch_mesh(n.replace("_", " ").capitalize(), cp, i["periodic"], i["flip"], scale, *dens)
            add(sc, me, tb, two_sided_material(me.name, alb, i["kind"]), groups["Mount" if n == "mount" else "Specimen"])
        hairy = [n for n in names if info[n].get("hair", 0) > 0]
        if hairy:
            hc = hairs("Hairs", fit, hairy, scale, np.random.default_rng(1))
            add(sc, hc, tb, simple_material("Hair", (0.93, 0.95, 0.88), 0.3, 0.5), groups["Specimen"])
    else:
        carved_mesh(sc, hull, scale, tb, groups["Specimen"])
    D = 1 / math.tan(math.radians(rig["fov_deg"]) / 2)
    # the table lies under the mount, and under the camera when that looked up from below
    backdrop(sc, rig, scale, scan["plate"], max(1.32, lowest - 0.03, D * math.sin(-math.radians(rig["elev_deg"])) + 0.15))
    lamps(sc, scale)
    cam = bpy.data.cameras.new("Scan camera")
    W, H = rig["size"]
    cam.sensor_fit, cam.sensor_height, cam.sensor_width = "VERTICAL", 24, 24 * W / H
    cam.angle = math.radians(rig["fov_deg"])
    cam.clip_start, cam.clip_end = 0.1 * scale, 200 * scale
    cam.dof.use_dof = fitted
    cam.dof.focus_distance = (D - 0.18) * scale
    cam.dof.aperture_fstop = cam.lens / (0.45 * scale)      # gives about the blur of a macro lens
    sc.camera = add(sc, bpy.data.objects.new("Scan camera", cam))
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising = 48, True
    sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 5, 4
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    sc.view_settings.view_transform = "Standard"
    sc.render.use_persistent_data = True
    if gains:
        set_lights(sc, gains["lamps"])
    step = 360 / rig["per_turn"]
    sc.frame_start, sc.frame_end = 1, rig["frames"]
    for fr, ang in ((1, 0.0), (rig["frames"], -math.radians(step * (rig["frames"] - 1)))):
        tb.rotation_euler = (0, 0, ang)
        tb.keyframe_insert("rotation_euler", index=2, frame=fr)
    ad = tb.animation_data.action
    curves = ad.fcurves if hasattr(ad, "fcurves") else ad.layers[0].strips[0].channelbags[0].fcurves
    for kp in curves[0].keyframe_points:
        kp.interpolation = "LINEAR"
    sc.camera.matrix_world = camera_matrix(rig, 0, scale)
    sc.frame_set(1)
    return sc, rig, scan


def render_array(scene):
    """Render and return linear RGB [H, W, 3]."""
    path = os.path.join(tempfile.gettempdir(), f"_blender_{os.getpid()}.exr")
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
    os.remove(path)
    return a


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def half(a):
    h, w = a.shape[0] // 2, a.shape[1] // 2
    return a[:2 * h, :2 * w].reshape(h, 2, w, 2, -1).mean((1, 3))


def match_lamps(work, angles=8, samples=16):
    """Light adds up linearly, so the scene is rendered once per lamp (all others off) at a few scan angles
    and the strengths are solved by non-negative least squares against the photographs, on the pixels
    covered by the specimen. Bright paint and bright light look alike, so one colour gain per part and side
    is solved in turn with the lamps."""
    from scipy.optimize import nnls
    sc, rig, scan = build(work)
    frames, lit = scan["frames"], scan["lit"]
    sc.cycles.samples = samples
    W, H = rig["size"]
    sc.render.resolution_x, sc.render.resolution_y = W // 2, H // 2
    unit = {n: 20.0 for n in LAMPS} | {"Room light": 1.0}
    names = list(unit)
    cols = {n: [] for n in [None] + names}
    target, weight, labels = [], [], []
    sv = ScanView(dict(np.load(os.path.join(work, "fit.npz"))))
    ok = half(lit.astype(np.float32))[..., 0] > 0.99
    for i in range(angles):
        k = round(i * rig["per_turn"] / angles) % rig["frames"]
        pose(sc, k * 360 / rig["per_turn"])
        for n in cols:
            set_lights(sc, {n: unit[n]} if n else {})
            cols[n].append(render_array(sc))
        lab = sv.buffers(k)[1]
        cover = sum((np.roll(lab, d, (0, 1)) == lab) for d in ((0, 2), (2, 0), (0, -2), (-2, 0))) == 4
        lab = np.where(cover, lab, -1)[:H // 2 * 2:2, :W // 2 * 2:2]          # leave out the borders between parts
        labels.append(lab)
        target.append(half(linear(frames[k].astype(np.float32) / 255)))
        weight.append((lab >= 0) & ok)
    w = np.stack(weight)
    t, base, kind = np.stack(target)[w], np.stack(cols[None])[w], np.stack(labels)[w]
    ids = [i for i in np.unique(kind) if (kind == i).sum() > 150]
    g = 1 / (t + 0.04)                                          # roughly equal weight in perceived brightness
    L = np.stack([np.stack(cols[n])[w] - base for n in names])
    paint = np.ones((2 * len(sv.names), 3))
    ref = 2 * sv.names.index("mount") if "mount" in sv.names and 2 * sv.names.index("mount") in ids \
        else max(ids, key=lambda i: (kind == i).sum())
    for _ in range(30):
        q = paint[kind]
        x, _ = nnls(np.stack([(l * q * g).ravel() for l in L], 1), ((t - base * q) * g).ravel())
        lit_ = base + np.tensordot(x, L, 1)
        for i in ids:
            m = kind == i
            paint[i] = np.clip(t[m].mean(0) / np.maximum(lit_[m].mean(0), 1e-4), 0.3, 6)
        paint /= paint[ref].mean()                              # the reference keeps its paint; the lamps take the rest
    for i in range(len(paint)):                                 # sides hardly seen borrow from the other side or their kind
        if i not in ids:
            k = sv.info[sv.names[i // 2]]["kind"]
            same = [j for j in ids if sv.info[sv.names[j // 2]]["kind"] == k] or [j for j in ids if j // 2 != ref // 2] or [ref]
            paint[i] = np.median(paint[same], 0)
    # least squares runs dark where shapes do not line up exactly: match the average brightness instead
    up = max((float(f) for f in np.linspace(0.8, 2.0, 61)),
             key=lambda f: -abs((srgb((base + f * (lit_ - base)) * paint[kind]) - srgb(t)).mean()))
    err = np.sqrt(((srgb((base + up * (lit_ - base)) * paint[kind]) - srgb(t)) ** 2).mean())
    gains = {"lamps": {n: float(v * up * unit[n]) for n, v in zip(names, x)},
             "paint": {n: paint[2 * i:2 * i + 2].tolist() for i, n in enumerate(sv.names)}}
    print("  lamps in use: " + ", ".join(n for n, v in gains["lamps"].items() if v > 0.01) + f"; error on the specimen {err:.3f} (0 to 1 scale)")
    json.dump(gains, open(os.path.join(work, "lights.json"), "w"), indent=1)
    return gains


def compare(sc, rig, scan, path, n=6):
    """Photographs above, renders below, from the same camera at the same angles."""
    from PIL import Image
    rows = []
    err = []
    for i in range(n):
        k = round(i * rig["per_turn"] / n) % rig["frames"]
        pose(sc, k * 360 / rig["per_turn"])
        r = srgb(render_array(sc))
        p = scan["frames"][k] / 255.0
        err.append(-10 * np.log10(((r - p)[scan["lit"]] ** 2).mean()))
        rows.append(np.concatenate([p, r * scan["eye"][..., None]], 0))
    Image.fromarray((np.concatenate(rows, 1) * 255 + 0.5).astype(np.uint8)).save(path, quality=92)
    print(f"  renders against photographs: {np.mean(err):.1f} dB; wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work")
    p.add_argument("out")
    p.add_argument("--ply")
    a = p.parse_args()
    gains = match_lamps(a.work) if os.path.exists(os.path.join(a.work, "fit.npz")) else None
    sc, rig, scan = build(a.work, gains)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=a.out, compress=True)
    print(f"  wrote {a.out}")
    if a.ply:
        ply.export(a.ply)
    compare(sc, rig, scan, os.path.splitext(a.out)[0] + "_compare.jpg")


if __name__ == "__main__":
    main()
