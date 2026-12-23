"""Turn purple_flower.blend and the photo-trained splat into the small files app.js draws directly.

    pip install bpy numpy scipy pillow            # Python 3.13
    python tools/bake_model.py                    # writes data/live.json and data/live.bin.gz

Everything is written in rig units (the photograph is 2 units tall; x right, y down, z away), the frame in which
the scan camera is known, so that app.js can put the model exactly where the photographs show it.

* Mesh: the .blend's surfaces with their outer and inner paint. The lamps stand still while the flower turns, so
  Cycles bakes the light that reaches both sides of every vertex at evenly spaced turntable angles; the app
  goes from one to the next as the table turns. The paint is not in the light, it is multiplied in per pixel.
* Wireframe and points: the same lines and the same points that render_layers.py drew for the pictures.
* Splat: the splat trained on the photographs, in fewer bytes per number.
"""
import argparse
import gzip
import json
import math
import os
import sys
import tempfile

import bpy
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
ROOT = os.path.dirname(APP)
sys.path[:0] = [os.path.join(ROOT, "blender_model"), HERE]
import build_scene as B                                         # noqa: E402
import render_layers as L                                       # noqa: E402
import render_model_views as M                                  # noqa: E402
from pack_textures import manifest, ring                        # noqa: E402

ATLAS = 2048                                                    # width of the sheet with all the paint; it may be twice as high


def rig_units(p, scale):
    """Blender millimetres (x right, y away, z up) -> rig units (x right, y down, z away)."""
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) / scale


def local(ob):
    return np.array(ob.matrix_parent_inverse @ ob.matrix_basis)


def bake_light(objects, table, angles, samples, cache, worker):
    """Light arriving at every vertex from outside and inside: [2, angles, vertices, 3], one array per object.
    Each side and angle is kept in the cache folder, so several processes can share the work."""
    os.makedirs(cache, exist_ok=True)
    sc = bpy.context.scene
    sc.cycles.use_light_tree = False                            # two lamps are on: sample both directly
    for o in sc.objects:
        if o.type == "LIGHT" and o.data.energy <= 0:
            o.hide_render = True
    if worker[1] > 1:
        sc.render.threads_mode, sc.render.threads = "FIXED", max(1, os.cpu_count() // worker[1])
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.render.bake.target = "VERTEX_COLORS"
    sc.render.bake.use_pass_color = False
    sc.render.bake.use_pass_direct = sc.render.bake.use_pass_indirect = True
    out = {o.name: np.zeros((2, len(angles), len(o.data.vertices), 3), np.float32) for o in objects}
    for o in objects:
        at = o.data.color_attributes.new("light", "FLOAT_COLOR", "POINT")
        o.data.color_attributes.active_color = at
    for side in (0, 1):
        if side:                                                # turn every surface round, keeping its paint on its side
            for o in objects:
                o.data.flip_normals()
                for m in o.data.materials:
                    for n in m.node_tree.nodes:
                        if n.type == "MIX" and n.data_type == "RGBA":
                            a, b = (next(i for i in n.inputs if i.identifier == k) for k in ("A_Color", "B_Color"))
                            sa, sb = a.links[0].from_socket, b.links[0].from_socket
                            m.node_tree.links.new(sb, a)
                            m.node_tree.links.new(sa, b)
        for j, th in enumerate(angles):
            path = os.path.join(cache, f"{samples}_{len(angles)}_{side}_{j:02d}.npz")
            if os.path.exists(path):
                done = np.load(path)
                for o in objects:
                    out[o.name][side, j] = done[o.name]
                continue
            if j % worker[1] != worker[0]:
                continue
            table.animation_data_clear()
            table.rotation_euler = (0, 0, -np.radians(th))
            bpy.ops.object.select_all(action="DESELECT")
            for o in objects:
                o.select_set(True)
            bpy.context.view_layer.objects.active = objects[0]
            bpy.ops.object.bake(type="DIFFUSE")
            for o in objects:
                a = np.empty(len(o.data.vertices) * 4, np.float32)
                o.data.color_attributes["light"].data.foreach_get("color", a)
                out[o.name][side, j] = a.reshape(-1, 4)[:, :3]
            np.savez(path + ".tmp.npz", **{o.name: out[o.name][side, j] for o in objects})
            os.replace(path + ".tmp.npz", path)
            print(f"light: side {side}, {th:.0f} degrees", flush=True)
    return out


def smooth(a, edges):
    """Half the vertex's own light, half the mean of its neighbours. a: [..., vertices, 3]."""
    n = a.shape[-2]
    total, count = np.zeros_like(a), np.bincount(edges.ravel(), minlength=n)
    for i, j in ((0, 1), (1, 0)):
        order = np.argsort(edges[:, i], kind="stable")
        rows = edges[order, i]
        start = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        total[..., rows[start], :] += np.add.reduceat(a[..., edges[order, j], :], start, axis=-2)
    return 0.5 * a + 0.5 * total / np.maximum(count, 1)[:, None]


def corners(ob):
    """Vertices split where the texture has a seam: (index of the mesh vertex, uv, triangles)."""
    me = ob.data
    me.calc_loop_triangles()
    tri = np.array([t.loops for t in me.loop_triangles])
    vert = np.array([l.vertex_index for l in me.loops])
    if me.uv_layers and bpy.data.images.get(ob.name + "_outer"):
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[0].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
    else:
        uv = np.zeros((len(vert), 2), np.float32)
    key = np.column_stack([vert, np.round(uv * 65535).astype(int)])
    _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return vert[first], uv[first], back.ravel()[tri]


def paint(ob, side):
    im = bpy.data.images.get(f"{ob.name}_{side}")
    if im is None:
        c = ob.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value[:3]
        return np.broadcast_to(B.srgb(np.array(c)), (4, 4, 3))
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(im.size[1], im.size[0], 4)[..., :3]


def atlas(images, pad=4):
    """All paint images on one square sheet, each with a border of its own edge colour."""
    order = sorted(range(len(images)), key=lambda i: -images[i].shape[0])
    sheet, place, x, y, row = np.zeros((2 * ATLAS, ATLAS, 3), np.float32), {}, 0, 0, 0
    for i in order:
        a = np.pad(images[i], ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        h, w = a.shape[:2]
        if x + w > ATLAS:
            x, y, row = 0, y + row, 0
        if y + h > 2 * ATLAS:
            raise SystemExit("paint does not fit on the sheet")
        sheet[y:y + h, x:x + w] = a
        place[i] = (x + pad, y + pad, w - 2 * pad, h - 2 * pad)
        x, row = x + w, max(row, h)
    used = y + row
    return sheet[:used], place


def as_mesh(name):
    """A curve object (the scattered hairs, the style) replaced by its mesh."""
    ob = bpy.data.objects[name]
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    new = bpy.data.objects.new(name + " mesh", me)
    bpy.context.scene.collection.objects.link(new)
    new.parent = ob.parent
    new.matrix_parent_inverse, new.matrix_basis = ob.matrix_parent_inverse.copy(), ob.matrix_basis.copy()
    bpy.data.objects.remove(ob)


def camera(rig, spin):
    """Rotation and shift of the scan camera's view of the flower at a turntable angle (degrees)."""
    a, e, t = (math.radians(v) for v in (rig["tilt_deg"], rig["elev_deg"], spin))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    Ry = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    return Rz @ Rx @ Ry, np.array([rig["axis_x"], 0, 0])


def splat(path):
    """(positions, bytes per splat: 3 log scale, 4 rotation, 4 colour + opacity, 45 view-dependent colour), ranges."""
    raw = open(path, "rb").read()
    head = raw.index(b"end_header\n") + 11
    names = [l.split()[2] for l in raw[:head].decode().splitlines() if l.startswith("property")]
    d = np.frombuffer(raw[head:], np.float32).reshape(-1, len(names))
    col = {n: i for i, n in enumerate(names)}
    alpha = 1 / (1 + np.exp(-d[:, col["opacity"]]))
    d, alpha = d[alpha > 0.02], alpha[alpha > 0.02]
    get = lambda pre, n: d[:, [col[f"{pre}{i}"] for i in range(n)]]
    s = get("scale_", 3).clip(-9, -1)
    q = get("rot_", 4)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    q *= np.where(q[:, :1] < 0, -1, 1)
    dc = 0.5 + 0.28209479 * get("f_dc_", 3)
    sh = get("f_rest_", 45)
    top = float(np.percentile(np.abs(sh), 99.95))
    b = np.concatenate([(s + 9) / 8 * 255, q * 127 + 128, (dc + 0.5) / 2 * 255, alpha[:, None] * 255,
                        (sh / top).clip(-1, 1) * 127 + 128], 1)
    return d[:, :3].copy(), np.round(b).clip(0, 255).astype(np.uint8), top


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blend", default=os.path.join(ROOT, "blender_model/purple_flower.blend"))
    p.add_argument("--splat", default=os.path.join(ROOT, "experiments/gaussian_splatting/purple_flower"))
    p.add_argument("--angles", type=int, default=24)
    p.add_argument("--samples", type=int, default=16, help="per corner of a face; a vertex averages four to six corners")
    p.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "flower_light"))
    p.add_argument("--worker", default="0/1", help="i/n: bake only every nth angle into the cache, then stop; run without it to finish")
    a = p.parse_args()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    sc = bpy.context.scene
    rig, scale = json.loads(sc["rig"]), sc["mm_per_unit"]
    W, H = rig["size"]
    step = 360 / rig["per_turn_refined"]
    blob, table = [], {}

    def put(name, array):
        data = np.ascontiguousarray(array)
        at = sum(len(b) for b in blob)
        table[name] = dict(at=at, type=data.dtype.name, shape=list(data.shape))
        raw = data.tobytes()
        blob.append(raw + bytes(-len(raw) % 4))

    # points and lines first: they need the scene as it was saved
    man = manifest()
    with tempfile.TemporaryDirectory() as tmp:
        for e in (0, 30, 60):
            pics = ring(man["layers"][1], e // 5)
            for k in range(0, 256, 30):
                Image.fromarray(pics[255 - k]).save(os.path.join(tmp, f"Frame{e:03d}_{256 - k:03d}.png"))
        P, N, C, part = M.sample(130000, 110000)
        C = L.match_light(sc, P, N, C, part, step, 256, tmp, (W, H), B.mask_array(rig["size"]))
    keep = M.thin(P, part, lambda name: 0.05 if name == "Putty" else 0.028)
    col = C[keep].clip(0, 1) ** 0.6                              # lift and vivid as in render_layers.py
    grey = col.mean(2, keepdims=True)
    col = (grey + (col - grey) * 1.5).clip(0, 1)
    solid = (part[keep] == "Putty")[:, None]
    put("points", rig_units(P[keep], scale).astype(np.float32))
    put("points_normal", np.concatenate([rig_units(N[keep], 1) * 127, solid * 127], 1).round().astype(np.int8))
    put("points_colour", np.concatenate([col * 255, np.full((len(col), 2, 1), 255.0)], 2).round().astype(np.uint8))
    lines, colours = [], []
    for a0, a1, c in edge_list():
        lines.append(np.concatenate([rig_units(a0, scale), rig_units(a1, scale)], 1))
        colours.append(np.broadcast_to(np.array([*c, 1.0]), (len(a0), 4)))
    put("lines", np.concatenate(lines).astype(np.float32))
    put("lines_colour", (np.concatenate(colours) * 255).round().astype(np.uint8))

    as_mesh("Hairs")
    as_mesh("Style (assumed)")
    objects = M.specimen()
    # the putty is a solid lump: nobody sees its inside
    images = [paint(o, "outer" if o.name == "Putty" else s) for o in objects for s in ("outer", "inner")]
    sheet, place = atlas(images)
    turn = bpy.data.objects["Turntable"]
    pos, nor, uv0, uv1, tri, base = [], [], [], [], [], 0
    pick = {}
    for i, o in enumerate(objects):
        v, uv, t = corners(o)
        T = local(o)
        co = np.array([q.co for q in o.data.vertices]) @ T[:3, :3].T + T[:3, 3]
        n = np.array([q.normal for q in o.data.vertices]) @ np.linalg.inv(T[:3, :3])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        pos.append(rig_units(co[v], scale))
        nor.append(rig_units(n[v], 1))
        for out, k in ((uv0, 2 * i), (uv1, 2 * i + 1)):
            x, y, w, h = place[k]
            out.append(np.stack([(x + uv[:, 0] * w) / ATLAS, (y + uv[:, 1] * h) / sheet.shape[0]], 1))
        tri.append(t + base)
        pick[o.name] = v
        base += len(v)
    worker = tuple(map(int, a.worker.split("/")))
    light = bake_light(objects, turn, np.arange(a.angles) * 360 / a.angles, a.samples, a.cache, worker)
    if worker[1] > 1:
        return
    for o in objects:                                           # even out the last grain between neighbouring vertices
        light[o.name] = smooth(light[o.name], np.array([e.vertices for e in o.data.edges]))
        if o.name.startswith("Hairs"):                          # thinner than a pixel: both sides take the brighter light
            light[o.name][:] = light[o.name].max(0)
    light = np.concatenate([light[o.name][:, :, pick[o.name]] for o in objects], 2)      # [2, angles, vertices, 3]
    top = float(light.max())
    print(f"{base:,} vertices, light up to {light.max():.2f} (99.9%: {np.percentile(light, 99.9):.2f})")
    put("position", np.concatenate(pos).astype(np.float32))
    put("normal", np.pad((np.concatenate(nor) * 127).round(), ((0, 0), (0, 1))).astype(np.int8))
    put("uv", (np.concatenate([np.concatenate(uv0), np.concatenate(uv1)], 1) * 65535).round().astype(np.uint16))
    put("triangles", np.concatenate(tri).astype(np.uint32))
    put("light", (np.sqrt((light / top).clip(0, 1)) * 255).round().astype(np.uint8))
    meta = json.load(open(a.splat + ".json"))
    P, b, sh = splat(a.splat + ".ply")
    own, ours = camera(rig, 177), camera({**rig, **meta}, 177)   # both rigs see the flower alike: compare there
    near = cKDTree(np.concatenate(pos)).query(((P @ ours[0].T + ours[1]) - own[1]) @ own[0])[0] < 0.1
    print(f"splats: {near.sum():,} kept, {(~near).sum():,} stray ones away from every surface left out")
    P, b = P[near], b[near]
    put("splat_position", P)
    put("splat", b)
    os.makedirs(os.path.join(APP, "data"), exist_ok=True)
    Image.fromarray((sheet * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(os.path.join(APP, "data", "paint.webp"), quality=92, method=6)
    with open(os.path.join(APP, "data", "live.bin.gz"), "wb") as f:
        f.write(gzip.compress(b"".join(blob), 9, mtime=0))
    wall = B.smooth_plate(os.path.join(ROOT, "sdf_mesh/results/purple_flower/background_plate.png"))
    wall = np.stack([np.asarray(Image.fromarray(wall[..., c]).resize((W, H), Image.BICUBIC)) for c in range(3)], -1)
    wall = wall.clip(0, 1) * B.mask_array(rig["size"])
    Image.fromarray((wall * 255 + 0.5).astype(np.uint8)).save(os.path.join(APP, "data", "backdrop.webp"), quality=90, method=6)
    keys = ("elev_deg", "tilt_deg", "axis_x", "per_turn_refined", "fov_deg")
    with open(os.path.join(APP, "data", "live.json"), "w") as f:
        json.dump(dict(arrays=table, light_top=top, angles=a.angles, rig={k: rig[k] for k in keys},
                       splat_rig={k: meta.get(k, rig[k]) for k in keys}, splat_sh=sh, frames=256), f, indent=1)
    print("live.bin.gz:", os.path.getsize(os.path.join(APP, "data", "live.bin.gz")) / 1e6, "MB")


def edge_list():
    """The edges mesh_lines() draws, as whole segments: start, end, colour, one group per part."""
    for ob in M.specimen():
        me, kind = ob.data, ob.name.split(" ")[0]
        T = local(ob)
        v = np.array([q.co for q in me.vertices]) @ T[:3, :3].T + T[:3, 3]
        e = np.array([q.vertices for q in me.edges])
        if kind in M.GRID:
            row, every = M.GRID[kind]
            r, c, last_r, last_c = e // row, e % row, (len(v) - 1) // row, row - 1
            on_r = (r[:, 0] == r[:, 1]) & ((r[:, 0] % every == 0) | (r[:, 0] == last_r))
            on_c = (c[:, 0] == c[:, 1]) & ((c[:, 0] % every == 0) | (c[:, 0] == last_c) & (kind in ("Petal", "Sepal")))
            e = e[on_r | on_c]
        else:
            d = v - v.mean(0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            lat = np.round(np.arccos(d[:, 2].clip(-1, 1)) / np.pi * 16).astype(int)
            lon = np.round(np.arctan2(d[:, 1], d[:, 0]) / np.pi * 16).astype(int)
            e = e[((lat[e] % 4 == 0).all(1) & (lat[e[:, 0]] == lat[e[:, 1]])) | (lon[e] % 4 == 0).all(1)]
        yield v[e[:, 0]], v[e[:, 1]], M.LINE.get(kind, (0.55, 0.62, 0.35))


if __name__ == "__main__":
    main()
