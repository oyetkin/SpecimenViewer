"""The yellow flower for the app: the scene of yellow_flower/ as a live model, and its two sets of pictures.

    pip install bpy numpy scipy pillow opencv-python-headless          # Python 3.13
    python ../yellow_flower/render_views.py --out /tmp/yellow_views    # the pictures of layer 2, about half an hour
    python tools/bake_yellow.py live                                   # yellow/live.json, live.bin.gz, paint.webp
    python tools/bake_yellow.py live --clean                           # yellow/clean/, after relighting/yellow_flower/delight.py
    python tools/bake_yellow.py pictures --basisu path/to/basisu --renders /tmp/yellow_views

The sun stands still with the flower, so Cycles bakes the finished colour of both sides of everything: into a picture
for petals, paper and block, where shadow edges must stay sharp, and per vertex for the small parts.
Units as in bake_model.py: x right, y down, z away, here with the foot of the disc florets at the origin.
"""
import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
ROOT = os.path.dirname(APP)
OUT = os.path.join(APP, "yellow")
SCAN = os.path.join(ROOT, "examples/raster_scan_yellow_flower")
sys.path.insert(0, os.path.join(ROOT, "yellow_flower"))

PIVOT = np.array([0, 0, 9.0])                   # mm: the point the view turns about, at the height of the disc
SHEET = (-52, 47, -50, 62)                      # mm: the part of the paper that is kept, a little more than all photos show
ATLAS = 2048
LINE = {"Petal": (1.0, 0.80, 0.18), "Bud": (1.0, 0.58, 0.12), "Open": (1.0, 0.66, 0.16), "Bract": (0.45, 0.8, 0.35), "Receptacle": (0.4, 0.7, 0.35), "Stem": (0.45, 0.75, 0.4)}


GAIN = [1.75, 1.9, 1.75]                                        # clean model: exposure, so that a petal facing the light is about as bright as its paint


def units(fr):
    """fov of the phone's picture, and app units per millimetre: the mean camera sits as far off as the app's lens."""
    fov = 2 * math.atan(1024 / 2 / fr.f)
    eyes = np.array([np.array(fr.camera(i))[:3, 3] for i in range(len(fr.w))])
    return math.degrees(fov), 1 / math.tan(fov / 2) / np.linalg.norm(eyes - PIVOT, axis=1).mean()


def to_app(p, s=1.0, pivot=PIVOT):
    return (np.asarray(p, float) - pivot) * [1, -1, -1] * s


# ---- live
def coords(ob):
    M = np.array(ob.matrix_basis)
    a = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def set_uv(me, uv):
    """One uv per vertex, into a layer of its own that the baking writes to."""
    lay = me.uv_layers.new(name="Bake")
    v = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", v)
    lay.data.foreach_set("uv", uv[v].ravel().astype(np.float32))
    me.uv_layers.active = lay


def light_below(sc, on, ground):
    """Nothing below the petals was photographed, and under the paper it would be almost black: for these parts the paper is
    taken away and a soft light added from below."""
    import bpy
    from mathutils import Vector
    if on:
        li = bpy.data.lights.new("Below", "SUN")
        li.energy, li.angle, li.color = 1.0 * bpy.data.lights["Sun"].energy, math.radians(80), (1, 1, 1)
        ob = bpy.data.objects.new("Below", li)
        sc.collection.objects.link(ob)
        ob.rotation_euler = Vector((0.45, -0.5, -0.85)).to_track_quat("Z", "Y").to_euler()
    else:
        bpy.data.objects.remove(bpy.data.objects["Below"])
    for o in ground:
        o.hide_render = on


def bake(objects, target, samples, size=None, sides=(0, 1)):
    """Finished colour of the given sides (linear). Pictures [h, w, 3] or one value per vertex: {name: [upper, lower]}."""
    import bpy
    sc = bpy.context.scene
    sc.cycles.samples, sc.cycles.use_denoising = samples, False
    sc.render.bake.target, sc.render.bake.margin = target, 6
    out = {o.name: [] for o in objects}
    for side in sides:
        for o in objects:
            if side:
                o.data.flip_normals()
                for n in o.data.materials[0].node_tree.nodes:
                    if n.name == "Turned":
                        n.outputs[0].default_value = 1
            if target == "VERTEX_COLORS":
                if "light" not in o.data.color_attributes:
                    o.data.color_attributes.new("light", "FLOAT_COLOR", "POINT")
                o.data.color_attributes.active_color = o.data.color_attributes["light"]
            else:
                w, h = size(o)
                im = bpy.data.images.new(f"{o.name} {side}", w, h, float_buffer=True)
                nd = o.data.materials[0].node_tree.nodes
                n = nd.get("Bake") or nd.new("ShaderNodeTexImage")
                n.name, n.image = "Bake", im
                nd.active = n
            o.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]
        bpy.ops.object.bake(type="COMBINED")
        for o in objects:
            if target == "VERTEX_COLORS":
                a = np.empty(len(o.data.vertices) * 4, np.float32)
                o.data.color_attributes["light"].data.foreach_get("color", a)
                out[o.name].append(a.reshape(-1, 4)[:, :3])
            else:
                im = bpy.data.images[f"{o.name} {side}"]
                a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
                im.pixels.foreach_get(a)
                out[o.name].append(a.reshape(im.size[1], im.size[0], 4)[..., :3])
        print(f"baked side {side} of {len(objects)} objects", flush=True)
    for o in objects:
        if 1 in sides:
            o.data.flip_normals()
        o.select_set(False)
    return out


def thin(rows, cols, step=2):
    """A petal's grid with every other row and column: (vertices kept, triangles). The colour is in the picture, so it does not suffer."""
    r, c = (np.unique(np.r_[np.arange(0, n, step), n - 1]) for n in (rows, cols))
    keep = (r[:, None] * cols + c[None]).ravel()
    i, j = [q.ravel() for q in np.meshgrid(np.arange(len(r) - 1), np.arange(len(c) - 1), indexing="ij")]
    p = i * len(c) + j
    return keep, np.concatenate([np.stack([p, p + 1, p + len(c) + 1], 1), np.stack([p, p + len(c) + 1, p + len(c)], 1)])


def edges_of(ob, v):
    """Which edges the wireframe shows: grid lines of petals and buds, the outlines of small parts."""
    e = np.array([q.vertices for q in ob.data.edges])
    kind = ob.name.split(" ")[0]
    grid = {"Petal": (81, 16, 12), "Bud": (30, 6, 6), "Stem": (72, 12, 10), "Receptacle": (48, 6, 6), "Bract": (27, 13, 12)}.get(kind)
    if grid:                                                    # (vertices in a row, every how many columns, rows)
        n, ec, er = grid
        r, c = e // n, e % n
        rows = len(v) // n
        keep = (c[:, 0] == c[:, 1]) & (c[:, 0] % ec == 0) | (r[:, 0] == r[:, 1]) & ((r[:, 0] % er == 0) | (r[:, 0] == rows - 1))
        return e[keep]
    count = {}
    for p in ob.data.polygons:
        for k in p.edge_keys:
            count[k] = count.get(k, 0) + 1
    return np.array([k for k, n in count.items() if n == 1])


def live(a):
    out = os.path.join(OUT, "clean") if a.clean else OUT
    import bpy
    import build_scene as B
    if a.clean:                                                 # paint without light, soft lamp, no paper: relighting/yellow_flower
        sys.path.insert(0, os.path.join(ROOT, "relighting/yellow_flower"))
        import scene
        sc, fr = scene.clean_scene()
    else:
        sc, fr = B.build(B.load_light(), B.load_paint(), B.load_relief())
    fov, s = units(fr)
    bpy.data.objects["Down (assumed)"].hide_render = True       # hairs would only leave dark specks in colours kept per vertex
    ground = []
    x0, x1, y0, y1 = SHEET
    paper = block = None
    if not a.clean:
        paper = bpy.data.objects["Paper"]
        me = bpy.data.meshes.new("Sheet")
        me.from_pydata([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(paper.data.materials[0])
        set_uv(me, np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float))
        paper.data = me
        ground.append(paper)
        block = bpy.data.objects["Clear block with tape"]
        me = bpy.data.meshes.new_from_object(block.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        block.modifiers.clear()
        block.data = me
        v = coords(block)
        lo, hi = v.min(0), v.max(0)
        set_uv(me, 0.02 + 0.96 * (v[:, :2] - lo[:2]) / (hi - lo)[:2])
        ground.append(block)
    petals = [o for o in sc.objects if o.name.startswith("Petal")]
    for o in petals:
        n = len(o.data.vertices) // 81
        r, c = np.divmod(np.arange(81 * n), 81)
        set_uv(o.data, np.stack([r / (n - 1), c / 80], 1))      # the root under the florets gets its own part of the picture
    small = [o for o in sc.objects if o.type == "MESH" and o not in petals + ground and o.name not in ("Window edge",) and not o.name.startswith("Edge")
             and any(o.name.startswith(k) for k in LINE)]
    for o in small:
        o.modifiers.clear()
        o.data = o.data.copy()
    print(f"{len(petals)} petals, {len(small)} small parts; others: {[o.name for o in sc.objects if o not in petals + small + ground]}")
    bpy.ops.object.select_all(action="DESELECT")
    size = lambda o: (1500, int(1500 * (y1 - y0) / (x1 - x0))) if o is paper else (900, 450) if o is block else (672, 160)
    green = [o for o in small if o.name.startswith(("Bract", "Stem", "Receptacle ("))]
    pics = bake(petals + ground, "IMAGE_TEXTURES", a.samples, size, (0,))
    dots = bake([o for o in small if o not in green], "VERTEX_COLORS", a.samples)
    if not a.clean:
        light_below(sc, True, ground)
    for name, q in bake(petals, "IMAGE_TEXTURES", a.samples, size, (1,)).items():
        pics[name] += q
    dots |= bake(green, "VERTEX_COLORS", a.samples)
    if not a.clean:
        light_below(sc, False, ground)

    # one sheet with all the baked pictures; a white spot for the parts coloured per vertex
    sheet, x, y, row, place = np.ones((2 * ATLAS, ATLAS, 3), np.float32), 16, 0, 16, {}
    todo = sorted([(o.name, k) for o in petals for k in (0, 1)] + [(o.name, 0) for o in ground], key=lambda q: -pics[q[0]][q[1]].shape[0])
    for name, k in todo:
        im = np.pad(pics[name][k], ((4, 4), (4, 4), (0, 0)), mode="edge")
        h, w = im.shape[:2]
        if x + w > ATLAS:
            x, y, row = 0, y + row, 0
        sheet[y:y + h, x:x + w] = im
        place[name, k] = (x + 4, y + 4, w - 8, h - 8)
        x, row = x + w, max(row, h)
    H = y + row
    sheet = B.srgb(sheet[:H].clip(0, 1))
    top = max(1.0, float(max(np.percentile(q, 99.9) for o in small for q in dots[o.name])))

    pos, uvs, light, tri, base = [], [], [[], []], [], 0
    P, N, C, lines, tint = [], [], [], [], []
    rng = np.random.default_rng(1)
    for o in petals + small + ground:
        if ground and o is ground[0]:
            flower = sum(map(len, tri)) * 3
        v = coords(o)
        me = o.data
        me.calc_loop_triangles()
        t = np.array([q.vertices for q in me.loop_triangles])
        # flat shading is not needed: all light is baked
        uv = np.zeros((len(v), 4))
        tone = [np.ones((len(v), 3))] * 2
        if o in small:
            uv[:] = np.tile([8 / ATLAS, 8 / H], 2)
            tone = [q.clip(0, top) for q in dots[o.name]]
        else:
            q = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers["Bake"].data.foreach_get("uv", q)
            vi = np.empty(len(me.loops), np.int32)
            me.loops.foreach_get("vertex_index", vi)
            own = np.zeros((len(v), 2))
            own[vi] = q.reshape(-1, 2)
            for k in (0, 1):
                px, py, w, h = place[o.name, k if o in petals else 0]
                uv[:, 2 * k] = (px + 0.5 + own[:, 0] * (w - 1)) / ATLAS
                uv[:, 2 * k + 1] = (py + 0.5 + own[:, 1] * (h - 1)) / H
        keep, small_t = thin(len(v) // 81, 81) if o in petals else (np.arange(len(v)), t)
        if o in petals and (np.cross(v[t[0, 1]] - v[t[0, 0]], v[t[0, 2]] - v[t[0, 0]]) @ np.cross(*(v[keep[small_t[0, 1:]]] - v[keep[small_t[0, 0]]]))) < 0:
            small_t = small_t[:, ::-1]                          # same side up as in the scene
        pos.append(to_app(v[keep], s)); uvs.append(uv[keep]); tri.append(small_t + base)
        for k in (0, 1):
            light[k].append(tone[k][keep])
        base += len(keep)
        if o in ground:
            continue
        # points, evenly over the surface, with the colour of either side
        e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
        n = np.cross(e1, e2)
        area = np.linalg.norm(n, axis=1) / 2
        m = rng.poisson(area.sum() * a.density)
        if m:
            f = rng.choice(len(t), m, p=area / area.sum())
            b = rng.random((m, 2))
            b = np.where(b.sum(1, keepdims=True) > 1, 1 - b, b)
            w3 = np.column_stack([1 - b.sum(1), b])
            P.append(np.einsum("ni,nij->nj", w3, v[t[f]]))
            N.append(n[f] / np.maximum(2 * area[f, None], 1e-9))
            both = []
            for k in (0, 1):
                if o in small:
                    both.append(B.srgb(np.einsum("ni,nij->nj", w3, tone[k][t[f]])))
                else:
                    q = np.einsum("ni,nij->nj", w3, uv[t[f]][:, :, 2 * k:2 * k + 2])
                    both.append(sheet[(q[:, 1] * H).astype(int), (q[:, 0] * ATLAS).astype(int)])
            C.append(np.stack(both, 1))
        e = edges_of(o, v)
        lines.append(np.concatenate([to_app(v[e[:, 0]], s), to_app(v[e[:, 1]], s)], 1))
        tint.append(np.broadcast_to([*LINE[o.name.split(" ")[0]], 1.0], (len(e), 4)))

    blob, table = [], {}

    def put(name, array):
        data = np.ascontiguousarray(array)
        table[name] = dict(at=sum(len(b) for b in blob), type=data.dtype.name, shape=list(data.shape))
        raw = data.tobytes()
        blob.append(raw + bytes(-len(raw) % 4))
    P, N, C = np.concatenate(P), np.concatenate(N), np.concatenate(C)
    put("points", to_app(P, s).astype(np.float32))
    put("points_normal", np.pad((N * [1, -1, -1] * 127).round(), ((0, 0), (0, 1))).astype(np.int8))
    put("points_colour", np.concatenate([C.clip(0, 1) * 255, np.full((len(C), 2, 1), 255.0)], 2).round().astype(np.uint8))
    put("lines", np.concatenate(lines).astype(np.float32))
    put("lines_colour", (np.concatenate(tint) * 255).round().astype(np.uint8))
    put("position", np.concatenate(pos).astype(np.float32))
    put("uv", (np.concatenate(uvs) * 65535).round().astype(np.uint16))
    put("triangles", np.concatenate(tri).astype(np.uint32))
    lt = np.stack([np.concatenate(q) for q in light])[:, None]
    put("light", (np.sqrt((lt / top).clip(0, 1)) * 255).round().astype(np.uint8))
    if a.clean:
        flower = sum(map(len, tri)) * 3
    os.makedirs(out, exist_ok=True)
    Image.fromarray((sheet * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, "paint.webp"), quality=92, method=6)
    with open(os.path.join(out, "live.bin.gz"), "wb") as f:
        f.write(gzip.compress(b"".join(blob), 9, mtime=0))
    rig = dict(elev_deg=0, tilt_deg=0, axis_x=0, fov_deg=fov)
    with open(os.path.join(out, "live.json"), "w") as f:
        json.dump(dict(arrays=table, light_top=top, angles=1, rig=rig, flower_indices=int(flower), ground_z=float(PIVOT[2] * s)) | (dict(gain=GAIN) if a.clean else {}), f, indent=1)
    print(f"{base:,} vertices, {sum(map(len, tri)):,} triangles, {len(P):,} points, {sum(map(len, lines)):,} lines, sheet {ATLAS}x{H}, brightest {top:.2f}")


# ---- pictures
def pack(job):
    basisu, files, dst, how = job
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(files):
            ImageOps.exif_transpose(Image.open(f)).convert("RGB").save(os.path.join(tmp, f"p{i:03d}.png"), compress_level=1)
        subprocess.run([basisu, "-ktx2", "-tex_type", "2darray", *how.split(), "-no_multithreading", "-multifile_printf", os.path.join(tmp, "p%03u.png"),
                        "-multifile_num", str(len(files)), "-multifile_first", "0", "-output_file", dst], check=True, stdout=subprocess.DEVNULL)
    return dst, os.path.getsize(dst)


def pictures(a):
    """One KTX2 file per height, and where every photo was taken from."""
    import build_scene as B
    fr = B.Frame()
    _, s = units(fr)
    names = sorted(n[:-4] for n in os.listdir(SCAN) if n.endswith(".jpg"))
    at = {n: i for i, n in enumerate(names)}
    os.makedirs(OUT, exist_ok=True)
    grid, use = [], []
    for r in range(17):                                         # the scan's rows are heights, its columns go sideways
        grid.append([]); use.append([])
        for c in range(17):
            n = f"c{c:02d}_r{r:02d}"
            if n not in at:                                     # the one missing photo: its neighbour stands in, with its own place
                n = f"c{c:02d}_r{r - 1:02d}"
            M = np.array(fr.camera(at[n]))                      # Blender camera: x right, y up, looks along -z
            R, eye = M[:3, :3], M[:3, 3]
            K = np.array([[fr.f / 768, 0, -0.5], [0, -fr.f / 1024, -0.5], [0, 0, -1]])     # -> u w, v w, w
            back = np.linalg.inv(K @ R.T)
            corners = []
            for u, v in ((0, 0), (1, 0), (0, 1), (1, 1)):
                d = back @ np.array([u, v, 1.0])
                corners += to_app(eye - d * eye[2] / d[2], s)[:2].tolist()
            # the same projection for app coordinates: scene = q / s * (1, -1, -1) + PIVOT
            A = K @ R.T @ np.diag([1, -1, -1]) / s
            b = K @ R.T @ (PIVOT - eye)
            e = to_app(eye, s)
            grid[-1].append(dict(h=-math.degrees(math.atan2(e[0], -e[2])), v=math.degrees(math.atan2(-e[1], math.hypot(e[0], e[2]))),
                                 to=[round(x, 6) for x in np.column_stack([A, b]).T.ravel()], corners=[round(x, 5) for x in corners]))
            use[-1].append(n)
    rows = np.argsort([np.mean([q["v"] for q in g]) for g in grid])
    cols = np.argsort([np.mean([g[c]["h"] for g in grid]) for c in range(17)])
    grid = [[grid[r][c] for c in cols] for r in rows]
    use = [[use[r][c] for c in cols] for r in rows]
    h = [float(np.mean([g[c]["h"] for g in grid])) for c in range(17)]
    v = [float(np.mean([q["v"] for q in g])) for g in grid]
    print("sideways", np.round(h, 2), "\nup", np.round(v, 2))
    layers = []
    for name, folder, ext, block, how in (("scan", SCAN, ".jpg", 8, "-ldr_8x8i -effort 2 -quality 80"), ("render", a.renders, ".png", 8, "-ldr_8x8i -effort 2 -quality 80")):
        rows = [f"{name}_{k:02d}.ktx2" for k in range(17)]
        jobs = [(a.basisu, [os.path.join(folder, n + ext) for n in use[k]], os.path.join(OUT, rows[k]), how) for k in range(17)]
        if a.basisu:
            with ProcessPoolExecutor(a.jobs) as pool:
                total = sum(size for _, size in pool.map(pack, [j for j in jobs if not os.path.exists(j[2])]))
            print(f"{name}: {total / 1e6:.1f} MB written", flush=True)
        layers.append(dict(hframes=17, vframes=17, vAngles=v, rows=rows, kind="ktx2", block=block))
    layers += [dict(hframes=0, vframes=17, vAngles=v, rows=[])] * 2
    with open(os.path.join(OUT, "pictures.json"), "w") as f:
        json.dump(dict(width=768, height=1024, step=(h[-1] - h[0]) / 16, hAngles=h, ringElev=0, layers=layers, places=grid,
                       plane=float(PIVOT[2] * s)), f, separators=(",", ":"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("live", "pictures"))
    p.add_argument("--clean", action="store_true", help="live: the flower without the light of the photos, into yellow/clean/")
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--density", type=float, default=11.0, help="points per square millimetre")
    p.add_argument("--basisu", default="", help="leave out to write pictures.json only")
    p.add_argument("--renders", default="/tmp/yellow_views")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    (live if a.what == "live" else pictures)(a)
