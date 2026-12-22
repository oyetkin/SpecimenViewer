"""Wireframe and coloured point cloud pictures of purple_flower.blend.

    python render_model_views.py            # images/wireframe.png, images/point_cloud.png, point_cloud.ply

Wireframe: the edges of the actual meshes, with surfaces in front hiding what is behind them.
Point cloud: points spread evenly over the same meshes, coloured from their textures (paint only,
no lamps; outer or inner paint depending on which side faces the viewer).
"""
import argparse
import os
import sys

import bpy
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_scene as B                                         # noqa: E402

VIEWS = [(300, 0), (300, 35), (120, 35), (300, 90)]             # turntable angle, degrees above the scan height
WIRE = {"Petal": (0.10, 0.13, 0.75), "Sepal": (0.09, 0.36, 0.03), "Putty": (0.05, 0.30, 0.30), "Tube": (0.45, 0.40, 0.04),
        "Stem": (0.09, 0.36, 0.03), "Filament": (0.75, 0.25, 0.02), "Anther": (0.75, 0.25, 0.02)}


def flat(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e, o = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    e.inputs["Color"].default_value = (*rgb, 1)
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    return m


def specimen():
    return [o for o in bpy.data.objects["Turntable"].children if o.type == "MESH"]


def sample(n_flower, n_putty, seed=0):
    """Evenly spread points: position in turntable space, normal, outer and inner sRGB colour, part name."""
    rng = np.random.default_rng(seed)
    dg = bpy.context.evaluated_depsgraph_get()
    parts = []
    for ob in specimen():
        me = ob.evaluated_get(dg).to_mesh()
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", v)
        M = np.array(ob.matrix_parent_inverse @ ob.matrix_basis)
        v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        t = np.empty(len(me.loop_triangles) * 3, int)
        me.loop_triangles.foreach_get("vertices", t)
        lo = np.empty_like(t)
        me.loop_triangles.foreach_get("loops", lo)
        tri = v[t.reshape(-1, 3)]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cr, axis=1) / 2
        nodes = ob.data.materials[0].node_tree.nodes
        imgs = [bpy.data.images.get(f"{ob.name}_{s}") for s in ("outer", "inner")]
        if all(imgs) and me.uv_layers:
            uv = np.empty(len(me.loops) * 2)
            me.uv_layers[0].data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)[lo.reshape(-1, 3)]
            tex = []
            for im in imgs:
                a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
                im.pixels.foreach_get(a)
                tex.append(a.reshape(im.size[1], im.size[0], 4)[..., :3])
        else:
            uv = None
            rgb = B.srgb(np.array(nodes["Principled BSDF"].inputs["Base Color"].default_value[:3]))
        parts.append((ob.name, tri, cr / np.maximum(2 * area[:, None], 1e-12), area, uv, tex if uv is not None else rgb))
    flower = sum(p[3].sum() for p in parts if p[0] != "Putty")
    P, N, C, K = [], [], [], []
    for name, tri, nrm, area, uv, col in parts:
        n = n_putty if name == "Putty" else int(n_flower * area.sum() / flower)
        f = rng.choice(len(area), n, p=area / area.sum())
        a, b = np.sqrt(rng.random(n)), rng.random(n)
        w = np.stack([1 - a, a * (1 - b), a * b], 1)
        P.append((tri[f] * w[..., None]).sum(1))
        N.append(nrm[f])
        K += [name] * n
        if uv is None:
            C.append(np.broadcast_to(col, (n, 2, 3)))
        else:
            q = (uv[f] * w[..., None]).sum(1)
            C.append(np.stack([t[np.clip((q[:, 1] * t.shape[0]).astype(int), 0, t.shape[0] - 1),
                                 np.clip((q[:, 0] * t.shape[1]).astype(int), 0, t.shape[1] - 1)] for t in col], 1))
    return np.concatenate(P), np.concatenate(N), np.concatenate(C), np.array(K)


def draw_cloud(scene, P, N, C, W, H, radius, bg=0.06, index=False, one_sided=None):
    """Points as small opaque discs, nearest on top. With index, also which point each pixel shows (-1: none).
    Points marked one_sided (the putty, a solid lump) are left out when they face away."""
    bpy.context.view_layer.update()
    T = np.array(scene.camera.matrix_world.inverted() @ bpy.data.objects["Turntable"].matrix_world)
    X, n = P @ T[:3, :3].T + T[:3, 3], N @ T[:3, :3].T
    f = H / 2 / np.tan(scene.camera.data.angle / 2)
    z = -X[:, 2]
    x, y = W / 2 + f * X[:, 0] / z, H / 2 - f * X[:, 1] / z
    col = np.where(((n * -X).sum(1) > 0)[:, None], C[:, 0], C[:, 1])
    img = np.full((H * W, 3), bg, np.float32)
    zb = np.full(H * W, np.inf)
    top = np.full(H * W, -1)
    r = int(np.ceil(radius))
    order = np.argsort(-z)
    if one_sided is not None:
        order = order[~(one_sided & ((n * -X).sum(1) <= 0))[order]]
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            xi, yi = (x[order] + dx).astype(int), (y[order] + dy).astype(int)
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            px = (yi * W + xi)[ok]
            best = np.full(H * W, np.inf)
            who = np.zeros(H * W, int)
            best[px], who[px] = z[order][ok], order[ok]
            near = best < zb
            zb[near] = best[near]
            img[near] = col[who[near]]
            top[near] = who[near]
    return (img.reshape(H, W, 3), top.reshape(H, W)) if index else img.reshape(H, W, 3)


def thin(P, part, spacing, seed=0):
    """Indices of a sparse, even subset: no two kept points of a part closer than its spacing (mm)."""
    rng, keep = np.random.default_rng(seed), []
    for name in np.unique(part):
        q = np.flatnonzero(part == name)
        q = q[rng.permutation(len(q))]
        near = cKDTree(P[q]).query_ball_point(P[q], spacing(name))
        free = np.ones(len(q), bool)
        for i, close in enumerate(near):
            if free[i]:
                free[close] = False
                keep.append(q[i])
    return np.array(keep)


def draw_sparse(scene, P, N, C, keep, W, H, radius, lift=1.0, vivid=1.0, one_sided=None, over=4):
    """The points `keep` as round dots on black. All the points together, as a closed surface, decide what is hidden,
    so nothing behind shows through the gaps between the dots. lift < 1
    brightens the darker colours, and vivid > 1 makes up for the colour that small dots lose when they are compressed."""
    bpy.context.view_layer.update()
    T = np.array(scene.camera.matrix_world.inverted() @ bpy.data.objects["Turntable"].matrix_world)
    X, n = P @ T[:3, :3].T + T[:3, 3], N @ T[:3, :3].T
    f = H / 2 / np.tan(scene.camera.data.angle / 2)
    z = -X[:, 2]
    x, y = W / 2 + f * X[:, 0] / z, H / 2 - f * X[:, 1] / z
    facing = (n * -X).sum(1) / np.linalg.norm(X, axis=1)
    solid = np.ones(len(P), bool) if one_sided is None else ~(one_sided & (facing <= 0))
    order = np.flatnonzero(solid)
    order = order[np.argsort(-z[order])]                        # far to near: the nearest is written last
    depth = np.full(H * W, np.inf)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx * dx + dy * dy <= 5:
                xi, yi = np.floor(x[order] + dx).astype(int), np.floor(y[order] + dy).astype(int)
                ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
                layer = np.full(H * W, np.inf)
                layer[(yi * W + xi)[ok]] = z[order][ok]
                depth = np.minimum(depth, layer)
    k = keep[solid[keep]]
    k = k[(x[k] >= 0) & (x[k] < W) & (y[k] >= 0) & (y[k] < H)]
    c = np.maximum(np.abs(facing[k]), 0.15)
    slack = 0.03 + 3 * z[k] / f * np.sqrt(1 - np.minimum(c, 1) ** 2) / c     # the surface's own slope across the 5 pixels
    k = k[z[k] < depth[y[k].astype(int) * W + x[k].astype(int)] + slack]
    k = k[np.argsort(-z[k])]
    col = np.where((facing[k] > 0)[:, None], C[k, 0], C[k, 1]).clip(0, 1) ** lift
    grey = col.mean(1, keepdims=True)
    col = (grey + (col - grey) * vivid).clip(0, 1)
    big = np.zeros((H * over * W * over, 3), np.float32)
    r = int(np.ceil(radius * over))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = dx ** 2 + dy ** 2 <= (radius * over) ** 2
    xi = np.floor(x[k] * over).astype(int)[:, None] + dx[disc]
    yi = np.floor(y[k] * over).astype(int)[:, None] + dy[disc]
    ok = (xi >= 0) & (xi < W * over) & (yi >= 0) & (yi < H * over)
    big[(yi * W * over + xi)[ok]] = np.broadcast_to(col[:, None], (*xi.shape, 3))[ok]
    return B.srgb(B.linear(big).reshape(H, over, W, over, 3).mean((1, 3)))      # dots keep their brightness when averaged


# Vertices per row of the grid that each kind of part is made of, and which grid lines the sparse wireframe draws.
GRID = {"Petal": (72, 4), "Sepal": (72, 4), "Putty": (130, 6), "Tube": (48, 6), "Stem": (40, 5), "Filament": (40, 2), "Anther": (40, 1)}
LINE = {"Petal": (0.50, 0.58, 1.0), "Sepal": (0.45, 0.86, 0.30), "Putty": (0.20, 0.56, 0.58), "Tube": (0.90, 0.84, 0.40),
        "Stem": (0.45, 0.86, 0.30), "Filament": (1.0, 0.62, 0.25), "Anther": (1.0, 0.55, 0.15)}


def mesh_lines(pitch=0.004):
    """Every nth line of the mesh grids (all of them on the anthers) as closely spaced points: position, normal,
    colour of both sides, part name."""
    P, N, C, K = [], [], [], []
    for ob in specimen():
        me, kind = ob.data, ob.name.split(" ")[0]
        M = np.array(ob.matrix_parent_inverse @ ob.matrix_basis)
        v = np.array([p.co for p in me.vertices]) @ M[:3, :3].T + M[:3, 3]
        n = np.array([p.normal for p in me.vertices]) @ np.linalg.inv(M[:3, :3])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        e = np.array([p.vertices for p in me.edges])
        if kind in GRID:
            row, every = GRID[kind]
            r, c, last_r, last_c = e // row, e % row, (len(v) - 1) // row, row - 1
            on_r = (r[:, 0] == r[:, 1]) & ((r[:, 0] % every == 0) | (r[:, 0] == last_r))
            on_c = (c[:, 0] == c[:, 1]) & ((c[:, 0] % every == 0) | (c[:, 0] == last_c) & (kind in ("Petal", "Sepal")))
            e = e[on_r | on_c]
        else:                                                    # the two assumed balls in the throat: 32 x 16 segments
            d = v - v.mean(0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            lat = np.round(np.arccos(d[:, 2].clip(-1, 1)) / np.pi * 16).astype(int)
            lon = np.round(np.arctan2(d[:, 1], d[:, 0]) / np.pi * 16).astype(int)
            e = e[((lat[e] % 4 == 0).all(1) & (lat[e[:, 0]] == lat[e[:, 1]])) | (lon[e] % 4 == 0).all(1)]
        steps = np.ceil(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) / pitch).astype(int).clip(1)
        i = np.repeat(np.arange(len(e)), steps)
        t = ((np.arange(len(i)) - np.repeat(np.cumsum(steps) - steps, steps)) / np.repeat(steps, steps))[:, None]
        P.append(v[e[i, 0]] * (1 - t) + v[e[i, 1]] * t)
        N.append(n[e[i, 0]] * (1 - t) + n[e[i, 1]] * t)
        C.append(np.broadcast_to(np.array(LINE.get(kind, (0.55, 0.62, 0.35)), float), (len(i), 2, 3)))
        K += [ob.name] * len(i)
    return np.concatenate(P), np.concatenate(N), np.concatenate(C), np.array(K)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blend", default=os.path.join(HERE, "purple_flower.blend"))
    p.add_argument("--out", default=os.path.join(HERE, "images"))
    p.add_argument("--height", type=int, default=1200)
    p.add_argument("--flower_points", type=int, default=60000)
    p.add_argument("--putty_points", type=int, default=45000)
    a = p.parse_args()
    H, W = a.height, a.height * 3 // 4
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    sc = bpy.context.scene

    P, N, C, part = sample(a.flower_points, a.putty_points)
    dense = sample(130000, 110000)
    keep = thin(dense[0], dense[3], lambda name: 0.05 if name == "Putty" else 0.028)
    tiles = []
    for th, el in VIEWS:
        B.pose(sc, th, el)
        # the dense points decide what is hidden, at half the size so that they still close the surface
        tiles.append(draw_sparse(sc, *dense[:3], keep, W, H, 1.9, lift=0.8, one_sided=dense[3] == "Putty", over=2))
    Image.fromarray((np.concatenate(tiles, 1) * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(
        os.path.join(a.out, "point_cloud.png"))
    rgb = (C[:, 0] * 255 + 0.5).clip(0, 255).astype(np.uint8)
    rec = np.zeros(len(P), [("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
    rec["p"], rec["n"], rec["c"] = P, N, rgb
    with open(os.path.join(HERE, "point_cloud.ply"), "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\ncomment millimetres, z up, outer-side colour\n"
                  f"element vertex {len(P)}\n" + "".join(f"property float {k}\n" for k in ("x", "y", "z", "nx", "ny", "nz"))
                  + "".join(f"property uchar {k}\n" for k in ("red", "green", "blue")) + "end_header\n").encode())
        fh.write(rec.tobytes())

    paper = flat("paper", (0.93, 0.93, 0.93))
    for ob in specimen():
        kind = ob.name.split(" ")[0]
        ob.data.materials.clear()
        ob.data.materials.append(paper)
        ob.data.materials.append(flat("wire " + ob.name, WIRE.get(kind, (0.35, 0.35, 0.35))))
        mod = ob.modifiers.new("Wire", "WIREFRAME")
        mod.thickness, mod.use_replace, mod.use_even_offset, mod.offset = 0.007, False, False, 0.0
        mod.material_offset = 1
    for name in ("Hairs", "Backdrop and table"):
        bpy.data.objects[name].hide_render = True
    B.set_lights(sc, {"Room light": 1.0})
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    sc.camera.data.dof.use_dof = False
    sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples = W, H, 24
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0
    tiles = []
    for th, el in VIEWS:
        B.pose(sc, th, el)
        tiles.append(B.srgb(B.render_array(sc)))
    Image.fromarray((np.concatenate(tiles, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.out, "wireframe.png"))
    n = [(len(o.data.vertices), len(o.data.polygons)) for o in specimen()]
    print(f"meshes: {sum(i for i, _ in n):,} vertices, {sum(j for _, j in n):,} faces; cloud: {len(P):,} points")


if __name__ == "__main__":
    main()
