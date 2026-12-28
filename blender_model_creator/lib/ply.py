"""Write the specimen in the open Blender file as one coloured triangle mesh (.ply, millimetres, z up).

    python lib/ply.py scene.blend out.ply

Vertex colours are the paint without the lamps. Sheets (petals, leaves) become two layers a hair's
breadth apart, because their two sides have different colours."""
import os
import sys

import bpy
import numpy as np


def pixels(im):
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(im.size[1], im.size[0], 4)[..., :3]


def sample(img, u, v):
    """Bilinear, u along rows, v along columns."""
    h, w = img.shape[:2]
    y, x = np.clip(u * h - 0.5, 0, h - 1), np.clip(v * w - 0.5, 0, w - 1)
    y0, x0 = np.minimum(y.astype(int), h - 2), np.minimum(x.astype(int), w - 2)
    fy, fx = (y - y0)[..., None], (x - x0)[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)


def grid_part(ob, P, mu, mv, per, fine=3):
    from scipy.ndimage import map_coordinates
    P = P.reshape(mu, mv, 3)
    im = {n.image.name.rsplit("_", 1)[-1].split(".")[0]: pixels(n.image) for n in ob.data.materials[0].node_tree.nodes
          if n.type == "TEX_IMAGE"}
    f = max(1, min(fine, int(np.sqrt(60000 / (mu * mv)))))
    nu, nv = (mu if per else mu - 1) * f + (0 if per else 1), (mv - 1) * f + 1
    pad = np.concatenate([P[-3:], P, P[:3]], 0) if per else P
    gu, gv = np.meshgrid(np.arange(nu) / f, np.arange(nv) / f, indexing="ij")
    Q = np.stack([map_coordinates(pad[..., i], [gu + (3 if per else 0), gv], order=3, mode="nearest") for i in range(3)], -1)
    if per:
        du = np.roll(Q, -1, 0) - np.roll(Q, 1, 0)
    else:
        du = np.gradient(Q, axis=0)
    n = np.cross(du, np.gradient(Q, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    # faces are stored so that their normal points to the outer side: does u x v agree?
    nq = nu if per else nu - 1
    a, b = np.meshgrid(np.arange(nq), np.arange(nv - 1), indexing="ij")
    a, b = a.ravel(), b.ravel()
    a1 = (a + 1) % nu
    F = np.concatenate([np.stack([a * nv + b, a1 * nv + b, a1 * nv + b + 1], 1), np.stack([a * nv + b, a1 * nv + b + 1, a * nv + b + 1], 1)])
    pol = ob.data.polygons[len(ob.data.polygons) // 2]
    c = np.array(pol.center)
    j = np.argmin(((Q - c) ** 2).sum(-1))
    if n.reshape(-1, 3)[j] @ np.array(pol.normal) < 0:
        n, F = -n, F[:, ::-1]
    u, v = gu / (mu if per else mu - 1), gv / (mv - 1)
    colour = lambda s: sample(im[s], u, v).reshape(-1, 3)
    Q, n = Q.reshape(-1, 3), n.reshape(-1, 3)
    if per:
        return [(Q, n, colour("outer"), F)]
    gap = 0.0015 * np.ptp(Q, axis=0).max()
    return [(Q + n * gap, n, colour("outer"), F), (Q - n * gap, -n, colour("inner"), F[:, ::-1])]


def export(path):
    out, first = [], 0
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in bpy.context.scene.objects:
        if ob.type not in ("MESH", "CURVE") or ob.name.startswith("Backdrop") or ob.hide_render:
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        P = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", P)
        P = P.reshape(-1, 3)
        if ob.type == "MESH" and "grid" in ob.data and len(P) == ob.data["grid"][0] * ob.data["grid"][1]:
            items = grid_part(ob, P, *ob.data["grid"])
        else:
            me.calc_loop_triangles()
            F = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", F)
            N = np.empty(len(P) * 3, np.float32)
            me.vertices.foreach_get("normal", N)
            if me.color_attributes:
                C = np.empty(len(P) * 4, np.float32)
                me.color_attributes[0].data.foreach_get("color_srgb", C)
                C = C.reshape(-1, 4)[:, :3]
            else:
                base = [n for n in ob.data.materials[0].node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
                c = np.array(base[0].inputs["Base Color"].default_value[:3] if base else (0.7, 0.7, 0.7)) ** (1 / 2.2)
                C = np.tile(c, (len(P), 1))
            items = [(P, N.reshape(-1, 3), C, F.reshape(-1, 3))]
        M = np.array(ob.matrix_world)
        for Q, n, c, F in items:
            out.append((Q @ M[:3, :3].T + M[:3, 3], n @ M[:3, :3].T, c, F + first))
            first += len(Q)
        ev.to_mesh_clear()
    if not out:
        raise SystemExit("There is no mesh in this file.")
    V, N, C, F = (np.concatenate([o[i] for o in out]) for i in range(4))
    v = np.empty(len(V), np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)]))
    v["p"], v["n"], v["c"] = V, N, (C.clip(0, 1) * 255 + 0.5).astype(np.uint8)
    f = np.empty(len(F), np.dtype([("k", "u1"), ("i", "<i4", 3)]))
    f["k"], f["i"] = 3, F
    head = (f"ply\nformat binary_little_endian 1.0\ncomment millimetres, z up\nelement vertex {len(V)}\n"
            + "".join(f"property float {q}\n" for q in ("x", "y", "z", "nx", "ny", "nz"))
            + "".join(f"property uchar {q}\n" for q in ("red", "green", "blue"))
            + f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as h:
        h.write(head.encode())
        h.write(v.tobytes())
        h.write(f.tobytes())
    print(f"  wrote {path}: {len(V)} vertices, {len(F)} triangles, {os.path.getsize(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(sys.argv[1]))
    bpy.context.scene.frame_set(bpy.context.scene.frame_start)
    export(sys.argv[2])
