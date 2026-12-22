"""Wireframe and point cloud pictures from every camera of render_rings.py, for the four-layer viewer.

    python render_layers.py --out /tmp/layers --worker 0/4 & ... --worker 3/4

Writes wireframe/ and point_cloud/ Frame<elevation>_<scan frame>.png, picture for picture the same views as
the renders and the scan: same rig, lens, picture size and eyepiece edge. The backdrop is the flat average grey of
the scan's. With --match, the points take the brightness the lamps give each part in the renders, so that switching
between the pictures changes the drawing and not the light. Finished pictures are skipped.
"""
import argparse
import json
import os
import sys

import bpy
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_scene as B                                         # noqa: E402
import render_model_views as M                                  # noqa: E402

GREY = 0.55                     # sRGB, the scan's backdrop
PAPER = 0.66                    # surfaces between the wires


def wire_scene(scene, thickness, samples):
    """Hidden-line look: plain surfaces with the mesh edges in the colour of the part."""
    paper = M.flat("paper", (B.linear(np.float64(PAPER)),) * 3)
    for ob in M.specimen():
        kind = ob.name.split(" ")[0]
        ob.data.materials.clear()
        ob.data.materials.append(paper)
        ob.data.materials.append(M.flat("wire " + ob.name, M.WIRE.get(kind, (0.2, 0.2, 0.2))))
        mod = ob.modifiers.new("Wire", "WIREFRAME")
        mod.thickness, mod.use_replace, mod.use_even_offset, mod.offset = thickness, False, False, 0.0
        mod.material_offset = 1
    for name in ("Hairs", "Backdrop and table"):
        bpy.data.objects[name].hide_render = True
    B.set_lights(scene, {"Room light": 1.0})
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (*(B.linear(np.float64(GREY)),) * 3, 1)
    scene.camera.data.dof.use_dof = False
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.use_light_tree = False
    scene.cycles.max_bounces = 0
    for o in scene.objects:
        if o.type == "LIGHT":
            o.hide_render = True


def match_light(scene, P, N, C, part, step, frames, folder, size, mask):
    """Paint colours scaled per part (and per side) to the average colour of that part in the renders."""
    W, H = size
    total = {}
    for e in (0, 30, 60):
        for k in range(0, frames, 30):
            B.pose(scene, k * step, float(e))
            _, top = M.draw_cloud(scene, P, N, C, W, H, 1.0, index=True)
            pic = np.asarray(Image.open(os.path.join(folder, f"Frame{e:03d}_{frames - k:03d}.png")), np.float32) / 255
            ok = (top >= 0) & (mask[..., 0] > 0.95)
            T = np.array(scene.camera.matrix_world.inverted() @ bpy.data.objects["Turntable"].matrix_world)
            X, n = P @ T[:3, :3].T + T[:3, 3], N @ T[:3, :3].T
            side = np.where((n * -X).sum(1) > 0, 0, 1)
            who, lit = top[ok], B.linear(pic[ok])
            for name in np.unique(part[who]):
                for s in (0, 1):
                    q = (part[who] == name) & (side[who] == s)
                    if q.sum() > 50:
                        t = total.setdefault((name, s), np.zeros((2, 3)))
                        t += lit[q].sum(0), B.linear(C[who[q], s]).sum(0)
    C = C.copy()
    for (name, s), (lit, paint) in total.items():
        q = part == name
        C[q, s] = B.srgb(B.linear(C[q, s]) * (lit / np.maximum(paint, 1e-6)))
    return C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blend", default=os.path.join(HERE, "purple_flower.blend"))
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=256)
    p.add_argument("--steps", type=int, nargs="+", help="only these turntable steps (0 is the last photo)")
    p.add_argument("--elevations", type=int, nargs="+", default=list(range(0, 91, 5)))
    p.add_argument("--only", choices=("wireframe", "point_cloud"))
    p.add_argument("--flower_points", type=int, default=130000)
    p.add_argument("--putty_points", type=int, default=110000)
    p.add_argument("--match", help="folder of render_rings.py pictures whose light the points should match")
    p.add_argument("--samples", type=int, default=9)
    p.add_argument("--thickness", type=float, default=0.009, help="wire width, mm")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--worker", default="0/1")
    a = p.parse_args()
    i, n = map(int, a.worker.split("/"))
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    sc = bpy.context.scene
    rig = json.loads(sc["rig"])
    W, H = rig["size"]
    step = 360 / rig["per_turn_refined"]
    sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
    mask = B.mask_array(rig["size"])
    jobs = [(e, k) for e in a.elevations for k in (a.steps or range(a.frames))][i::n]

    def todo(layer):
        os.makedirs(os.path.join(a.out, layer), exist_ok=True)
        for e, k in jobs if a.only in (None, layer) else ():
            path = os.path.join(a.out, layer, f"Frame{e:03d}_{a.frames - k:03d}.png")
            if not os.path.exists(path):
                B.pose(sc, k * step, float(e))
                yield path

    def save(path, im):
        Image.fromarray((im * mask * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(path + ".tmp", "PNG")
        os.replace(path + ".tmp", path)

    P, N, C, part = M.sample(a.flower_points, a.putty_points)
    if a.match and a.only != "wireframe":
        C = match_light(sc, P, N, C, part, step, a.frames, a.match, (W, H), mask)
    for path in todo("point_cloud"):
        big = M.draw_cloud(sc, P, N, C, 2 * W, 2 * H, 1.6, bg=GREY, one_sided=part == "Putty")
        save(path, big.reshape(H, 2, W, 2, 3).mean((1, 3)))
    wire_scene(sc, a.thickness, a.samples)
    for path in todo("wireframe"):
        save(path, B.srgb(B.render_array(sc, f"/tmp/_layer_{os.getpid()}.exr")))


if __name__ == "__main__":
    main()
