"""Render the Blender model on the view grid of synthetic_views/wide: every 5th scan frame
(7 degrees) around, every 5 degrees from the capture height to straight down.

    python render_grid.py --out wide --worker 0/2 &  python render_grid.py --out wide --worker 1/2

Writes e<row>_a<col>.jpg plus manifest.json for ../synthetic_views/viewer.js. Finished pictures
are skipped, so an interrupted run can simply be started again.

    python render_grid.py --out wide --from_rings /tmp/rings       takes them from render_rings.py instead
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blend", default=os.path.join(HERE, "purple_flower.blend"))
    p.add_argument("--out", default=os.path.join(HERE, "wide"))
    p.add_argument("--frame_every", type=int, default=5)
    p.add_argument("--elevations", type=float, nargs="+", default=[float(e) for e in range(0, 91, 5)])
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--quality", type=int, default=88)
    p.add_argument("--worker", default="0/1")
    p.add_argument("--from_rings", help="folder written by render_rings.py: save its pictures instead of rendering")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    sc = bpy.context.scene
    rig = json.loads(sc["rig"])
    step = 360 / rig["per_turn_refined"]
    cols = list(range(0, int(rig["per_turn_refined"]), a.frame_every))
    if (rig["per_turn_refined"] - cols[-1]) < a.frame_every / 2:        # do not show the first angle twice
        cols.pop()
    sc.cycles.samples = a.samples
    if a.threads:
        sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
    mask = B.mask_array(rig["size"])
    i, n = map(int, a.worker.split("/"))
    jobs = [(r, c) for c in range(len(cols)) for r in range(len(a.elevations))]
    for r, c in jobs[i::n]:
        path = os.path.join(a.out, f"e{r:02d}_a{c:03d}.jpg")
        if os.path.exists(path):
            continue
        if a.from_rings:
            name = f"Frame{int(a.elevations[r]):03d}_{rig['frames'] - cols[c]:03d}.png"
            Image.open(os.path.join(a.from_rings, name)).save(path, "JPEG", quality=a.quality)
            continue
        B.pose(sc, cols[c] * step, a.elevations[r])
        im = B.srgb(B.render_array(sc, f"/tmp/_grid_{os.getpid()}.exr")) * mask
        Image.fromarray((im * 255 + 0.5).astype(np.uint8)).save(path + ".tmp", "JPEG", quality=a.quality)
        os.replace(path + ".tmp", path)
    if i == 0:
        json.dump({"pattern": "e{r}_a{c}.jpg", "rows": a.elevations, "cols": [k * step for k in cols], "frames": cols,
                   "wrap": True, "labels": ["Blender render", "Blender render"], "size": rig["size"], "scan": "examples/360_scan_purple_flower",
                   "note": "every picture, row 0 included, is a Cycles render of purple_flower.blend; elevations in "
                           "degrees above the capture height, angles in turntable degrees"},
                  open(os.path.join(a.out, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
