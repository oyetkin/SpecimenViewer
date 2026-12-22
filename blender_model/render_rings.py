"""Render the Blender model at every step of the scan, on rings from the capture height to 90 degrees.

    python render_rings.py --out /tmp/rings --worker 0/2 &  python render_rings.py --out /tmp/rings --worker 1/2

Writes Frame<elevation>_<scan frame>.png, the two-axis naming pack360.py reads: Frame000_017.png has the
camera of Frame0017.png of examples/360_scan_purple_flower, and Frame045_017.png is the same turntable
angle seen from 45 degrees higher. Finished pictures are skipped, so an interrupted run can be started
again. Order: the capture height first, then every 5th column (the grid of wide/), then the rest.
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
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=256, help="pictures in the scan")
    p.add_argument("--elevations", type=int, nargs="+", default=list(range(0, 91, 5)))
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--worker", default="0/1")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    sc = bpy.context.scene
    rig = json.loads(sc["rig"])
    step = 360 / rig["per_turn_refined"]
    sc.cycles.samples = a.samples
    sc.cycles.use_light_tree = False        # two lamps are on: sampling both directly is 30% faster
    for o in sc.objects:
        if o.type == "LIGHT" and o.data.energy <= 0:
            o.hide_render = True
    if a.threads:
        sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
    mask = B.mask_array(rig["size"])
    i, n = map(int, a.worker.split("/"))

    def rank(job):
        k, e = job
        return (0 if e == a.elevations[0] else 1 if k % 5 == 0 else 2 + k % 2, k, e)
    jobs = sorted(((k, e) for k in range(a.frames) for e in a.elevations), key=rank)
    for k, e in jobs[i::n]:
        # the scan's photos run against the turntable angle: rig position k is photo number frames - k
        path = os.path.join(a.out, f"Frame{e:03d}_{a.frames - k:03d}.png")
        if os.path.exists(path):
            continue
        B.pose(sc, k * step, float(e))
        im = B.srgb(B.render_array(sc, f"/tmp/_ring_{os.getpid()}.exr")) * mask
        Image.fromarray((im * 255 + 0.5).astype(np.uint8)).save(path + ".tmp", "PNG")
        os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
