"""Render the scene from every camera position of the scan: the layer "Blender render" of the viewer.

    python render_views.py --out /tmp/yellow_views [--samples 12]     # 288 PNGs named like the photos (about half an hour)

Pictures that are already there are skipped, so it can be stopped and started again.
"""
import argparse
import os

import numpy as np
from PIL import Image

import build_scene as B
from cameras import load


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--samples", type=int, default=12)
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    _, place = load()
    sc, fr = B.build(B.load_light(), B.load_paint(), B.load_relief())
    for i, (c, r) in enumerate(place):
        path = os.path.join(a.out, f"c{c:02d}_r{r:02d}.png")
        if os.path.exists(path):
            continue
        B.camera_at(sc, fr, i)
        im = (B.srgb(B.render(sc, 1.0, a.samples)) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(im).save(path + ".tmp", "PNG", compress_level=1)
        os.replace(path + ".tmp", path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
