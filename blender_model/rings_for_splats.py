"""Lay the ring renders out as extra training views for ../gaussian_splatting/train.py.

    python rings_for_splats.py ../examples/360_render_purple_flower_rings /tmp/splat_rings --every 5
    python ../gaussian_splatting/train.py ../examples/360_render_purple_flower -out runs/render --reverse \
        --extra_views /tmp/splat_rings --extra_prob 0.7 --extra_weight 1

Every Nth picture of each ring is copied as PNG, next to a cameras.json with its turntable angle and
height, which is the layout the SEVA runs use. The sweep at capture height stays the main input.
"""
import argparse
import json
import math
import os
import re

from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rings", help="folder of Frame<elevation>_<frame>.png or .webp")
    p.add_argument("out")
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--frames", type=int, default=256, help="pictures in the sweep")
    p.add_argument("--per_turn", type=float, default=259.1374289, help="frames per full turn (rig in purple_flower.blend)")
    a = p.parse_args()
    found = {}
    for n in sorted(os.listdir(a.rings)):
        m = re.match(r"^Frame(\d+)_(\d+)\.(png|webp)$", n)
        if m and int(m[1]) > 0 and (a.frames - int(m[2])) % a.every == 0:
            found.setdefault(int(m[1]), []).append((a.frames - int(m[2]), n))
    rings = []
    for elev, items in sorted(found.items()):
        name = f"up{elev:02d}"
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        items.sort()
        for i, (_, n) in enumerate(items):
            Image.open(os.path.join(a.rings, n)).convert("RGB").save(os.path.join(a.out, name, f"{i:03d}.png"), compress_level=1)
        rings.append({"name": name, "elev": elev, "thetas": [k * 2 * math.pi / a.per_turn for k, _ in items]})
    json.dump({"source": {"reverse": True, "from": "Blender renders"}, "rings": rings}, open(os.path.join(a.out, "cameras.json"), "w"))
    print(sum(len(r["thetas"]) for r in rings), "pictures on", len(rings), "rings")


if __name__ == "__main__":
    main()
