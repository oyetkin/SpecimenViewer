"""The clean layers of the yellow flower for the app, from relighting/yellow_flower/ (run its scripts first).

    python tools/bake_yellow.py live --clean                       # the model in soft light: yellow/clean/live.*, paint.webp
    python tools/bake_clean.py --basisu path/to/basisu             # the photos without light, their sheet, and the entries in pictures.json

The clean splat is experiments/gaussian_splatting/yellow_flower_relight.bin, written by relighting/yellow_flower/finish.py.
The light field uses the depth of the photographs' own light field (yellow/field.bin.gz).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from bake_yellow import OUT, ROOT, SCAN, pack, to_app, units

WORK = os.path.join(ROOT, "relighting/yellow_flower/work")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--basisu", required=True)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    import build_scene as B
    fr = B.Frame()
    _, s = units(fr)
    names = sorted(n[:-4] for n in os.listdir(SCAN) if n.endswith(".jpg"))
    with open(os.path.join(OUT, "pictures.json")) as f:
        S = json.load(f)
    eyes = np.array([to_app(np.array(fr.camera(i))[:3, 3], s) for i in range(len(names))])
    h, v = -np.degrees(np.arctan2(eyes[:, 0], -eyes[:, 2])), np.degrees(np.arctan2(-eyes[:, 1], np.hypot(eyes[:, 0], eyes[:, 2])))
    # each place in the app's table shows the photo that was taken there (one was never taken: its neighbour stands in)
    use = [[names[int(np.argmin((h - q["h"]) ** 2 + (v - q["v"]) ** 2))] for q in row] for row in S["places"]]
    print("photos used:", len({n for row in use for n in row}), "of", len(names))
    out = os.path.join(OUT, "clean")
    os.makedirs(out, exist_ok=True)
    rows = [f"clean/photo_{k:02d}.ktx2" for k in range(17)]
    how = "-ldr_8x8i -effort 2 -quality 80"
    with ProcessPoolExecutor(a.jobs) as pool:
        total = sum(n for _, n in pool.map(pack, [(a.basisu, [os.path.join(WORK, "clean_photos", n + ".png") for n in use[k]], os.path.join(OUT, rows[k]), how) for k in range(17)]))
    none = dict(hframes=0, vframes=17, vAngles=S["layers"][0]["vAngles"], rows=[])
    S["layers"] = S["layers"][:4] + [none, none, none, dict(S["layers"][0], rows=rows)]
    with open(os.path.join(OUT, "pictures.json"), "w") as f:
        json.dump(S, f, separators=(",", ":"))
    im = Image.open(os.path.join(WORK, "clean_sheet.png"))
    m = (im.width - 768) // 2 - 30                              # field.json's corners lie 30 pixels outside the middle photo
    im.crop((m, m, im.width - m, im.height - m)).convert("RGBA").save(os.path.join(out, "field_sheet.webp"), quality=88, method=6)
    print(f"{total / 1e6:.1f} MB of photos")


if __name__ == "__main__":
    main()
