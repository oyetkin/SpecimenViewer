"""How close does the planar light field come to photos it is not allowed to use? Run after lf_build_planar.py (about 20 seconds):

    python check_planar.py runs/yellow_flower/viewer.html ../examples/raster_scan_yellow_flower ../yellow_flower/fit/cameras.npz

near: 16 photos, each rebuilt from the rest. far: 8 photos on the outside of the raster, rebuilt from the inner 9 x 9 only.
Slow differences in brightness are taken out first, because the phone's own shadow and its exposure change from photo to photo.
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import planar_geometry as P

viewer, folder, cameras = sys.argv[1:4]
g = P.Grid(folder, cameras)
name = {tuple(p): n for p, n in zip(g.place.tolist(), g.names)}
near = [name[c, r] for c in (2, 5, 8, 11) for r in (2, 6, 10, 14)]
far = [name[p] for p in ((0, 0), (0, 16), (16, 0), (16, 16), (0, 8), (16, 8), (8, 0), (8, 16))]
outer = [n for (c, r), n in name.items() if not (4 <= c <= 12 and 4 <= r <= 12)]
# (a height of exactly 0 would fight with the sheet for the same pixels)
ways = {"height from the photos": {}, "same, 4 photos mixed": dict(blend=True), "one height for all": dict(proxy=0.1), "flat on the sheet": dict(proxy=0.003)}
jobs = {}
for k, o in enumerate(ways.values()):
    for n in near:
        jobs[f"near.{k}.{n}"] = dict(o, even=False, photo=n, skip=[n])
    for n in far:
        jobs[f"far.{k}.{n}"] = dict(o, even=False, photo=n, skip=outer)


def slow(q):
    return cv2.resize(cv2.GaussianBlur(cv2.resize(q.astype(np.float32), (g.W // 4, g.H // 4), interpolation=cv2.INTER_AREA), (0, 0), 6), (g.W, g.H))


def detail(q, where):
    return cv2.Laplacian(cv2.cvtColor(q, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)[where].std()


with tempfile.TemporaryDirectory() as tmp:
    def run(k):
        path = os.path.join(tmp, f"{k}.json")
        with open(path, "w") as f:
            json.dump({n: jobs[n] for n in list(jobs)[k::3]}, f)
        subprocess.run(["node", os.path.join(HERE, "render_planar.js"), viewer, tmp, path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(run, range(3)))
    score = {}
    for j in jobs:
        kind, k, n = j.split(".")
        photo, im = g.photos[g.names.index(n)], cv2.imread(os.path.join(tmp, j + ".png"))[..., ::-1]
        flower = cv2.dilate(P.specimen_mask(photo).astype(np.uint8), np.ones((9, 9))) > 0
        im = np.clip(im * (slow(photo) + 4) / (slow(im) + 4), 0, 255).astype(np.uint8)
        d = ((im.astype(np.float32) - photo) ** 2).mean(-1)
        score.setdefault((kind, int(k)), []).append([10 * np.log10(255**2 / d[40:-40, 40:-40].mean()), 10 * np.log10(255**2 / d[flower].mean()), detail(im, flower) / detail(photo, flower)])
print("                               picture   flower   detail kept")
for (kind, k), v in score.items():
    a, b, c = np.mean(v, 0)
    print(f"{kind:5s}{list(ways)[k]:26s}{a:5.1f} dB {b:5.1f} dB {100 * c:6.0f} %")
