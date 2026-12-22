"""Find lamp strengths that make the Blender renders match the scan frames.

    python calibrate_lights.py --out fit/lights.json

Light adds up linearly, so the scene is rendered once per lamp (all others off) at a few scan
angles and the strengths are solved by non-negative least squares against the photographs, only
on pixels covered by the specimen. The fit cannot tell bright paint from bright light, so one colour
gain per part and side is solved in turn with the lamps.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.optimize import nnls

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_scene as B                                         # noqa: E402
from surfaces import ScanView                                   # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", default=os.path.join(HERE, "fit/purple_flower.npz"))
    p.add_argument("--plate", default=os.path.join(HERE, "../sdf_mesh/results/purple_flower/background_plate.png"))
    p.add_argument("--frames", default=os.path.join(HERE, "../examples/360_scan_purple_flower"))
    p.add_argument("--angles", type=int, default=8)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--out", default=os.path.join(HERE, "fit/lights.json"))
    a = p.parse_args()
    sc = B.build(a.fit, a.plate, a.frames)
    rig = json.loads(sc["rig"])
    sc.cycles.samples = a.samples
    sc.render.resolution_percentage = 50
    step = 360 / rig["per_turn_refined"]
    ks = [round(i * rig["per_turn_refined"] / a.angles) for i in range(a.angles)]
    files = sorted(f for f in os.listdir(a.frames) if f.startswith("Frame"))[::-1]
    size = (rig["size"][0] // 2, rig["size"][1] // 2)
    unit = {n: 20.0 for n in B.LAMPS} | {"Room light": 1.0}
    names = list(unit)
    cols = {n: [] for n in [None] + names}
    target, weight, labels = [], [], []
    sv = ScanView(dict(np.load(a.fit)))
    mask = np.asarray(Image.fromarray((B.mask_array(rig["size"])[..., 0] * 255).astype(np.uint8)).resize(size)) > 250
    for k in ks:
        B.pose(sc, k * step)
        for n in cols:
            B.set_lights(sc, {n: unit[n]} if n else {})
            cols[n].append(B.render_array(sc))
        lab = sv.buffers(k)[1]
        cover = sum((np.roll(lab, (d, e), (0, 1)) == lab) for d, e in ((0, 2), (2, 0), (0, -2), (-2, 0))) == 4
        lab = np.where(cover, lab, -1)[::2, ::2]                # leave out the borders between parts
        labels.append(lab)
        target.append(B.linear(np.asarray(Image.open(os.path.join(a.frames, files[k])).convert("RGB")
                                          .resize(size, Image.BOX), np.float32) / 255))
        weight.append((lab >= 0) & mask)
    w = np.stack(weight)
    t = np.stack(target)[w]
    base = np.stack(cols[None])[w]
    kind = np.stack(labels)[w]                                  # part and side shown by every pixel
    ids = [i for i in np.unique(kind) if (kind == i).sum() > 150]
    g = 1 / (t + 0.04)                                          # roughly equal weight in perceived brightness
    L = np.stack([np.stack(cols[n])[w] - base for n in names])
    paint = np.ones((2 * len(sv.names), 3))
    putty = 2 * sv.names.index("putty")
    for _ in range(30):
        q = paint[kind]
        x, _ = nnls(np.stack([(l * q * g).ravel() for l in L], 1), ((t - base * q) * g).ravel())
        lit = base + np.tensordot(x, L, 1)
        for i in ids:
            m = kind == i
            paint[i] = np.clip(t[m].mean(0) / np.maximum(lit[m].mean(0), 1e-4), 0.3, 6)
        paint /= paint[putty].mean()                            # putty keeps its paint; the lamps take the rest
    for i in range(len(paint)):                                 # sides hardly seen borrow the average of their kind
        if i not in ids:
            same = [j for j in ids if sv.info[sv.names[j // 2]]["kind"] == sv.info[sv.names[i // 2]]["kind"]] or [putty]
            paint[i] = paint[same].mean(0)
    # least squares runs dark where shapes do not line up exactly: match the average brightness instead
    up = max((float(f) for f in np.linspace(0.8, 2.0, 61)),
             key=lambda f: -abs((B.srgb((base + f * (lit - base)) * paint[kind]) - B.srgb(t)).mean()))
    x = x * up
    pred = (base + up * (lit - base)) * paint[kind]
    gains = {n: round(float(v * unit[n]), 4) for n, v in zip(names, x)}
    pg = {n: paint[2 * i:2 * i + 2].round(3).tolist() for i, n in enumerate(sv.names)}
    err = np.sqrt(((B.srgb(pred) - B.srgb(t)) ** 2).mean())
    print("lamps:", gains, "paint:", pg, f"rms error on the specimen {err:.3f}")
    gains["albedo gain"] = pg
    json.dump(gains, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
