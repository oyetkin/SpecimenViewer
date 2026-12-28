"""Render the scene from other camera positions of the scan and compare with the photos taken there.

    python compare.py [--every 4]        # writes images/other_positions.jpg and prints the errors

Paint and light were set on the middle photo only, so every other position is a test of the shapes.
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image

import build_scene as B
from cameras import HERE, load


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--every", type=int, default=8)
    a = a.parse_args()
    ims, place = load()
    sc, fr = B.build(B.load_light(), B.load_paint(), B.load_relief())
    rows = []
    for c in range(0, 17, a.every):
        for r in range(0, 17, a.every):
            name = f"c{c:02d}_r{r:02d}.jpg"
            hit = np.nonzero((place == [c, r]).all(1))[0]
            if not len(hit):                                    # one photo is missing from the scan
                continue
            i = int(hit[0])
            B.camera_at(sc, fr, i)
            im = (B.srgb(B.render(sc, 1.0, 24)) * 255).astype(np.uint8)
            photo = np.asarray(ims[i])
            hsv = [cv2.cvtColor(q, cv2.COLOR_RGB2HSV) for q in (photo, im)]
            m = [((h[..., 1] > 170) & (h[..., 2] > 90) & (h[..., 0] < 35)).astype(np.uint8) for h in hsv]
            d = [cv2.distanceTransform(1 - cv2.Canny(q * 255, 50, 150) // 255, 2, 5) for q in m]
            off = np.median(d[0][cv2.Canny(m[1] * 255, 50, 150) > 0])
            shift, _ = cv2.phaseCorrelate(np.float32(m[0]), np.float32(m[1]))
            gray = np.abs(photo.astype(np.float32) - im)[m[0] > 0].mean() / 255
            print(f"{name}: flower overlap {(m[0] & m[1]).sum() / (m[0] | m[1]).sum():.3f}, outline off {off:.1f} px, shift ({shift[0]:+.2f}, {shift[1]:+.2f}) px, colour error on the flower {gray:.3f}", flush=True)
            rows.append(np.concatenate([photo, im], 1)[180:900, :])
    rows = [cv2.resize(q, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for q in rows]
    n = int(np.ceil(len(rows) / 3))
    rows += [np.zeros_like(rows[0])] * (3 * n - len(rows))
    sheet = np.concatenate([np.concatenate(rows[3 * k:3 * k + 3], 1) for k in range(n)], 0)
    os.makedirs(os.path.join(HERE, "images"), exist_ok=True)
    Image.fromarray(sheet).save(os.path.join(HERE, "images/other_positions.jpg"), quality=88)


if __name__ == "__main__":
    main()
