"""Contact sheet and held-out scores for a SEVA run.

    python contact_sheet.py runs/purple_flower ../examples/360_scan_purple_flower --reverse

Row 1: real held-out photographs. Row 2: SEVA's views at the same cameras (PSNR on top).
Then one row per generated ring (evenly subsampled). Writes <run>/sheet.jpg and <run>/scores.json.
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from seva_client import exposure_gain, list_frames


def psnr(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(10 * np.log10(255 ** 2 / max(((a - b) ** 2).mean(), 1e-6)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("folder")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--tile", type=int, default=192)
    a = p.parse_args()
    spec = json.load(open(os.path.join(a.run, "cameras.json")))
    files = list_frames(a.folder)
    if a.reverse:
        files = files[::-1]
    gain = exposure_gain(files) if spec.get("source", {}).get("normalize_exposure") else None

    def photo(k):
        im = Image.open(files[k]).convert("RGB")
        if gain is None:
            return im
        return Image.fromarray(np.clip(np.asarray(im, np.float32) / gain[k] + 0.5, 0, 255).astype(np.uint8))

    tw, th = a.tile, a.tile * 4 // 3
    rows, labels, scores = [], [], {}
    for ring in spec["rings"]:
        gen = sorted(glob.glob(os.path.join(a.run, ring["name"], "*.png")))
        if ring["name"] == "holdout":
            real = [photo(k) for k in ring["frames"]]
            g = [Image.open(f).convert("RGB") for f in gen]
            s = [psnr(r.resize(x.size, Image.BICUBIC), x) for r, x in zip(real, g)]
            scores["holdout_psnr"] = [round(v, 2) for v in s]
            scores["holdout_psnr_mean"] = round(float(np.mean(s)), 2)
            rows.append([(r, f"real frame {k}") for r, k in zip(real, ring["frames"])])
            rows.append([(x, f"SEVA {v:.1f} dB") for x, v in zip(g, s)])
        else:
            pick = np.linspace(0, len(gen), a.cols, endpoint=False).astype(int)
            rows.append([(Image.open(gen[i]).convert("RGB"), f"{ring['name']} {360 * i / len(gen):.0f} deg")
                         for i in pick])
    sheet = Image.new("RGB", (tw * a.cols, th * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for r, row in enumerate(rows):
        for c, (im, lab) in enumerate(row[:a.cols]):
            sheet.paste(im.resize((tw, th), Image.BICUBIC), (c * tw, r * th))
            d.rectangle([c * tw, r * th, c * tw + 7 * len(lab) + 6, r * th + 14], fill="black")
            d.text((c * tw + 3, r * th + 2), lab, fill="white")
    sheet.save(os.path.join(a.run, "sheet.jpg"), quality=88)
    json.dump(scores, open(os.path.join(a.run, "scores.json"), "w"), indent=1)
    print(scores)


if __name__ == "__main__":
    main()
