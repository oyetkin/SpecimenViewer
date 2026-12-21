"""Side-by-side of splat runs rendered by gaussian_splatting/render_views.py.

    python compare_splats.py ../gaussian_splatting/runs/flower_baseline ../gaussian_splatting/runs/flower_seva \
        --labels "photos only" "photos + SEVA" --elevations 0 20 40 60 -25 --azimuths 0 90 180 270 --out compare.jpg

Each row is one elevation; for each spin angle there is one tile per run (A, B, C, ...).
"""
import argparse
import json
import os

from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--elevations", type=float, nargs="+", default=[0, 20, 40, 60, -25])
    p.add_argument("--azimuths", type=float, nargs="+", default=[0, 90, 180, 270])
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--tile", type=int, default=210)
    p.add_argument("--out", default="compare.jpg")
    a = p.parse_args()
    tw, th = a.tile, a.tile * 4 // 3
    n = len(a.runs)
    labels = a.labels or [os.path.basename(os.path.normpath(r)) for r in a.runs]
    W = tw * n * len(a.azimuths)
    sheet = Image.new("RGB", (W, th * len(a.elevations) + 24), "white")
    d = ImageDraw.Draw(sheet)
    metas = [json.load(open(os.path.join(r, "meta.json"))) for r in a.runs]
    head = "    ".join(f"{'ABCDEFGH'[i]}: {labels[i]} (held-out photos {m['test_psnr']:.2f} dB)" for i, m in enumerate(metas))
    d.text((6, 6), head + "    rows: elevation relative to the capture height", fill="black")
    for r, e in enumerate(a.elevations):
        for c, az in enumerate(a.azimuths):
            for k, run in enumerate(a.runs):
                im = Image.open(os.path.join(run, "views", f"view_e{e:+03.0f}_a{az:03.0f}.png")).convert("RGB")
                x, y = (n * c + k) * tw, 24 + r * th
                sheet.paste(im.resize((tw, th), Image.BICUBIC), (x, y))
                lab = f"{'ABCDEFGH'[k]}  elev {e:+.0f} spin {az:.0f}"
                d.rectangle([x, y, x + 7 * len(lab) + 6, y + 14], fill="black")
                d.text((x + 3, y + 2), lab, fill="white")
    sheet.save(a.out, quality=88)
    print(a.out)


if __name__ == "__main__":
    main()
