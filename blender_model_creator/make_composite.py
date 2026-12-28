"""Pack a folder of scan frames into the one-picture form that reconstruct.sh reads.

    python make_composite.py frames_folder/ 360image_composite.png [--columns 16]
"""
import argparse
import math

from PIL import Image

from lib import scan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("out")
    p.add_argument("--columns", type=int)
    a = p.parse_args()
    f = scan.load(a.folder, max_height=10**6)
    n, h, w = f.shape[:3]
    c = a.columns or math.ceil(math.sqrt(n))
    sheet = Image.new("RGB", (c * w, math.ceil(n / c) * h))
    for i, t in enumerate(f):
        sheet.paste(Image.fromarray(t), (i % c * w, i // c * h))
    sheet.save(a.out, quality=88)
    print(f"wrote {a.out}: {c} columns, {math.ceil(n / c)} rows")


if __name__ == "__main__":
    main()
