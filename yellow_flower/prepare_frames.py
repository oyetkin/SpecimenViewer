"""Copy the scan out of the archive's folder: drop the stray first photo, strip all metadata (the phone wrote a GPS
block) without recompressing, and name the frames by their place in the raster.

    python prepare_frames.py path/to/unpacked/photos --out ../examples/raster_scan_yellow_flower
"""
import argparse
import glob
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS, MISSING = 17, (12, 8)                     # 17 columns of 17 rows; one photo was never taken


def strip(data):
    """Keep only what a decoder needs, plus a minimal EXIF block that holds the orientation."""
    tiff = b"II*\0\x08\0\0\0" + struct.pack("<HHHIHHI", 1, 0x0112, 3, 1, 6, 0, 0)
    exif = b"Exif\0\0" + tiff
    out = [b"\xff\xd8", b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif]
    i = 2
    while data[i + 1] != 0xDA:                  # segments up to the start of the scan
        n = struct.unpack(">H", data[i + 2:i + 4])[0]
        if not 0xE0 <= data[i + 1] <= 0xEF and data[i + 1] != 0xFE:
            out.append(data[i:i + 2 + n])
        i += 2 + n
    end = data.index(b"\xff\xd9", i) + 2
    return b"".join(out) + data[i:end]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("photos")
    p.add_argument("--out", default=os.path.join(HERE, "../examples/raster_scan_yellow_flower"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(a.photos, "*.jpg")))[1:]
    places = [(c, r) for c in range(17) for r in range(ROWS) if (c, r) != MISSING]
    assert len(fs) == len(places), len(fs)
    for f, (c, r) in zip(fs, places):
        with open(f, "rb") as h, open(os.path.join(a.out, f"c{c:02d}_r{r:02d}.jpg"), "wb") as o:
            o.write(strip(h.read()))


if __name__ == "__main__":
    main()
