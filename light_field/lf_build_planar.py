#!/usr/bin/env python3
"""Build a light field viewer from a planar raster scan: a camera that travelled in a grid above a specimen lying still.

    python lf_build_planar.py ../examples/raster_scan_yellow_flower --cameras ../yellow_flower/fit/cameras.npz \\
        --sun=X,Y,Z -out runs/yellow_flower --title "Yellow flower"

Writes, in the output folder:
    viewer.html      self-contained page: drag to move the viewpoint, sliders for focus and aperture
    proxy.npz        depth: px [n, 2] pixels of the middle photo, h [n] height above the sheet (camera height = 1), core [n], tri [m, 3]
    plate.png        the sheet without the specimen; alpha 0 where no photo saw it
    lamps.png        how much brighter or darker each photo is than the plate (log2, -2..2), 24 x 32 pixels a photo, one under the other
    debug/           height map, shaded relief

This is the classic two-plane light field (Levoy and Hanrahan 1996; Gortler et al. 1996, "The Lumigraph"): one plane holds the camera
places, the other is the sheet. Each new view is looked up in the photos, corrected by the depth of the specimen, which comes from a
plane sweep over the same photos. The cameras file holds w, t [n, 3] (rotation vectors, translations), f (pixels), paper [3] (the sheet:
paper . X = 1) and place [n, 2] (column, row), for the photos in the order of their names; see yellow_flower/cameras.py.
"""
import argparse
import base64
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import planar_geometry as P


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def b64(b):
    return base64.b64encode(b).decode("ascii")


def encoded(im, fmt="WEBP", **kw):
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("-out", default="runs/out")
    ap.add_argument("--title", default=None)
    ap.add_argument("--top", type=float, default=0.24, help="highest plane of the sweep, as a fraction of the camera's height")
    ap.add_argument("--plane_step", type=float, default=0.005)
    ap.add_argument("--sun", default=None, help="direction in which the sunlight travels, x,y,z in the middle camera's frame: puts the specimen's shadow on the part of the sheet it hides")
    ap.add_argument("--clean", default=None, help="folder with versions of the photos whose light was taken out (same names, .png), and the sheet to go with them "
                    "as ../clean_sheet.png; depth still comes from the real photos. See relighting/yellow_flower/clean_photos.py")
    ap.add_argument("--quality", type=int, default=82, help="WebP quality of the embedded photos")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "debug"), exist_ok=True)
    g = P.Grid(a.folder, a.cameras)
    ref = g.photos[g.ref]
    log(f"{len(g.photos)} photos {g.W}x{g.H}, middle one {g.names[g.ref]}")

    heights = np.arange(-0.02, a.top + 1e-6, a.plane_step)
    cost = P.plane_sweep(g, heights)
    mask = P.specimen_mask(ref)
    h = P.height_map(cost, heights, mask, ref)
    log(f"plane sweep: {len(heights)} planes, specimen {np.percentile(h[mask], 2):.3f} to {np.percentile(h[mask], 98):.3f} above the sheet")
    px, hh, core, tri = P.carpet(h, mask)
    np.savez_compressed(os.path.join(a.out, "proxy.npz"), px=px, h=hh, core=core, tri=tri)
    log(f"proxy: {len(px)} vertices, {len(tri)} triangles")
    margin = 30
    sun = None if a.sun is None else [float(v) for v in a.sun.split(",")]
    plate, seen, lamps = P.sheet_plate(g, h, mask, sun, margin)
    lamps = np.uint8(np.clip(lamps / 4 + 0.5, 0, 1) * 255 + 0.5)                 # log2 of the ratio, -2..2; one under the other
    if a.clean:                                                 # evenly lit already: nothing to even out
        lamps[:] = 128
        for i, n in enumerate(g.names):
            g.photos[i] = np.asarray(Image.open(os.path.join(a.clean, n + ".png")).convert("RGB"))
        im = Image.open(os.path.join(a.clean, "../clean_sheet.png"))
        m = (im.width - g.W) // 2 - margin
        plate, seen = np.asarray(im.crop((m, m, im.width - m, im.height - m)).convert("RGB")), np.ones_like(seen)
    strip = Image.fromarray(lamps.reshape(-1, *lamps.shape[2:]))
    plate = Image.fromarray(np.dstack([plate, np.uint8(seen * 255 + 0.5)]), "RGBA")
    plate.save(os.path.join(a.out, "plate.png"))
    q = np.asarray(plate)
    stacked = Image.fromarray(np.vstack([q[..., :3], q[..., 3:].repeat(3, 2)]))
    strip.save(os.path.join(a.out, "lamps.png"))
    log(f"sheet: {100 * (seen[margin:-margin, margin:-margin] == 0).mean():.0f} % of the picture's area hidden in every photo")

    lo, hi = np.percentile(h[mask], [1, 99])
    colour = cv2.applyColorMap(np.uint8(np.clip((h - lo) / (hi - lo), 0, 1) * 255), cv2.COLORMAP_TURBO)[..., ::-1] * mask[..., None]
    gy, gx = np.gradient(h)
    shade = np.uint8(np.clip(0.6 - 250 * gx - 150 * gy, 0, 1) * 255 * mask)
    Image.fromarray(np.uint8(np.hstack([ref, colour, np.dstack([shade] * 3)]))).save(os.path.join(a.out, "debug", "height.jpg"), quality=90)

    with ThreadPoolExecutor() as ex:
        photos = list(ex.map(lambda p: encoded(Image.fromarray(p), quality=a.quality, method=4), g.photos))
    log(f"photos encoded: {sum(map(len, photos)) / 1e6:.1f} MB")
    data = dict(title=a.title or os.path.basename(os.path.normpath(a.folder)), W=g.W, H=g.H, f=g.f, sheet=g.sheet.tolist(), ref=g.ref, margin=margin,
                R=np.round(g.R, 8).tolist(), t=np.round(g.t, 7).tolist(), place=g.place.tolist(), names=g.names, middle=float(np.median(hh)),
                px=b64((px).astype("<u2").tobytes()), h=b64(hh.astype("<f4").tobytes()), core=b64(np.uint8(core * 255).tobytes()),
                tri=b64(tri.astype("<u4").tobytes()), plate=b64(encoded(stacked, quality=88, method=6)), lamps=b64(encoded(strip, "PNG", optimize=True)), lamp=[lamps.shape[2], lamps.shape[1]], photos=[b64(p) for p in photos])
    with open(os.path.join(HERE, "planar_viewer_template.html"), encoding="utf-8") as fh:
        html = fh.read().replace("/*__LF_DATA__*/null", json.dumps(data, separators=(",", ":")))
    out = os.path.join(a.out, "viewer.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    log(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
