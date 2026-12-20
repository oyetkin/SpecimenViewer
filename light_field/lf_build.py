#!/usr/bin/env python3
"""Build a free-viewpoint light field viewer from one 360 degree turntable sweep.

    python lf_build.py ../examples/360_scan_purple_flower -out runs/purple_flower --reverse

Writes, in the output folder:
    viewer.html      self-contained page: drag to turn, drag up/down to look from above or
                     below the capture height, wheel or pinch to zoom
    rig.json         calibrated rig (axis, tilt, elevation, frames per turn, field of view)
    mesh.ply         geometry proxy (visual hull) in rig coordinates
    debug/           backdrop plate, mattes, hull-versus-silhouette overlays

How it works: an unstructured light field (Buehler et al. 2001, "Unstructured Lumigraph
Rendering"). Every output pixel is a blend of real photo pixels. A coarse geometry proxy,
the visual hull carved from the per-frame mattes and then by photo-consistency (Kutulakos and
Seitz 2000, "A Theory of Shape by Space Carving"), says where each pixel's surface point is,
so it can be looked up in the nearest captured frames, with per-pixel visibility (shadow
maps of the proxy) and weights from the angle between the new ray and each photo's ray.
Between neighbouring frames (1.4 degrees apart) this is almost exact; above or below the
capture height the result is only as good as the proxy. Surfaces that no nearby frame sees
use a colour baked from whichever frames did see them, and surfaces no frame ever saw get
colours diffused from around them; "Mark filled-in" in the viewer tints both.
"""
import argparse
import base64
import io
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lf_geometry as G

HERE = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def write_ply(path, v, f):
    with open(path, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        fh.write(v.astype("<f4").tobytes())
        rec = np.zeros(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"] = 3
        rec["i"] = f
        fh.write(rec.tobytes())


def b64(data):
    return base64.b64encode(data).decode("ascii")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder of Frame####.png from one turntable sweep")
    ap.add_argument("-out", default="runs/out")
    ap.add_argument("--reverse", action="store_true", help="frames are in the opposite spin direction")
    ap.add_argument("--per_turn", type=float, default=None, help="frames per 360 degrees (default: detect)")
    ap.add_argument("--fov", type=float, default=11.0, help="starting vertical field of view, degrees")
    ap.add_argument("--elev", type=float, default=None, help="camera elevation, degrees (default: calibrate)")
    ap.add_argument("--axis_x", type=float, default=None, help="axis position as a fraction of image width")
    ap.add_argument("--tilt", type=float, default=None, help="axis tilt in the image, degrees")
    ap.add_argument("--no_calibrate", action="store_true")
    ap.add_argument("--res", type=int, default=220, help="visual hull grid resolution")
    ap.add_argument("--faces", type=int, default=80000, help="proxy mesh size after decimation")
    ap.add_argument("--photo_iters", type=int, default=40, help="photo-consistency carving passes (0 = visual hull only)")
    ap.add_argument("--max_diff", type=float, default=22.0, help="photo carving: colour disagreement allowed, 0..255")
    ap.add_argument("--dilate", type=int, default=3, help="grow mattes by this many pixels before carving")
    ap.add_argument("--quality", type=int, default=88, help="WebP quality of the embedded frames")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "debug"), exist_ok=True)
    frames, files = G.load_frames(args.folder, args.reverse)
    N, H, W, _ = frames.shape
    log(f"{N} frames {W}x{H}{' (reversed)' if args.reverse else ''}")

    per_turn = args.per_turn or G.frames_per_turn(frames)
    log(f"frames per turn: {per_turn:.2f}")

    aperture, plate = G.background_plate(frames)
    alpha = G.mattes(frames, plate, aperture)
    sil = alpha > 0.5
    Image.fromarray(plate).save(os.path.join(args.out, "debug", "plate.png"))
    log("backdrop plate and mattes done")

    rig = G.Rig(W, H, per_turn, args.fov, n_frames=N)
    if args.axis_x is None or args.tilt is None:
        ax_px, tilt = G.estimate_axis(sil[:, ::2, ::2], per_turn)
        ax_px *= 2
        log(f"axis from silhouette mirror test: x={ax_px / W:.3f} of width, tilt {tilt:+.1f} deg")
    ax_px = ax_px if args.axis_x is None else args.axis_x * W
    tilt = tilt if args.tilt is None else args.tilt
    rig.axis_x = (ax_px - W / 2) / rig.f * rig.D
    rig.tilt = math.radians(tilt)
    rig.elev = math.radians(args.elev or 0.0)
    if not args.no_calibrate:
        rig, iou = G.calibrate(rig, sil, aperture, log=log)
        if args.elev is not None:
            rig.elev = math.radians(args.elev)

    # visual hull from slightly grown mattes: the proxy should enclose the specimen; the
    # photos' own mattes trim the excess when rendering
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1,) * 2)
    sil_d = np.stack([cv2.dilate(s.astype(np.uint8), k) > 0 for s in sil])
    P, shape, axes = G.grid_points(rig, args.res)
    keep = G.carve(P, rig, sil_d, aperture, range(N), early_out=True)
    occ = keep.reshape(shape)
    iou = G.coverage(P[keep], rig, sil, aperture, range(0, N, 8), voxel_px=2)
    log(f"visual hull: {keep.sum()} voxels of {len(P)}, silhouette IoU {iou:.3f}")
    if args.photo_iters:
        occ = G.photo_carve(occ, axes, rig, frames, alpha, max_diff=args.max_diff, iters=args.photo_iters, log=log)
        keep = occ.ravel()
        log(f"after photo-consistency carving: {keep.sum()} voxels")
    verts, faces = G.hull_mesh(occ, axes, args.faces)
    write_ply(os.path.join(args.out, "mesh.ply"), verts, faces)
    log(f"proxy mesh: {len(verts)} vertices, {len(faces)} faces")
    rgb, seen = G.bake_colors(verts, faces, occ, axes, rig, frames, alpha, view_step=2, log=log)
    colors = np.concatenate([rgb, ((seen > 0.05) * 255).astype(np.uint8)[:, None]], 1)

    # debug overlay: red = matte only, green = hull only, yellow = both
    tiles = []
    for i in np.linspace(0, N - 1, 6).astype(int):
        u, v, _ = rig.project(P[keep], i * rig.step)
        m = np.zeros((H, W), np.uint8)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        m[v[ok].astype(int), u[ok].astype(int)] = 1
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        t = np.zeros((H, W, 3), np.uint8)
        t[..., 0] = sil[i] * 255
        t[..., 1] = m * 255
        tiles.append(t)
    Image.fromarray(np.concatenate(tiles, 1)).save(os.path.join(args.out, "debug", "hull_vs_matte.jpg"), quality=85)

    meta = rig.to_json()
    meta.update(reverse=args.reverse, source=os.path.abspath(args.folder), hull_iou=iou,
                faces=int(len(faces)), files=[os.path.basename(f) for f in files])
    with open(os.path.join(args.out, "rig.json"), "w") as fh:
        json.dump(meta, fh, indent=1)

    # frames with their matte in the alpha channel
    enc = []
    total = 0
    for i in range(N):
        a = (alpha[i].astype(np.float32) * 255).astype(np.uint8)
        im = Image.fromarray(np.dstack([frames[i], a]), "RGBA")
        buf = io.BytesIO()
        im.save(buf, "WEBP", quality=args.quality, alpha_quality=80, method=4)
        total += buf.tell()
        enc.append(b64(buf.getvalue()))
    log(f"frames encoded: {total / 1e6:.1f} MB")
    buf = io.BytesIO()
    Image.fromarray(plate).save(buf, "JPEG", quality=90)

    data = dict(rig=rig.to_json(), title=args.title or os.path.basename(os.path.normpath(args.folder)),
                plate=b64(buf.getvalue()), frames=enc,
                verts=b64(verts.astype("<f4").tobytes()), faces=b64(faces.astype("<u4").tobytes()),
                colors=b64(colors.astype(np.uint8).tobytes()))
    with open(os.path.join(HERE, "viewer_template.html"), encoding="utf-8") as fh:
        html = fh.read()
    html = html.replace("/*__LF_DATA__*/null", json.dumps(data))
    out_html = os.path.join(args.out, "viewer.html")
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(html)
    log(f"wrote {out_html} ({os.path.getsize(out_html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
