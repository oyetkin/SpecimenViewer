#!/usr/bin/env python3
"""Build a free-viewpoint light field viewer from one 360 degree turntable sweep.

    python lf_build.py ../examples/360_scan_purple_flower -out runs/purple_flower --reverse

With --rings, pictures of the same turntable from higher up are used as well (folder with
Frame<elevation>_<frame>.png and the sweep's frame numbers). The rig is still calibrated from the
sweep alone; the rings then carve the proxy from above and are looked up like any other picture.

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
import re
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


def add_rings(args, rig, frames, alpha, files, plates, aperture):
    """Append the pictures of the higher rings to the sweep. Each ring gets its own backdrop plate,
    because a camera that looks down sees another part of the surroundings."""
    number = {int(re.findall(r"\d+", os.path.basename(f))[-1]): k for k, f in enumerate(files)}
    found = {}
    for name in os.listdir(args.rings):
        m = re.match(r"^Frame(\d+)_(\d+)\.(png|webp|jpe?g)$", name, re.I)
        if m and int(m.group(1)) > 0 and int(m.group(2)) in number:
            k = number[int(m.group(2))]
            if k % args.ring_every == 0:
                found.setdefault(int(m.group(1)), []).append((k, os.path.join(args.rings, name)))
    poses = [(k * rig.step, 0.0) for k in range(len(frames))]
    all_f, all_a, groups = [frames], [alpha], []
    for elev in sorted(found):
        items = sorted(found[elev])
        f = np.stack([np.asarray(Image.open(p).convert("RGB")) for _, p in items])
        plate = G.background_plate(f)[1]
        groups.append(list(range(len(poses), len(poses) + len(items))))
        poses += [(k * rig.step, math.radians(elev)) for k, _ in items]
        all_f.append(f)
        all_a.append(G.mattes(f, plate, aperture))         # the eyepiece edge is the same on every ring
        plates.append((math.radians(elev), plate))
        log(f"ring +{elev} deg: {len(items)} pictures")
    return np.concatenate(all_f), np.concatenate(all_a), groups, plates, poses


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
    ap.add_argument("--rings", default=None, help="folder of Frame<elevation>_<frame>.* pictures from higher up")
    ap.add_argument("--ring_every", type=int, default=5, help="use every Nth picture of each ring")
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

    rings, plates = [], [(0.0, plate)]
    n_sweep = N
    if args.rings:
        frames, alpha, rings, plates, rig.poses = add_rings(args, rig, frames, alpha, files, plates, aperture)
        N = len(frames)
        sil = alpha > 0.5

    # visual hull from slightly grown mattes: the proxy should enclose the specimen; the
    # photos' own mattes trim the excess when rendering
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1,) * 2)
    sil_d = np.stack([cv2.dilate(s.astype(np.uint8), k) > 0 for s in sil])
    P, shape, axes = G.grid_points(rig, args.res)
    keep = G.carve(P, rig, sil_d, aperture, list(range(0, n_sweep, 8 if rings else 1)) + list(range(n_sweep, N, 3)), early_out=True)
    occ = keep.reshape(shape)
    iou = G.coverage(P[keep], rig, sil, aperture, range(0, N, 8), voxel_px=2)
    log(f"visual hull: {keep.sum()} voxels of {len(P)}, silhouette IoU {iou:.3f}")
    if args.photo_iters:
        occ = G.photo_carve(occ, axes, rig, frames, alpha, max_diff=args.max_diff, iters=args.photo_iters, rings=rings[1::2], log=log)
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
        u, v, _ = rig.project_view(P[keep], i)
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
    def jpeg(img):
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=90)
        return b64(buf.getvalue())

    data = dict(rig=rig.to_json(), title=args.title or os.path.basename(os.path.normpath(args.folder)),
                plates=[dict(elev=e, img=jpeg(p)) for e, p in plates], frames=enc,
                views=[list(map(float, rig.pose(k))) for k in range(N)],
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
