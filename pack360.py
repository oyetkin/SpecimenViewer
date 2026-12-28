#!/usr/bin/env python3
"""
pack360.py - package specimen scan folders into one self-contained HTML5 viewer.

Usage:
    python pack360.py [-inf_location DIR_OR_FILE] layer1/ [layer2/ ...] [-out 3dviewer.html]
    python pack360.py parent_folder/ [-out 3dviewer.html]     (finds subfolders with scan.inf)

Each folder given on the command line is one layer. Layers need not match: one can be a single
sweep and another a set of rings, with other steps or picture sizes. Every layer is shown at the
frame nearest to the current angle, so give them the same zero angle and direction.
Each folder is read as follows. The scan layout comes from scan.inf
(the same KEY,VALUE file the 2018 Processing scanner writes):

    MIN_VERT_FRAME,60
    MAX_VERT_FRAME,90
    MIN_HORIZ_FRAME,0
    HORIZ_FRAME_INCREMENT,1
    VERT_FRAME_INCREMENT,1
    MAX_HORIZ_FRAME,30

Instead of layer folders you can give a parent folder: it is searched for subfolders that
contain scan.inf (sorted by path), and each one becomes a layer.

scan.inf is taken from -inf_location if given, else from the first layer folder, else
from the current directory. It is optional: without it the scan is treated as a single-axis
sweep of Frame####.png files. The angles are then worked out from the images: the
script finds where the specimen comes back to its starting view (one full turn), drops
any repeated frames past 360 degrees, and wraps around (-frames360 / -noautoangle override).

Frame data comes from each layer's preview image, exactly as in View2AxisLayers3.pde:
  * preview.png / preview.jpg in the layer folder is used as is if it exists;
  * otherwise it is built from the full-size PNGs (native size by default, -tile to scale,
    tiles laid out with columns = horizontal frames, rows = vertical frames) and saved
    back into the layer folder, so later runs (and the Processing viewer) reuse it.

The output is a single HTML file with the frames embedded. Three codecs:
  -codec webp  (default) one WebP per frame; about 40% smaller than JPEG at equal quality,
               works in every current browser
  -codec jpg   one JPEG per frame
  -codec h264  inter-frame compression at high quality (low CRF), decoded frame by frame
               in the browser with WebCodecs. Needs:  pip install av

Requires Python 3.8+ and Pillow (pip install pillow); PyAV only for -codec h264.
Note: JPEG (and JPEG 2000) code each 8x8 block independently, so tiling frames into one
sheet does not exploit inter-frame similarity; only the h264 mode does.

Oguz Yetkin, 2018 (original Processing scanner/viewer); Python/HTML5 port 2026.
CC BY 4.0
"""

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

try:
    from PIL import Image
except ImportError:
    sys.exit("pack360: Pillow is required:  pip install pillow")

Image.MAX_IMAGE_PIXELS = None  # previews are intentionally huge

JPEG_MAX_SIDE = 65500
INF_KEYS = ("MIN_VERT_FRAME", "MAX_VERT_FRAME", "MIN_HORIZ_FRAME", "MAX_HORIZ_FRAME",
            "HORIZ_FRAME_INCREMENT", "VERT_FRAME_INCREMENT")


def log(*a):
    print("pack360:", *a, file=sys.stderr)


# ---------------------------------------------------------------- scan layout

def find_inf(inf_location, layers):
    """-inf_location if given, else the first layer's own scan.inf, else ./scan.inf."""
    cands = []
    if inf_location:
        cands.append(inf_location if os.path.isfile(inf_location)
                     else os.path.join(inf_location, "scan.inf"))
    cands += [os.path.join(layers[0], "scan.inf"), "scan.inf"]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def _is_scan_dir(names):
    low = {n.lower() for n in names}
    return ("scan.inf" in low or any(n in low for n in ("preview.png", "preview.jpg", "preview.jpeg"))
            or any(re.match(r"^frame\d+(_\d+)?\.png$", n) for n in low))


def expand_layers(paths):
    """A path that holds a scan is one layer. Any other folder is searched (recursively) for
    scan folders: those with scan.inf if there are any, else those with Frame*.png or a preview.
    Files at the top level (e.g. Xpreview_*.jpg) are ignored."""
    out = []
    for p in paths:
        if _is_scan_dir(os.listdir(p)):
            out.append(p)
            continue
        with_inf, other = [], []
        for root, dirs, files in os.walk(p):
            dirs.sort()
            if root == p:
                continue
            if any(f.lower() == "scan.inf" for f in files):
                with_inf.append(root)
            elif _is_scan_dir(files):
                other.append(root)
        found = with_inf or other
        if not found:
            sys.exit(f"pack360: no scan folders found under {p}")
        log(f"found {len(found)} layer folder(s) under {p}" + (" with scan.inf" if with_inf else "") + ":")
        for f in found:
            log("   " + os.path.relpath(f, p))
        out += found
    return out


def read_inf(path):
    p = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = [s.strip() for s in line.split(",")]
            if len(parts) >= 2 and parts[0] in INF_KEYS:
                try:
                    p[parts[0]] = int(float(parts[1]))
                except ValueError:
                    pass
    missing = [k for k in INF_KEYS if k not in p]
    if missing:
        sys.exit(f"pack360: {path} is missing {', '.join(missing)}")
    if p["HORIZ_FRAME_INCREMENT"] <= 0 or p["VERT_FRAME_INCREMENT"] <= 0:
        sys.exit(f"pack360: {path}: increments must be positive")
    return p


class Layout:
    """Frame grid: hframes columns x vframes rows, as in the PDE."""

    def __init__(self, inf=None, nframes=None, wrap=None):
        self.inf = inf
        self.source_frames = None
        if inf:
            # Same arithmetic as the PDE: the scanner loops with `<`, so MAX is exclusive.
            self.hframes = (inf["MAX_HORIZ_FRAME"] - inf["MIN_HORIZ_FRAME"]) // inf["HORIZ_FRAME_INCREMENT"]
            self.vframes = (inf["MAX_VERT_FRAME"] - inf["MIN_VERT_FRAME"]) // inf["VERT_FRAME_INCREMENT"]
            self.h_angles = [inf["MIN_HORIZ_FRAME"] + i * inf["HORIZ_FRAME_INCREMENT"] for i in range(self.hframes)]
            self.v_angles = [inf["MIN_VERT_FRAME"] + i * inf["VERT_FRAME_INCREMENT"] for i in range(self.vframes)]
            span = self.hframes * inf["HORIZ_FRAME_INCREMENT"]
            self.wrap = (span >= 360) if wrap is None else wrap
        else:
            self.hframes = nframes or 0
            self.vframes = 1
            self.wrap = True if wrap is None else wrap
            step = 360.0 / self.hframes if self.hframes else 0
            self.h_angles = [round(i * step, 4) for i in range(self.hframes)]
            self.v_angles = [0]
        if self.hframes <= 0 or self.vframes <= 0:
            sys.exit("pack360: scan has no frames (check scan.inf)")

    def set_turn(self, frames_per_turn, keep, wrap):
        """Single-axis scans: frames_per_turn frames make 360 degrees; keep the first `keep`."""
        self.hframes = keep
        self.wrap = wrap
        self.h_angles = [round(i * 360.0 / frames_per_turn, 2) for i in range(keep)]

    @property
    def count(self):
        return self.hframes * self.vframes

    def png_name(self, h, v, single_files=None):
        if self.inf:  # Frame%03d_%03d.png  (vertical angle, horizontal angle)
            return "Frame%03d_%03d.png" % (self.v_angles[v], self.h_angles[h])
        return single_files[h] if single_files and h < len(single_files) else None


def single_axis_pngs(folder):
    """Frame0001.png ... indexed by frame number, so a missing file leaves a gap (None)
    instead of silently shifting every later angle."""
    rx = re.compile(r"^frame(\d+)\.png$", re.I)
    found = {}
    for n in os.listdir(folder):
        m = rx.match(n)
        if m:
            found[int(m.group(1))] = n
    if not found:
        return []
    lo, hi = min(found), max(found)
    return [found.get(i) for i in range(lo, hi + 1)]


def frame_path(folder, name):
    """A frame saved as Frame000_001.webp or .jpg instead of .png is used when the PNG is not there."""
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        for ext in (".webp", ".jpg"):
            if os.path.isfile(path[:-4] + ext):
                return path[:-4] + ext
    return path


def find_preview(folder):
    """A native-size preview_WxH.* made by -rebuild wins (largest first), then preview.png/jpg.
    Other names (e.g. Xpreview.jpg) are ignored."""
    sized = []
    for n in os.listdir(folder):
        m = re.match(r"^preview_(\d+)x(\d+)\.(png|jpe?g|webp)$", n, re.I)
        if m:
            sized.append((int(m.group(1)) * int(m.group(2)), n))
    if sized:
        return os.path.join(folder, max(sized)[1])
    for n in ("preview.png", "preview.jpg", "preview.jpeg", "preview.webp"):
        p = os.path.join(folder, n)
        if os.path.isfile(p):
            return p
    return None


# ---------------------------------------------------------------- previews

def build_preview(folder, layout, tile_w, tile_h, single_files, preview_format):
    """Port of loadFrames() with createPreviews == true."""
    W, H = layout.hframes * tile_w, layout.vframes * tile_h
    sheet = Image.new("RGB", (W, H))
    missing = []
    last_ok = None
    for v in range(layout.vframes):
        for h in range(layout.hframes):
            name = layout.png_name(h, v, single_files)
            path = frame_path(folder, name) if name else None
            tile = None
            if path and os.path.isfile(path):
                try:
                    with Image.open(path) as im:
                        tile = im.convert("RGB").resize((tile_w, tile_h), Image.LANCZOS)
                except Exception as e:  # unreadable file
                    log(f"cannot read {path}: {e}")
            if tile is None:
                missing.append(name or f"h={h} v={v}")
                tile = last_ok  # nearest earlier frame; the PDE left these blank
            if tile is not None:
                sheet.paste(tile, (h * tile_w, v * tile_h))
                last_ok = tile
        print(f"\r  preview row {v + 1}/{layout.vframes}", end="", file=sys.stderr)
    print(file=sys.stderr)
    if len(missing) == layout.count:
        sys.exit(f"pack360: no frame PNGs found in {folder}")
    if missing:
        log(f"{folder}: {len(missing)} frame(s) missing, filled from neighbors: "
            + ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else ""))

    fmt = preview_format
    if fmt == "auto":
        fmt = "jpg" if max(W, H) <= JPEG_MAX_SIDE else "png"
    if fmt == "jpg" and max(W, H) > JPEG_MAX_SIDE:
        log(f"preview is {W}x{H}, over the JPEG limit of {JPEG_MAX_SIDE}px; saving PNG instead")
        fmt = "png"
    out = os.path.join(folder, "preview." + fmt)
    if find_preview(folder):  # -rebuild: never overwrite the preview the Processing viewer reads
        out = os.path.join(folder, f"preview_{tile_w}x{tile_h}." + fmt)
    try:
        if fmt == "jpg":
            sheet.save(out, "JPEG", quality=95, subsampling=0)
        else:
            sheet.save(out, "PNG", compress_level=6)
        log(f"saved {out} ({W}x{H})")
    except OSError as e:
        log(f"could not save {out} ({e}); continuing without caching it")
    return sheet


BIG_SCAN = 1 << 29      # pixels in a layer above which no preview sheet is made


class FrameFile:
    """A frame that is only read from disk while it is being encoded."""

    def __init__(self, path, size):
        self.path, self.size = path, size

    def is_webp(self):
        """Already a WebP of the right size: used as it is, without a second round of compression."""
        if not self.path.endswith(".webp"):
            return False
        with Image.open(self.path) as im:
            return im.size == self.size

    def open(self):
        with Image.open(self.path) as im:
            im = im.convert("RGB")
        return im if im.size == self.size else im.resize(self.size, Image.LANCZOS)

    def save(self, out, fmt, **kw):
        self.open().save(out, fmt, **kw)


def load_layer(folder, inf, args):
    """Returns (layout, sheet, tile_w, tile_h) for one layer folder."""
    single_files = None if inf else single_axis_pngs(folder)
    preview = None if args.rebuild else find_preview(folder)
    tile_w, tile_h = args.tile or (0, 0)

    if preview:
        sheet = Image.open(preview).convert("RGB")
        W, H = sheet.size
        if inf:
            layout = Layout(inf, wrap=args.wrap)
        else:
            # Single row of tiles: frame count from -frames, else the PNGs, else the -tile aspect.
            if args.frames:
                n = args.frames
            elif single_files:
                n = len(single_files)
            else:
                aspect = (tile_w / tile_h) if args.tile else 16 / 9
                n = max(1, round(W / (H * aspect)))
                log(f"warning: {preview} has no PNGs next to it; guessing {n} frames from a "
                    f"{aspect:.2f} tile aspect. Pass -frames N if that is wrong.")
            layout = Layout(None, nframes=n, wrap=args.wrap)
        tw, th = W // layout.hframes, H // layout.vframes
        if tw * layout.hframes != W or th * layout.vframes != H:
            log(f"warning: {preview} is {W}x{H}, not an exact {layout.hframes}x{layout.vframes} grid; "
                f"using {tw}x{th} tiles")
        log(f"{folder}: using {os.path.basename(preview)} ({W}x{H}, {layout.hframes}x{layout.vframes} tiles of {tw}x{th})")
        return layout, sheet, tw, th

    if inf:
        layout = Layout(inf, wrap=args.wrap)
        probe = frame_path(folder, layout.png_name(layout.hframes // 2, layout.vframes // 2))
    else:
        if not single_files:
            sys.exit(f"pack360: {folder} has no preview image and no Frame####.png files")
        layout = Layout(None, nframes=len(single_files), wrap=args.wrap)
        probe = os.path.join(folder, single_files[0])
    if not args.tile:  # native size by default
        if not os.path.isfile(probe):
            cands = [n for n in os.listdir(folder) if n.lower().endswith(".png") and n.lower().startswith("frame")]
            probe = os.path.join(folder, cands[0]) if cands else probe
        with Image.open(probe) as im:
            tile_w, tile_h = im.size
    if inf and layout.count * tile_w * tile_h > BIG_SCAN:
        paths = [frame_path(folder, layout.png_name(h, v)) for v in range(layout.vframes) for h in range(layout.hframes)]
        gone = [os.path.basename(p) for p in paths if not os.path.isfile(p)]
        if gone:
            sys.exit(f"pack360: {folder}: {len(gone)} frame(s) missing, e.g. {', '.join(gone[:5])}")
        log(f"{folder}: {layout.hframes}x{layout.vframes} frames of {tile_w}x{tile_h} is too large for one preview "
            "image; reading the frames one by one")
        return layout, [FrameFile(p, (tile_w, tile_h)) for p in paths], tile_w, tile_h
    log(f"{folder}: building preview from PNGs ({layout.hframes}x{layout.vframes} tiles of {tile_w}x{tile_h})")
    sheet = build_preview(folder, layout, tile_w, tile_h, single_files, args.preview_format)
    return layout, sheet, tile_w, tile_h


def tiles(sheet, layout, tw, th):
    """Frames in row-major order (vertical outer, horizontal inner)."""
    for v in range(layout.vframes):
        for h in range(layout.hframes):
            yield sheet.crop((h * tw, v * th, (h + 1) * tw, (v + 1) * th))


# ---------------------------------------------------------------- angle detection

def detect_turn(frames):
    """Find how many frames make one full 360 degree turn of a single-axis scan, from image
    similarity alone. Returns (frames_per_turn as a float, frames to keep, how) or None.

    * Overshoot: if the scan went past 360, frame i matches frame i+P for every i. The
      smallest such P is one turn; the repeated frames after it are dropped.
    * Short of (or exactly) 360: the last frame is compared with the first, and the gap is
      measured in steps using how fast similarity falls off between neighboring frames.
    """
    try:
        import numpy as np
    except ImportError:
        log("numpy not installed; skipping angle detection (pip install numpy)")
        return None
    n = len(frames)
    if n < 8:
        return None
    th = []
    for t in frames:
        w = 96
        h = max(8, round(w * t.height / t.width))
        a = np.asarray(t.convert("L").resize((w, h), Image.BILINEAR), dtype=np.float32)
        a -= a.mean()                       # ignore exposure drift
        a /= a.std() + 1e-6
        th.append(a.ravel())
    f = np.stack(th)

    def offset_dist(k):                     # mean distance between frames k apart
        return float(np.mean(np.sqrt(((f[:n - k] - f[k:]) ** 2).mean(1))))

    kmax = min(n - 1, 24)
    curve = [0.0] + [offset_dist(k) for k in range(1, kmax + 1)]
    step = curve[1]

    # 1) overshoot past 360
    lo, hi = max(8, n // 4), n - 3
    if hi > lo:
        D = {P: offset_dist(P) for P in range(lo - 1, hi + 2) if 0 < P < n}
        cand = {P: v for P, v in D.items() if lo <= P <= hi}
        dmin = min(cand.values())
        if dmin <= 2.0 * step:
            P = min(p for p, v in cand.items() if v <= 1.15 * dmin and
                    v <= D.get(p - 1, 1e9) and v <= D.get(p + 1, 1e9))
            a_, b_, c_ = D.get(P - 1, D[P]), D[P], D.get(P + 1, D[P])
            den = max(a_, c_) - b_
            frac = 0.5 * (a_ - c_) / den if den > 1e-9 else 0.0
            per = P + max(-0.5, min(0.5, frac))
            return per, min(n, int(round(per))), f"scan overshoots 360 degrees; frame {P + 1} repeats frame 1"

    # 2) last frame against the first
    g = float(np.sqrt(((f[-1] - f[0]) ** 2).mean()))
    for k in range(1, kmax + 1):
        if curve[k] >= g:
            gap = (k - 1) + (g - curve[k - 1]) / max(curve[k] - curve[k - 1], 1e-9)
            if gap < 0.5:   # last frame is (nearly) the first again: drop the duplicate
                return float(n - 1), n - 1, "last frame repeats the first; dropped it"
            return (n - 1) + gap, n, f"scan stops {gap:.1f} steps short of 360 degrees"
    return None


# ---------------------------------------------------------------- encoders

def encode_images(frames, fmt, quality):
    def encode(t):
        if fmt == "webp" and isinstance(t, FrameFile) and t.is_webp():
            with open(t.path, "rb") as f:
                return f.read()
        b = io.BytesIO()
        if fmt == "jpg":
            t.save(b, "JPEG", quality=quality, subsampling=0 if quality >= 95 else 2)
        else:
            t.save(b, "WEBP", quality=quality, method=6)
        return b.getvalue()

    with ThreadPoolExecutor() as pool:        # Pillow releases the GIL while encoding
        return {"images": list(pool.map(encode, frames))}


def h264_codec_string(data):
    i = 0
    while True:
        i = data.find(b"\x00\x00\x01", i)
        if i < 0 or i + 6 > len(data):
            return "avc1.64001f"
        if data[i + 3] & 0x1F == 7:  # SPS
            return "avc1.%02x%02x%02x" % (data[i + 4], data[i + 5], data[i + 6])
        i += 3


def encode_h264(frames, tw, th, crf, gop):
    import av  # PyAV
    ew, eh = tw + (tw & 1), th + (th & 1)  # 4:2:0 needs even sizes
    buf = io.BytesIO()
    out = av.open(buf, "w", format="h264")
    st = out.add_stream("libx264", rate=30)
    cc = st.codec_context
    cc.width, cc.height, cc.pix_fmt = ew, eh, "yuv420p"
    cc.options = {
        "crf": str(crf), "preset": "veryslow", "g": str(gop), "keyint_min": str(gop),
        "sc_threshold": "0", "bf": "0", "profile": "high",
        "x264-params": "repeat-headers=1:colorprim=bt709:transfer=bt709:colormatrix=bt709",
    }
    chunks, keys = [], []

    def take(packets):
        for p in packets:
            chunks.append(bytes(p))
            keys.append(1 if p.is_keyframe else 0)

    for t in frames:
        if isinstance(t, FrameFile):
            t = t.open()
        if (ew, eh) != (tw, th):
            pad = Image.new("RGB", (ew, eh))
            pad.paste(t, (0, 0))
            t = pad
        vf = av.VideoFrame.from_image(t).reformat(format="yuv420p", dst_colorspace="ITU709")
        take(st.encode(vf))
    take(st.encode())
    out.close()
    blob = b"".join(chunks)
    offsets = [0]
    for c in chunks:
        offsets.append(offsets[-1] + len(c))
    return {
        "codec": h264_codec_string(blob), "codedWidth": ew, "codedHeight": eh,
        "keys": keys, "offsets": offsets, "data": base64.b64encode(blob).decode("ascii"),
    }


# ---------------------------------------------------------------- main

def parse_args(argv):
    ap = argparse.ArgumentParser(
        prog="pack360.py",
        description="Package specimen scan folders (one per layer) into a single HTML5 viewer.")
    ap.add_argument("layers", nargs="+", help="layer folders, in display order, or a parent folder to "
                                              "search for subfolders containing scan.inf")
    ap.add_argument("-inf_location", default=None, help="folder containing scan.inf, or the file itself "
                    "(default: the first layer's scan.inf, then ./scan.inf)")
    ap.add_argument("-out", default="3dviewer.html", help="output HTML file (default: 3dviewer.html)")
    ap.add_argument("-split", default=None, metavar="DIR",
                    help="for big scans: keep the frames out of the page, one file per layer and row in DIR, "
                         "loaded when needed (then the page has to be on a web server)")
    ap.add_argument("-codec", choices=("webp", "jpg", "h264"), default="webp")
    ap.add_argument("-quality", type=int, default=None,
                    help="h264: CRF, lower is better (default 12). jpg/webp: 1-100 (default 90)")
    ap.add_argument("-gop", type=int, default=0, help="h264 keyframe interval (default: one row, max 32)")
    ap.add_argument("-labels", default=None, help="comma-separated layer names (default: folder names)")
    ap.add_argument("-title", default=None, help="page title")
    ap.add_argument("-links", default=None,
                    help='links to other viewer pages, shown top left: "Seedling=index.html,Flower=flower.html"')
    ap.add_argument("-menu", default=None, metavar="JS",
                    help="address of a script with a site-wide menu, loaded by the page (this site: views.js); it replaces -links, "
                         "which stay as a fallback")
    ap.add_argument("-tile", default=None, help="tile size when building a preview, WxH "
                                                "(default: native PNG size; 320x180 matches the 2018 viewer)")
    ap.add_argument("-rebuild", action="store_true", help="rebuild the preview from the PNGs even if one exists "
                    "(saved as preview_WxH.jpg/png; the existing preview is left untouched)")
    ap.add_argument("-frames", type=int, default=0,
                    help="single-axis scans with only a preview image: number of frames in it")
    ap.add_argument("-frames360", type=float, default=0,
                    help="frames per full turn, skipping angle detection. With a scan.inf: its horizontal "
                         "numbers are frame numbers, this many to a turn")
    ap.add_argument("-ring_elev", type=float, default=None, metavar="DEG",
                    help="the rows are rings around a turntable: camera elevation in degrees at vertical angle 0. "
                         "VR then keeps true depth and an upright picture on the high rings, and moving the "
                         "head up or down changes ring")
    ap.add_argument("-noautoangle", action="store_true", help="single-axis scans: don't detect the angles; "
                                                               "assume the frames span exactly 360 degrees")
    ap.add_argument("-stereo_deg", type=float, default=4.0,
                    help="VR: angle between the left- and right-eye photos (default 4; negative swaps)")
    ap.add_argument("-head_frames", type=int, default=48,
                    help="VR: head tracking range in frames (default 48, i.e. +/-24; 0 turns it off)")
    ap.add_argument("-head_forward", action="store_true",
                    help="VR: start with head tracking not reversed (default is reversed; the panel cycles it)")
    ap.add_argument("-noswap", action="store_true",
                    help="VR: start with the eyes not swapped (default is swapped; the panel toggles it)")
    ap.add_argument("-flip_order", action="store_true",
                    help="reverse the frame order (for a scan that turned the other way)")
    ap.add_argument("-reverse", action="store_true", help="reverse the horizontal drag/arrow direction")
    ap.add_argument("-reverse_v", action="store_true", help="reverse the vertical drag/arrow direction")
    ap.add_argument("-preview_format", choices=("auto", "jpg", "png"), default="auto",
                    help="format of a newly built preview (auto: jpg unless over the JPEG size limit)")
    w = ap.add_mutually_exclusive_group()
    w.add_argument("-wrap", dest="wrap", action="store_true", default=None,
                   help="horizontal axis wraps around (default: on for 360 scans)")
    w.add_argument("-nowrap", dest="wrap", action="store_false")
    a = ap.parse_args(argv)
    if a.tile:
        try:
            tw, th = (int(x) for x in a.tile.lower().split("x"))
        except ValueError:
            ap.error("-tile must look like 320x180")
        a.tile = (tw, th)
    for f in a.layers:
        if not os.path.isdir(f):
            ap.error(f"not a folder: {f}")
    return a


def layer_inf(folder, inf, forced):
    """Layers may be built differently: a layer's own scan.inf counts, and a folder of plain
    Frame####.png is a single sweep even when other layers have several rings."""
    own = os.path.join(folder, "scan.inf")
    if os.path.isfile(own) and not forced:
        return read_inf(own)
    if inf and not find_preview(folder) and single_axis_pngs(folder):
        return None
    return inf


def set_angles(layout, frames, inf, args, earlier):
    """Fills in the layout's angles and returns the frames to keep, in viewing order."""
    hf, vf = layout.hframes, layout.vframes
    if args.flip_order:  # scan turned the other way: reverse the horizontal order within each row
        frames = [frames[v * hf + h] for v in range(vf) for h in reversed(range(hf))]
        log("frame order reversed (-flip_order)")
    if inf:
        if args.frames360:  # rings: the horizontal numbers in scan.inf are frame numbers, not degrees
            layout.set_turn(args.frames360, hf, True if args.wrap is None else args.wrap)
            log(f"angles: {360 / args.frames360:.3f} deg/frame (from -frames360)")
        return frames
    same = [e for e in earlier if e.vframes == 1 and e.source_frames == hf]
    if same:  # layers of one scan share the angles found for the first
        layout.hframes, layout.wrap, layout.h_angles = same[0].hframes, same[0].wrap, same[0].h_angles
        layout.source_frames = hf
        return frames[:layout.hframes]
    if args.frames360:
        res = (args.frames360, min(hf, int(round(args.frames360))), "from -frames360")
    elif args.noautoangle:
        res = (float(hf), hf, "assumed (-noautoangle)")
    else:
        res = detect_turn(frames)
    if res:
        per, keep, how = res
        layout.set_turn(per, keep, True if args.wrap is None else args.wrap)
        log(f"angles: {per:.2f} frames per 360 degrees = {360 / per:.3f} deg/frame ({how}); "
            f"using {keep} of {hf} frames")
    else:
        layout.set_turn(float(hf), hf, False if args.wrap is None else args.wrap)
        log("angles: could not find a full turn in the images; showing the frames as "
            f"{360 / hf:.3f} deg/frame without wrap-around (use -frames360 or -wrap to override)")
    layout.source_frames = hf
    return frames[:layout.hframes]


def write_rings(images, hf, vf, args, name):
    """-split: the frames of each row go into one file that the page loads when it is needed."""
    folder = os.path.join(args.split, name)
    os.makedirs(folder, exist_ok=True)
    urls, sizes = [], []
    for v in range(vf):
        row = images[v * hf:(v + 1) * hf]
        # an image extension, because servers that gzip unknown types (GitHub Pages) then break byte ranges
        path = os.path.join(folder, f"row{v:02d}.{args.codec}")
        with open(path, "wb") as f:
            f.write(b"".join(row))
        # the version keeps a browser from cutting a new page's pictures out of an old file it still has
        urls.append(os.path.relpath(path, os.path.dirname(os.path.abspath(args.out))).replace(os.sep, "/")
                    + f"?v={zlib.crc32(b''.join(row)):08x}")
        sizes.append([len(x) for x in row])
    log(f"wrote {vf} file(s) to {folder} ({sum(map(sum, sizes)) / 1e6:.1f} MB)")
    return {"rows": urls, "sizes": sizes}


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])

    args.layers = expand_layers(args.layers)
    inf_path = find_inf(args.inf_location, args.layers)
    inf = read_inf(inf_path) if inf_path else None
    if inf:
        log(f"scan layout from {inf_path}")
    else:
        log("no scan.inf found: assuming a single-axis 360 degree sweep of Frame####.png")
    if args.split and args.codec == "h264":
        sys.exit("pack360: -split works with -codec webp or jpg")

    if args.codec == "h264":
        try:
            import av  # noqa: F401
        except ImportError:
            sys.exit("pack360: -codec h264 needs PyAV:  pip install av   (or use -codec jpg)")

    labels = [s.strip() for s in args.labels.split(",")] if args.labels else []
    layers_out, layouts = [], []
    for i, folder in enumerate(args.layers):
        own = layer_inf(folder, inf, args.inf_location)
        layout, sheet, tw, th = load_layer(folder, own, args)
        frames = sheet if isinstance(sheet, list) else list(tiles(sheet, layout, tw, th))
        del sheet
        frames = set_angles(layout, frames, own, args, layouts)
        hf, vf = layout.hframes, layout.vframes
        name = labels[i] if i < len(labels) and labels[i] else os.path.basename(os.path.normpath(folder))
        log(f"encoding layer '{name}' ({hf}x{vf} frames of {tw}x{th}, {args.codec})")
        if args.codec == "h264":
            gop = args.gop or min(hf, 32)
            enc = encode_h264(frames, tw, th, args.quality if args.quality is not None else 12, gop)
            enc["gop"] = gop
        else:
            enc = encode_images(frames, args.codec, args.quality if args.quality is not None else 90)
            if args.split:
                enc = write_rings(enc["images"], hf, vf, args, f"{i + 1}_" + re.sub(r"\W+", "_", name.lower()).strip("_"))
            else:
                enc["images"] = [base64.b64encode(x).decode("ascii") for x in enc["images"]]
        enc.update(name=name, hframes=hf, vframes=vf, width=tw, height=th, wrap=layout.wrap,
                   hAngles=layout.h_angles, vAngles=layout.v_angles)
        layers_out.append(enc)
        layouts.append(layout)

    # The viewer steps through the angles of the layer with the most frames; the others show their nearest frame.
    main_ = layers_out[max(range(len(layouts)), key=lambda i: layouts[i].count)]
    hf, vf, tw, th = (main_[k] for k in ("hframes", "vframes", "width", "height"))

    title = args.title or os.path.splitext(os.path.basename(args.out))[0]
    manifest = {
        "title": title, "codec": args.codec, "mime": {"jpg": "image/jpeg", "webp": "image/webp"}.get(args.codec),
        "hframes": hf, "vframes": vf, "width": tw, "height": th, "wrap": main_["wrap"],
        "reverse": args.reverse, "reverseV": args.reverse_v, "stereoDeg": args.stereo_deg, "links": _parse_links(args.links, args.out), "swapEyes": not args.noswap, "headFrames": max(0, args.head_frames), "headReverse": not args.head_forward, "ringElev": args.ring_elev, "ringRoll": 1 if args.flip_order else -1,
        "hAngles": main_["hAngles"], "vAngles": main_["vAngles"], "layers": layers_out,
    }
    payload = json.dumps(manifest, separators=(",", ":")).replace("</", "<\\/")
    html = VIEWER_HTML.replace("__TITLE__", _html_escape(title)).replace("__MENU__", f'<script src="{_html_escape(args.menu)}"></script>\n' if args.menu else "").replace("__DATA__", payload)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    log(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB, {len(layers_out)} layer(s), "
        f"{hf}x{vf} frames of {tw}x{th})")


def _parse_links(spec, out):
    links = []
    for part in (spec or "").split(","):
        if "=" in part:
            label, url = (x.strip() for x in part.split("=", 1))
            links.append({"label": label, "url": url,
                          "here": os.path.basename(url) == os.path.basename(out)})
    return links


def _html_escape(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------- viewer

VIEWER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; background: #111; color: #eee;
    font: 14px/1.3 system-ui, -apple-system, "Segoe UI", sans-serif; overflow: hidden; }
  #stage { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    touch-action: none; cursor: grab; user-select: none; -webkit-user-select: none; }
  #stage.dragging { cursor: grabbing; }
  canvas { display: block; max-width: 100%; max-height: 100%; }
  #layers { position: fixed; top: 10px; right: 10px; display: flex; flex-direction: column; gap: 6px; }
  #layers button { font: inherit; color: #eee; background: rgba(60,60,60,.55); border: 1px solid #777;
    border-radius: 6px; padding: 7px 12px; min-width: 96px; text-align: left; cursor: pointer; }
  #layers button.on { border: 2px solid #e33; background: rgba(160,20,20,.35); }
  #nav { position: fixed; top: 10px; left: 10px; display: flex; flex-wrap: wrap; gap: 6px; max-width: 60%; }
  #nav a { color: #ddd; text-decoration: none; background: rgba(60,60,60,.55); border: 1px solid #666;
    border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  #nav a.here { border-color: #e33; color: #fff; }
  #hud { position: fixed; left: 10px; bottom: 10px; font: 12px ui-monospace, Menlo, Consolas, monospace;
    color: #bbb; background: rgba(0,0,0,.45); padding: 4px 8px; border-radius: 4px; pointer-events: none; }
  #vr { position: fixed; right: 10px; bottom: 10px; display: none; font: 600 16px system-ui, sans-serif;
    color: #fff; background: #2a6df4; border: 0; border-radius: 8px; padding: 12px 20px; cursor: pointer; }
  #msg { position: fixed; left: 50%; top: 50%; transform: translate(-50%,-50%); max-width: 80%;
    text-align: center; color: #ccc; }
</style>
</head>
<body>
<div id="stage"><canvas id="view"></canvas></div>
<div id="layers"></div>
<nav id="nav"></nav>
<div id="hud"></div>
<div id="msg">Loading…</div>
<button id="vr">Enter VR</button>
__MENU__<script type="application/json" id="scan">__DATA__</script>
<script>
"use strict";
const S = JSON.parse(document.getElementById("scan").textContent);
const H = S.hframes, V = S.vframes;     // the grid of the layer with the most frames
for (const L of S.layers) {              // which column and row of layer L is nearest to each of ours
  const near = (as, a, turn) => {
    let best = 0, bd = Infinity;
    as.forEach((x, i) => { let d = Math.abs(x - a); if (turn) d = Math.min(d % 360, 360 - d % 360); if (d < bd - 1e-9) { bd = d; best = i; } });
    return best;
  };
  const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  L.n = L.hframes * L.vframes;
  L.col = S.hAngles.map((a, i) => same(L.hAngles, S.hAngles) ? i : near(L.hAngles, a, L.wrap));
  L.row = S.vAngles.map((a, i) => same(L.vAngles, S.vAngles) ? i : near(L.vAngles, a, false));
  L.snap = L.row.map((r, i) => {         // our row that shows row r of this layer best, nearest to i
    const err = j => Math.abs(S.vAngles[j] - L.vAngles[r]);
    return S.vAngles.reduce((b, _, j) => L.row[j] === r && (err(j) < err(b) - 1e-9 || L.row[b] !== r) ? j : b, i);
  });
}
const frameOf = (layer, h, v) => { const L = S.layers[layer]; return L.row[v] * L.hframes + L.col[h]; };
const KEY = 1e6;                         // cache key: layer * KEY + frame
const canvas = document.getElementById("view"), ctx = canvas.getContext("2d");
const hud = document.getElementById("hud"), msg = document.getElementById("msg");
const stage = document.getElementById("stage");
const state = { layer: 0, h: Math.floor(H / 2), v: Math.floor(V / 2) };
window.viewerStatus = "loading"; // read by tests

function b64bytes(s) {
  const bin = atob(s), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return u;
}

// ---- unpacked pictures, kept in memory
// Everything is loaded at launch and unpacked in this order until the memory budget is full: the
// pictures next to the current view, the same view in the other layers, the current ring and two rings
// above and below, the rest of the current layer, then the other layers.
// A lossy WebP or JPEG holds its colour at half resolution (I420). Pictures stay in that form where the
// browser can hand it over (ImageDecoder): 1.5 bytes a pixel instead of 4, with nothing lost. Lossless
// pictures have no such form and take the full 4.
const MOBILE = /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || (/Mac/.test(navigator.platform) && navigator.maxTouchPoints > 1);
const HEADSET = /OculusBrowser|Quest/i.test(navigator.userAgent);
const PHONE = MOBILE && !HEADSET;        // phones and tablets: the system closes a page that takes too much
// How often this tab has died with the viewer open: the mark is taken away when a page is left normally.
const CRASHES = (() => {
  try {
    const s = sessionStorage, open = "viewer-open", count = "viewer-crashes";
    const n = (+s.getItem(count) || 0) + (s.getItem(open) ? 1 : 0), mark = on => on ? s.setItem(open, "1") : s.removeItem(open);
    s.setItem(count, n); mark(true);
    addEventListener("pagehide", () => mark(false));
    addEventListener("pageshow", () => mark(true));
    document.addEventListener("visibilitychange", () => mark(!document.hidden || !!xr));
    return Math.min(n, 3);
  } catch (e) { return 0; }
})();
const LEAN = PHONE || CRASHES > 0;       // keep only the files of nearby rings, and hold the budget strictly
const BUDGET = (HEADSET ? 1000e6 : PHONE ? 160e6 : (navigator.deviceMemory || 4) >= 8 ? 2400e6 : 1000e6) / 2 ** CRASHES;   // bytes
const FILES = LEAN ? 60e6 / 2 ** CRASHES : Infinity;                // bytes of compressed ring files
const PARALLEL = PHONE ? 2 : 4;          // pictures unpacked at the same time
const bytesOf = L => L.width * L.height * (L.i420 ? 1.5 : 4);       // one unpacked picture of a layer
// The current ring and two above and below always have to fit, whatever their form (not where memory is short).
const budget = () => { if (LEAN) return BUDGET; const L = S.layers[focus.layer]; return Math.max(BUDGET, 1.08 * Math.min(5, L.vframes) * L.hframes * bytesOf(L)); };
let held = 0;                            // bytes in the cache
const cache = new Map();                 // key -> { w, h, buf (I420) } or { w, h, bmp }
const spare = [];                        // buffers of dropped pictures, used again
const peek = (layer, i) => cache.get(layer * KEY + i);

// How far picture i of a layer is from the view in focus; smaller is unpacked earlier and dropped later.
const focus = { layer: 0, h: 0, v: 0 };
const NEAR = 24, RING = 32, OTHER = 1e5;
function costOf(current, dh, dv) {       // null = one of the far ones, see farCost
  const d = Math.abs(dh) + RING * Math.abs(dv);
  if (current) return d <= NEAR ? d : Math.abs(dv) <= 2 ? 100 + d : null;
  return dv === 0 && Math.abs(dh) <= 12 ? 50 + Math.abs(dh) : null;
}
// Far pictures count by ring and by their own column, not by the column in view. Otherwise every
// sideways step would swap some of them for others.
const farCost = (current, c, dv, n) => (current ? 1000 : OTHER) + RING * Math.abs(dv) + c / n;
function rank(k) {
  const l = Math.floor(k / KEY), i = k % KEY, L = S.layers[l], HL = L.hframes;
  let dh = i % HL - L.col[focus.h];
  if (L.wrap) dh -= HL * Math.round(dh / HL);
  const dv = Math.floor(i / HL) - L.row[focus.v], here = l === focus.layer;
  return costOf(here, dh, dv) ?? farCost(here, i % HL, dv, HL);
}
function stepsOf(L, current) {           // [cost, dv, dh, null] near a view and [cost, dv, null, column] far off, cheapest first
  const name = current ? "stepsHere" : "stepsOther";
  if (L[name]) return L[name];
  const out = [], n = L.hframes, lo = L.wrap ? -Math.floor((n - 1) / 2) : 1 - n, hi = L.wrap ? Math.floor(n / 2) : n - 1;
  for (let dv = 1 - L.vframes; dv < L.vframes; dv++) {
    for (let dh = lo; dh <= hi; dh++) { const cost = costOf(current, dh, dv); if (cost !== null) out.push([cost, dv, dh, null]); }
    if (!current || Math.abs(dv) > 2) for (let c = 0; c < n; c++) out.push([farCost(current, c, dv, n), dv, null, c]);
  }
  return L[name] = out.sort((a, b) => a[0] - b[0]);
}
function* plan() {                       // keys in the order to unpack them
  const lists = S.layers.map((L, l) => ({ L, l, steps: stepsOf(L, l === focus.layer), at: 0 }));
  lists.sort((a, b) => (b.l === focus.layer) - (a.l === focus.layer));
  for (;;) {
    let best = null;
    for (const q of lists) if (q.at < q.steps.length && (!best || q.steps[q.at][0] < best.steps[best.at][0])) best = q;
    if (!best) return;
    const { L, l } = best, [, dv, dh, column] = best.steps[best.at++], r = L.row[focus.v] + dv;
    let c = dh === null ? column : L.col[focus.h] + dh;
    if (L.wrap) c = (c % L.hframes + L.hframes) % L.hframes;
    if (r >= 0 && r < L.vframes && c >= 0 && c < L.hframes) yield l * KEY + r * L.hframes + c;
  }
}
let todo = null, planned = 0, unpacking = 0, later = 0;
function setFocus(layer, h, v) {
  if (todo && focus.layer === layer && focus.h === h && focus.v === v) return;
  const moved = focus.layer !== layer || focus.v !== v;
  Object.assign(focus, { layer, h, v });
  if (moved) loadRows();
  replan();
}
function replan() { todo = plan(); planned = 0; unpackMore(); }        // planned = bytes
function unpackMore() {
  clearTimeout(later);
  if (!todo || !sources) return;
  const room = budget();
  for (let n = 0; unpacking < PARALLEL && planned < room; n++) {
    if (n === 400) { later = setTimeout(unpackMore, 4); return; }   // in small bites, VR has 14 ms a frame
    const { value: k, done } = todo.next();
    if (done) { todo = { next: () => ({ done: true }) }; return; }
    const l = Math.floor(k / KEY), i = k % KEY;
    planned += bytesOf(S.layers[l]);
    if (cache.has(k) || !sources[l].ready(i)) continue;
    unpacking++;
    sources[l].get(i).finally(() => { unpacking--; unpackMore(); });
  }
}
const sizeOf = p => p.buf ? p.buf.length : p.w * p.h * 4;
function drop(k) {
  const p = cache.get(k);
  held -= sizeOf(p);
  if (p.bmp) p.bmp.close(); else if (spare.length < 64) spare.push(p.buf);
  cache.delete(k);
}
function cachePut(k, p) {
  if (cache.has(k)) drop(k);
  cache.set(k, p);
  held += sizeOf(p);
  const room = budget();
  if (held > room * 1.05) {              // drop the farthest ones, never one that is planned
    const far = [...cache.keys()].map(q => [rank(q), q]).sort((a, b) => b[0] - a[0]);
    for (const [, q] of far) { if (held <= room) break; drop(q); }
  }
}

async function unpack(bytes, L) {
  if (L.i420) {
    const dec = new ImageDecoder({ data: bytes, type: S.mime });
    try {
      const { image } = await dec.decode(), w = L.width, h = L.height;
      try {
        if (image.format === "I420") {
          const cw = (w + 1) >> 1, ch = (h + 1) >> 1, size = w * h + 2 * cw * ch;
          const at = spare.findIndex(b => b.length === size), buf = at >= 0 ? spare.splice(at, 1)[0] : new Uint8Array(size);
          await image.copyTo(buf, { layout: [{ offset: 0, stride: w }, { offset: w * h, stride: cw }, { offset: w * h + cw * ch, stride: cw }] });
          L.color = L.color || image.colorSpace.toJSON();
          return { w, h, buf, color: L.color };
        }
      } finally { image.close(); }
    } finally { dec.close(); }
  }
  return { w: L.width, h: L.height, bmp: await createImageBitmap(new Blob([bytes], { type: S.mime })) };
}
function paint(p) {                      // draw a picture on the page's canvas
  if (p.bmp) { ctx.drawImage(p.bmp, 0, 0, canvas.width, canvas.height); return; }
  const f = new VideoFrame(p.buf, { format: "I420", codedWidth: p.w, codedHeight: p.h, timestamp: 0, colorSpace: p.color });
  ctx.drawImage(f, 0, 0, canvas.width, canvas.height);
  f.close();
}
async function startUnpacking() {        // find out per layer which form this browser can keep
  if (S.codec === "h264" || !("ImageDecoder" in window) || !("VideoFrame" in window)) return;
  await Promise.all(S.layers.map(async L => {
    try {
      const u = L.rows ? await rowBytes(L, 0, false) : b64bytes(L.images[0]);
      L.i420 = true;
      const p = await unpack(u, L);
      L.i420 = !!p.buf && p.color.matrix === "smpte170m";   // the colours the VR shader converts
      if (L.i420) new VideoFrame(p.buf, { format: "I420", codedWidth: p.w, codedHeight: p.h, timestamp: 0, colorSpace: p.color }).close();
    } catch (e) { L.i420 = false; }
  }));
}
// The unpacked picture nearest to one that is not ready yet (same ring first), so that the view keeps
// moving instead of standing still. `hs` are
// frames that must all be there (the two eyes); they move together.
function nearestReady(layer, hs, v, reach = 16) {
  for (const dv of [0, -1, 1, -2, 2]) {
    if (v + dv < 0 || v + dv >= V) continue;
    for (let n = 0; n <= 2 * reach; n++) {
      const s = n % 2 ? (n + 1) / 2 : -n / 2, at = hs.map(h => S.wrap ? ((h + s) % H + H) % H : h + s);
      if (at.every(h => h >= 0 && h < H && peek(layer, frameOf(layer, h, v + dv)))) return { hs: at, v: v + dv, exact: n === 0 && dv === 0 };
    }
  }
  return null;
}

// ---- pictures kept outside the page (-split): one file per row, all loaded into memory at launch
// (LEAN: only those near the view, up to FILES bytes). Until a row has arrived, a picture that is needed right now is asked for on its own.
const rowData = new Map(), rowLoading = new Map();
function wantedRows() {                  // rows to have in memory: current layer first, rings nearest to the view first
  const all = [];
  S.layers.forEach((L, l) => (L.rows || []).forEach((url, r) =>
    all.push({ L, r, url, cost: (l === focus.layer ? 0 : LEAN ? 2.5 : 100) + Math.abs(r - L.row[focus.v]) })));
  all.sort((a, b) => a.cost - b.cost);
  if (FILES === Infinity) return all;
  let bytes = 0;
  return all.filter(({ L, r }, i) => (bytes += L.sizes[r].reduce((a, b) => a + b, 0)) <= FILES || i === 0);
}
function loadedPart() {
  const rows = wantedRows(), have = rows.filter(w => rowData.has(w.url)).length;
  return have < rows.length ? `   loading ${Math.floor(100 * have / rows.length)}%` : "";
}
function loadRow(L, r) {
  const url = L.rows[r];
  if (rowData.has(url)) return Promise.resolve(rowData.get(url));
  if (!rowLoading.has(url)) rowLoading.set(url, fetch(url).then(x => {
    if (!x.ok) throw new Error(url + ": " + x.status);
    return x.arrayBuffer();
  }).then(b => { rowData.set(url, b); replan(); return b; }).finally(() => rowLoading.delete(url)));
  return rowLoading.get(url);
}
async function rowBytes(L, i, wholeRow = true) {
  const r = Math.floor(i / L.hframes), c = i % L.hframes, url = L.rows[r], size = L.sizes[r][c];
  if (!L.starts) L.starts = L.sizes.map(s => { let t = 0; return s.map(n => (t += n) - n); });
  const from = L.starts[r][c], cut = b => new Uint8Array(b, from, size);
  if (rowData.has(url)) return cut(rowData.get(url));
  const whole = () => loadRow(L, r).then(cut);
  const one = () => fetch(url, { headers: { Range: `bytes=${from}-${from + size - 1}` } })
    .then(x => x.status === 206 ? x.arrayBuffer() : Promise.reject(new Error("no ranges")))
    .then(b => new Uint8Array(b));
  return wholeRow && !LEAN ? Promise.any([whole(), one()]) : one().catch(whole);
}
const failed = new Map();
let rowSlots = 0;                        // free slots for downloads, set at launch
function loadRows() {
  const rows = wantedRows();
  if (LEAN) { const keep = new Set(rows.map(w => w.url)); for (const url of [...rowData.keys()]) if (!keep.has(url)) rowData.delete(url); }
  for (const { L, r, url } of rows) {
    if (!rowSlots) return;
    if (rowData.has(url) || rowLoading.has(url) || failed.get(url) >= 4) continue;
    rowSlots--;
    loadRow(L, r).catch(e => {
      console.warn(e); failed.set(url, (failed.get(url) || 0) + 1);
      return new Promise(ok => setTimeout(ok, 1500));
    }).then(() => { rowSlots++; updateHud(); loadRows(); });
  }
}

// ---- sources: per-frame images or an H.264 stream decoded with WebCodecs
function imageSource(L, li) {
  const pending = new Map();
  return {
    ready: i => !L.rows || rowData.has(L.rows[Math.floor(i / L.hframes)]),
    get(i) {
      const k = li * KEY + i, hit = cache.get(k);
      if (hit) return Promise.resolve(hit);
      if (pending.has(i)) return pending.get(i);
      const p = Promise.resolve(L.rows ? rowBytes(L, i) : b64bytes(L.images[i]))
        .then(u => unpack(u, L))
        .then(b => { cachePut(k, b); return b; }, e => { console.error(e); return null; })
        .finally(() => pending.delete(i));
      pending.set(i, p);
      return p;
    }
  };
}

function h264Source(L, li) {
  const N = L.n;
  const data = b64bytes(L.data), off = L.offsets, keys = L.keys;
  const gopStart = new Int32Array(N);
  for (let i = 0, k = 0; i < N; i++) { if (keys[i]) k = i; gopStart[i] = k; }
  const gopEnd = s => { let e = s + 1; while (e < N && !keys[e]) e++; return e; };
  const pendingGop = new Map();
  let chain = Promise.resolve(), dec = null, outs = [];
  function decoder() {
    if (dec && dec.state === "configured") return dec;
    dec = new VideoDecoder({
      output: f => outs.push(f),
      error: e => { console.error(e); setMsg("Video decode error: " + e.message); }
    });
    dec.configure({ codec: L.codec, codedWidth: L.codedWidth, codedHeight: L.codedHeight,
                    optimizeForLatency: true });
    return dec;
  }
  function decodeGop(s) {
    if (pendingGop.has(s)) return pendingGop.get(s);
    const p = chain = chain.then(async () => {
      const e = gopEnd(s), d = decoder();
      outs = [];
      for (let i = s; i < e; i++)
        d.decode(new EncodedVideoChunk({ type: keys[i] ? "key" : "delta", timestamp: i,
                                         data: data.subarray(off[i], off[i + 1]) }));
      await d.flush();
      const frames = outs; outs = [];
      for (const f of frames) {
        const i = f.timestamp;
        const b = await createImageBitmap(f, 0, 0, L.width, L.height);
        f.close();
        cachePut(li * KEY + i, { w: L.width, h: L.height, bmp: b });
      }
    }).catch(e => { console.error(e); }).finally(() => pendingGop.delete(s));
    pendingGop.set(s, p);
    return p;
  }
  return {
    ready: () => true,
    async get(i) {
      const k = li * KEY + i;
      let b = cache.get(k);
      if (b) return b;
      await decodeGop(gopStart[i]);
      return cache.get(k);
    }
  };
}

// ---- drawing
function fit() {
  const dpr = window.devicePixelRatio || 1;
  const sc = Math.min(window.innerWidth / S.width, window.innerHeight / S.height);
  const cw = Math.max(1, Math.round(S.width * sc)), ch = Math.max(1, Math.round(S.height * sc));
  canvas.style.width = cw + "px"; canvas.style.height = ch + "px";
  canvas.width = Math.round(cw * dpr); canvas.height = Math.round(ch * dpr);
  ctx.imageSmoothingQuality = "high";
  if (sources) show();
}
let want = 0, hudText = "";
function updateHud() { hud.textContent = hudText + loadedPart(); }
async function show() {
  const tok = ++want, { layer, h, v } = state, L = S.layers[layer], idx = frameOf(layer, h, v);
  const HL = L.hframes, VL = L.vframes, hl = idx % HL, vl = Math.floor(idx / HL);
  hudText = `${L.name}   h ${(+L.hAngles[hl]).toFixed(1)}°` + (V > 1 ? `   v ${L.vAngles[vl]}°` : "")
          + `   [${hl + 1}/${HL}${VL > 1 ? `, ${vl + 1}/${VL}` : ""}]` + (V > 1 && VL === 1 ? "   one height only" : "");
  updateHud();
  if (!xr) setFocus(layer, h, v);
  let p = peek(layer, idx);
  if (!p) {
    const near = nearestReady(layer, [h], v);
    if (near) paint(peek(layer, frameOf(layer, near.hs[0], near.v)));
    p = await sources[layer].get(idx);
    if (tok !== want) return;
    p = peek(layer, idx);                  // (gone again if the view has moved far away meanwhile)
    if (!p) return;
  }
  paint(p);
  if (window.viewerStatus !== "ready") { window.viewerStatus = document.body.dataset.status = "ready"; msg.style.display = "none"; }
  writeHash();
}
function setMsg(t) { msg.textContent = t; msg.style.display = "block"; window.viewerStatus = document.body.dataset.status = "error: " + t; }

// ---- state changes
function setH(h) { state.h = S.wrap ? ((h % H) + H) % H : Math.max(0, Math.min(H - 1, h)); }
function setV(v) {                       // only to rows that the current layer has
  const s = S.layers[state.layer].snap;
  state.v = s[Math.max(0, Math.min(V - 1, v))];
}
function setLayer(l) {
  if (l < 0 || l >= S.layers.length) return;
  // A layer without the current ring (a scan taken at one height): move there ring by ring in the
  // layer on show, then switch where the two views match, instead of jumping.
  const goal = S.layers[l].snap[state.v], tok = ++switching;
  if (goal !== state.v && l !== state.layer && sources) {
    mark(l);
    const step = () => {
      if (tok !== switching) return;
      const before = state.v;
      setV(state.v + Math.sign(goal - state.v));
      if (state.v === goal || state.v === before) { state.v = goal; show().then(() => setTimeout(() => { if (tok === switching) finish(); }, 60)); return; }
      show().then(() => setTimeout(step, 30));
    };
    const finish = finishSwitch = () => { switching++; finishSwitch = null; state.v = goal; state.layer = l; show(); };
    step();
    return;
  }
  finishSwitch = null;
  state.layer = l;
  mark(l);
  show();
}
let switching = 0, finishSwitch = null;   // set while gliding to another layer's ring
function mark(l) {
  [...document.querySelectorAll("#layers button")].forEach((b, i) => b.classList.toggle("on", i === l));
}
function writeHash() {
  const s = `#l=${state.layer}&h=${state.h}&v=${state.v}`;
  if (location.hash !== s) history.replaceState(null, "", s);
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.has("h")) setH(+p.get("h") | 0);
  if (p.has("l")) state.layer = Math.max(0, Math.min(S.layers.length - 1, +p.get("l") | 0));
  setV(p.has("v") ? +p.get("v") | 0 : state.v);
}

// ---- input: drag (mouse, touch, pen), arrow keys, number keys
// Dragging across the whole picture sweeps the whole axis, as in the 2018 viewer,
// but relative to where the drag starts so the view never jumps.
let drag = null;
const HS = S.reverse ? -1 : 1, VS = S.reverseV ? -1 : 1;
stage.addEventListener("pointerdown", e => {
  if (e.button !== 0) return;
  stage.setPointerCapture(e.pointerId);
  stage.classList.add("dragging");
  if (finishSwitch) finishSwitch();
  drag = { x: e.clientX, y: e.clientY, h: state.h, v: state.v };
});
stage.addEventListener("pointermove", e => {
  if (!drag) return;
  const r = canvas.getBoundingClientRect();
  const dh = Math.round((e.clientX - drag.x) / r.width * H) * HS;
  const dv = Math.round((e.clientY - drag.y) / r.height * V) * VS;
  const oh = state.h, ov = state.v;
  setH(drag.h + dh); setV(drag.v + dv);
  if (oh !== state.h || ov !== state.v) show();
});
const endDrag = () => { drag = null; stage.classList.remove("dragging"); };
stage.addEventListener("pointerup", endDrag);
stage.addEventListener("pointercancel", endDrag);
window.addEventListener("keydown", e => {
  if (e.key >= "1" && e.key <= "9") { setLayer(+e.key - 1); return; }
  if (e.key === "0") { setLayer(0); return; }
  const step = e.shiftKey ? 5 : 1;
  if (e.key === "ArrowRight") setH(state.h + step * HS);
  else if (e.key === "ArrowLeft") setH(state.h - step * HS);
  else if (e.key === "ArrowUp") setV(state.v + step * VS);     // same direction as the PDE
  else if (e.key === "ArrowDown") setV(state.v - step * VS);
  else return;
  e.preventDefault(); show();
});
window.addEventListener("resize", fit);

// ---- WebXR stereo turntable: each eye sees a real photo a few degrees apart
const vrBtn = document.getElementById("vr");
const STEP_DEG = H > 1 ? Math.abs(S.hAngles[1] - S.hAngles[0]) || 360 / H : 360;
let stereo = (S.stereoDeg < 0 ? -1 : 1) * Math.max(1, Math.round(Math.abs(S.stereoDeg || 4) / STEP_DEG));
let xr = null;   // active VR state

const V3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  norm: a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  dist: (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
  of: p => [p.x, p.y, p.z],
  rot: (q, v) => {  // rotate v by quaternion q {x,y,z,w}
    const u = [q.x, q.y, q.z], s = q.w;
    const a = V3.mul(u, 2 * V3.dot(u, v)), b = V3.mul(v, s * s - V3.dot(u, u)), c = V3.mul(V3.cross(u, v), 2 * s);
    return V3.add(V3.add(a, b), c);
  }
};

function viewH() {                       // dragged angle plus the head-tracking offset
  const h = state.h + (xr ? xr.headOff : 0);
  return S.wrap ? ((h % H) + H) % H : Math.max(0, Math.min(H - 1, h));
}
function viewV() {                       // dragged ring plus the head-tracking offset
  return Math.max(0, Math.min(V - 1, state.v + (xr ? xr.headOffV : 0)));
}
// Rings (-ring_elev): seen from high up, turning the table mostly spins the picture in its own plane.
// So the eyes sit further apart along the ring (1/cos of the elevation, at most 24 degrees), and each
// picture is rolled back upright; what is left between the two is the true sideways parallax.
const RINGS = V > 1 && S.ringElev !== null && S.ringElev !== undefined;
const MAX_RING_DEG = 24;
function shownElev(v = viewV()) { const L = S.layers[state.layer]; return L.vAngles[L.row[v]]; }
function ringElev(v) { return (S.ringElev + shownElev(v)) * Math.PI / 180; }
function ringWiden() { return RINGS ? 1 / Math.max(0.05, Math.cos(ringElev())) : 1; }
function stereoFrames() {
  if (!RINGS) return stereo;
  const most = Math.max(Math.abs(stereo), Math.floor(MAX_RING_DEG / STEP_DEG));
  return Math.sign(stereo) * Math.min(most, Math.round(Math.abs(stereo) * ringWiden()));
}
function eyeFrames() {
  // left eye at h, right eye `stereo` frames along the sweep (Swap eyes flips them)
  const st = stereoFrames();
  let l = viewH(), r;
  if (S.wrap) r = ((l + st) % H + H) % H;
  else {
    l = Math.max(Math.max(0, -st), Math.min(l, H - 1 - Math.max(0, st)));
    l = Math.max(0, Math.min(H - 1, l));
    r = Math.max(0, Math.min(H - 1, l + st));
  }
  return xr && xr.swap ? [r, l] : [l, r];
}
function eyeRoll(idx, v) {                  // radians that bring frame idx level with the middle view
  if (!RINGS) return 0;
  let d = idx - state.h - stereoFrames() / 2;
  if (S.wrap) d -= H * Math.round(d / H);
  return S.ringRoll * d * STEP_DEG * Math.PI / 180 * Math.sin(ringElev(v));
}

// panel buttons (4 x 2), usable by poking with a fingertip, pinch-pointing, or controller trigger
const PANEL_BUTTONS = [
  { label: "◀ Layer", act: () => vrLayer(-1), dim: () => S.layers.length < 2 },
  { label: "Layer ▶", act: () => vrLayer(1), dim: () => S.layers.length < 2 },
  { label: "Swap eyes", act: () => { xr.swap = !xr.swap; }, on: () => xr.swap },
  { label: "Exit VR", act: () => xr.session.end() },
  { label: "Depth −", act: () => vrDepth(-1) },
  { label: "Depth +", act: () => vrDepth(1) },
  { label: "Size −", act: () => vrSize(1 / 1.25) },
  { label: "Size +", act: () => vrSize(1.25) },
  { label: "Spin", act: () => { xr.spin = !xr.spin; }, on: () => xr.spin },
  { label: "Recenter", act: () => { xr.layout = null; xr.recentered = true; } },
  { label: "Reset size", act: () => vrSize(0) },
  { label: "", text: () => ["Head: off", "Head: on", "Head: rev"][xr.headMode], act: () => { xr.headMode = (xr.headMode + 1) % 3; },
    on: () => xr.headMode > 0 },
];
const PCOLS = 4, PROWS = 3;

const MIN_SCALE = 0.3, MAX_SCALE = 2.5;
function vrSize(f) {                     // f = factor, 0 = back to 1
  xr.scale = f ? Math.max(MIN_SCALE, Math.min(MAX_SCALE, xr.scale * f)) : 1;
  vrPhotoGeometry();
}

function vrLayer(d) {
  if (S.layers.length < 2) return;
  setLayer((state.layer + d + S.layers.length) % S.layers.length);
 
}
function vrDepth(d) {
  const s = Math.sign(stereo) || 1, m = Math.max(1, Math.min(Math.floor(H / 4), Math.abs(stereo) + d));
  stereo = s * m;
}

function vrInit(session) {
  const c = document.createElement("canvas");
  const gl = c.getContext("webgl2", { xrCompatible: true, antialias: true }) ||
             c.getContext("webgl", { xrCompatible: true, antialias: true });
  const vs = `attribute vec3 p; attribute vec2 t; uniform mat4 P, V; varying vec2 uv;
              void main(){ uv=t; gl_Position=P*V*vec4(p,1.0); }`;
  const fs = `precision mediump float; varying vec2 uv; uniform sampler2D tex;
              uniform vec2 roll; uniform float aspect;   // (cos, sin) turn of the picture about its centre
              uniform sampler2D texU, texV; uniform float i420;   // photos kept as I420 (BT.601, video range)
              void main(){ vec2 d=(uv-0.5)*vec2(aspect,1.0);
                d=vec2(roll.x*d.x-roll.y*d.y, roll.y*d.x+roll.x*d.y);
                vec2 q=d/vec2(aspect,1.0)+0.5; vec4 c=texture2D(tex,q);
                if(i420>0.5){ float y=1.16438*(c.r-0.06275), u=texture2D(texU,q).r-0.50196, v=texture2D(texV,q).r-0.50196;
                  c=vec4(y+1.59603*v, y-0.39176*u-0.81297*v, y+2.01723*u, 1.0); }
                gl_FragColor=c; }`;
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  const tex = (rgba = [30, 30, 30, 255]) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(rgba));
    return t; };
  const label = document.createElement("canvas"); label.width = 1024; label.height = 96;
  const panel = document.createElement("canvas"); panel.width = 1024; panel.height = 548;
  xr = {
    session, gl, prog, swap: S.swapEyes !== false, spin: false, layout: null, scale: 1, drags: new Map(), moves: new Map(), pinch2: null, settle: 0,
    headMode: S.headFrames > 0 ? (S.headReverse === false ? 1 : 2) : 0, headOff: 0, headOffV: 0,
    roll: [0, 0],
    pic: [0, 1].map(() => ({ y: tex(), u: tex(), v: tex(), w: 0, h: 0, i420: false })), shownIdx: [-1, -1], asked: new Set(),
    labelTex: tex(), labelCanvas: label, labelText: "",
    panelTex: tex(), panelCanvas: panel, panelKey: "", hover: -1,
    dotTex: tex([90, 220, 255, 255]), handleTex: tex([110, 110, 120, 255]),
    linksTex: tex(), linksCanvas: columnCanvas(LINKS.length), linksKey: "",
    sideTex: tex(), sideCanvas: columnCanvas(SIDE.length), sideKey: "", cursorTex: tex([255, 255, 255, 255]),
    dynBuf: gl.createBuffer(), dots: [], cursors: [],
    refSpace: null, stickAcc: [0, 0], spinAcc: 0, buttons: new Map(), hands: new Map(), lastPress: 0,
    loc: { p: gl.getAttribLocation(prog, "p"), t: gl.getAttribLocation(prog, "t"),
           P: gl.getUniformLocation(prog, "P"), V: gl.getUniformLocation(prog, "V"),
           tex: gl.getUniformLocation(prog, "tex"), roll: gl.getUniformLocation(prog, "roll"),
           aspect: gl.getUniformLocation(prog, "aspect"), i420: gl.getUniformLocation(prog, "i420"),
           texU: gl.getUniformLocation(prog, "texU"), texV: gl.getUniformLocation(prog, "texV") }
  };
  session.updateRenderState({ baseLayer: new XRWebGLLayer(session, gl) });
  return gl;
}

// quads: centre c, unit right u, unit up v, size w x h (metres)
function quadVerts(q, out, o = 0) {
  const { c, u, v, w, h } = q, a = V3.mul(u, w / 2), b = V3.mul(v, h / 2);
  const p00 = V3.sub(V3.sub(c, a), b), p10 = V3.sub(V3.add(c, a), b), p11 = V3.add(V3.add(c, a), b), p01 = V3.add(V3.sub(c, a), b);
  const vs = [[p00, 0, 1], [p10, 1, 1], [p11, 1, 0], [p00, 0, 1], [p11, 1, 0], [p01, 0, 0]];
  for (const [p, s, t] of vs) { out[o++] = p[0]; out[o++] = p[1]; out[o++] = p[2]; out[o++] = s; out[o++] = t; }
  return o;
}
function quadBuffer(q, old) {             // reuses the old quad's GL buffer when given
  const gl = xr.gl, b = (old && old.buf) || gl.createBuffer(), a = new Float32Array(30);
  quadVerts(q, a); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW);
  q.buf = b; return q;
}
function hitQuad(q, o, d) {           // ray o + t d against quad q -> {x, y in 0..1, t} or null
  const n = V3.cross(q.u, q.v), den = V3.dot(d, n);
  if (Math.abs(den) < 1e-6) return null;
  const t = V3.dot(V3.sub(q.c, o), n) / den;
  if (t < 0) return null;
  const p = V3.add(o, V3.mul(d, t)), r = V3.sub(p, q.c);
  const x = V3.dot(r, q.u) / q.w + 0.5, y = 0.5 - V3.dot(r, q.v) / q.h;
  return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? { x, y, t, p } : null;
}
function buttonAt(hit) {
  if (!hit) return -1;
  const col = Math.floor(hit.x * PCOLS), row = Math.floor(hit.y * PROWS);
  const fx = hit.x * PCOLS - col, fy = hit.y * PROWS - row;
  if (fx < 0.05 || fx > 0.95 || fy < 0.08 || fy > 0.92) return -1;   // gaps between buttons
  const i = row * PCOLS + col;
  return i < PANEL_BUTTONS.length ? i : -1;
}
const LINKS = window.SPECIMEN_LINKS || S.links || [];          // the site's own list (views.js), if the page loads one
function columnAt(hit, n, base) {          // row of a vertical column of n buttons, as base + row
  if (!hit || !n) return -1;
  const row = Math.floor(hit.y * n), fy = hit.y * n - row;
  if (fy < 0.1 || fy > 0.9 || hit.x < 0.04 || hit.x > 0.96) return -1;
  return base + row;
}
const linkAt = hit => columnAt(hit, LINKS.length, 100);              // page links beside the panel
const SIDE = S.layers.length > 1 ? S.layers.map((L, i) => ({ label: L.name, i })) : [];
const sideAt = hit => columnAt(hit, SIDE.length, 200);               // layer buttons beside the photo
function columnCanvas(n) { return Object.assign(document.createElement("canvas"), { width: 352, height: 102 * Math.max(1, n) }); }
function drawColumn(c, items, base, isOn) {
  const g = c.getContext("2d"), bh = c.height / items.length, fit = c.width * 0.84;
  g.fillStyle = "#1b1b1f"; g.fillRect(0, 0, c.width, c.height);
  g.font = "600 40px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  items.forEach((it, i) => {
    g.fillStyle = isOn(it) ? "#b8322b" : xr.hover === base + i ? "#3d6fe0" : "#3a3a42";
    g.beginPath(); g.roundRect(c.width * 0.04, i * bh + bh * 0.1, c.width * 0.92, bh * 0.8, 18); g.fill();
    g.fillStyle = "#fff"; g.fillText(it.label, c.width / 2, i * bh + bh / 2, fit);
  });
}
function pressButton(i) {
  const now = performance.now();
  if (i < 0 || now - xr.lastPress < 350) return;
  xr.lastPress = now;
  if (i >= 200) { setLayer(i - 200); return; }
  if (i >= 100) {                          // page link: the next page re-enters VR where the browser allows
    const L = LINKS[i - 100];
    if (L && !(L.stay ?? L.here)) location.href = L.url.split("#")[0];
    return;
  }
  const b = PANEL_BUTTONS[i];
  if (b.dim && b.dim()) return;
  b.act();
}

// place everything relative to where the head is (and which way it faces) at entry / Recenter
function vrLayout(pose) {
  const head = V3.of(pose.transform.position);
  let f = V3.rot(pose.transform.orientation, [0, 0, -1]); f = V3.norm([f[0], 0, f[2]]);
  const up = [0, 1, 0], r = V3.norm(V3.cross(f, up));
  const photoC = V3.add(head, V3.mul(f, 1.2));
  const tilt = 35 * Math.PI / 180;    // panel leans back like a lectern
  const pv = V3.norm(V3.add(V3.mul(up, Math.cos(tilt)), V3.mul(f, Math.sin(tilt))));
  xr.layout = {
    r, up, f,
    photoC, photo: null, label: null,
    pv, panelC: V3.add(V3.add(head, V3.mul(f, 0.42)), [0, -0.38, 0]), panel: null, handle: null,
  };
  vrPhotoGeometry();
  vrPanelGeometry();
}
function vrPanelGeometry() {             // panel plus the grab bar along its top edge
  const L = xr.layout, w = 0.28, h = 0.15;
  L.panel = quadBuffer({ c: L.panelC, u: L.r, v: L.pv, w, h }, L.panel);
  L.handle = quadBuffer({ c: V3.add(L.panelC, V3.mul(L.pv, h / 2 + 0.02)), u: L.r, v: L.pv, w: w * 0.6, h: 0.03 }, L.handle);
  if (LINKS.length) {
    const lw = 0.11, lh = Math.min(0.04 * LINKS.length, 0.25);
    const c = V3.add(V3.sub(L.panelC, V3.mul(L.r, w / 2 + 0.015 + lw / 2)), V3.mul(L.pv, (lh - h) / 2));
    L.links = quadBuffer({ c, u: L.r, v: L.pv, w: lw, h: lh }, L.links);
  }
}
function vrPhotoGeometry() {             // photo 0.8 m tall at size 1, label just under it
  const L = xr.layout;
  if (!L) return;
  const ph = 0.8 * xr.scale, pw = ph * S.width / S.height;
  L.photo = quadBuffer({ c: L.photoC, u: L.r, v: L.up, w: pw, h: ph }, L.photo);
  L.label = quadBuffer({ c: V3.add(L.photoC, [0, -ph / 2 - 0.06, 0]), u: L.r, v: L.up, w: 0.75, h: 0.07 }, L.label);
  if (SIDE.length) {                       // layer buttons to the right of the photo, level with its middle
    const w = 0.4, h = 0.115 * SIDE.length;
    L.side = quadBuffer({ c: V3.add(L.photoC, V3.mul(L.r, pw / 2 + 0.03 + w / 2)), u: L.r, v: L.up, w, h }, L.side);
  }
}

function vrPictures() {                // put the two eyes' pictures on their textures
  const [l, r] = eyeFrames(), v = viewV(), layer = state.layer;
  setFocus(layer, viewH(), v);
  const best = nearestReady(layer, [l, r], v);
  if (!best || !best.exact) for (const h of [l, r]) {   // ask for the exact ones ahead of everything else
    const f = frameOf(layer, h, v);
    if (!peek(layer, f) && xr.asked.size < 8 && !xr.asked.has(layer * KEY + f)) {
      const k = layer * KEY + f, asked = xr.asked;
      asked.add(k); sources[layer].get(f).finally(() => asked.delete(k));
    }
  }
  if (!best) return;
  best.hs.forEach((h, eye) => {
    const f = frameOf(layer, h, best.v), k = layer * KEY + f;
    xr.roll[eye] = eyeRoll(h, best.v);
    if (xr.shownIdx[eye] === k) return;
    xr.shownIdx[eye] = k;
    vrUpload(xr.pic[eye], peek(layer, f));
  });
}
function vrUpload(t, p) {
  const gl = xr.gl, cw = (p.w + 1) >> 1, ch = (p.h + 1) >> 1, n = p.w * p.h;
  t.i420 = !!p.buf;
  if (p.bmp) {
    gl.bindTexture(gl.TEXTURE_2D, t.y);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, p.bmp);
    t.w = t.h = 0;                         // the texture's format is no longer I420's
    return;
  }
  const fresh = t.w !== p.w || t.h !== p.h;
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  for (const [tex, w, h, at] of [[t.y, p.w, p.h, 0], [t.u, cw, ch, n], [t.v, cw, ch, n + cw * ch]]) {
    const plane = p.buf.subarray(at, at + w * h);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (fresh) gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, w, h, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, plane);
    else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.LUMINANCE, gl.UNSIGNED_BYTE, plane);
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  t.w = p.w; t.h = p.h;
}

function vrTextures() {
  const t = `${S.layers[state.layer].name}   ${(+S.hAngles[viewH()]).toFixed(1)}°` +
            (V > 1 ? `   v ${shownElev()}°` : "") + `   depth ${Math.abs(stereo) * STEP_DEG | 0}°   ✥ grab to move` + loadedPart();
  const gl = xr.gl;
  if (t !== xr.labelText) {
    xr.labelText = t;
    const c = xr.labelCanvas, g = c.getContext("2d");
    g.fillStyle = "#222"; g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = "#eee"; g.font = "38px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(t, c.width / 2, c.height / 2);
    gl.bindTexture(gl.TEXTURE_2D, xr.labelTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
  }
  if (LINKS.length && xr.linksKey !== xr.hover + "") {
    xr.linksKey = xr.hover + "";
    drawColumn(xr.linksCanvas, LINKS, 100, L => L.here);
    gl.bindTexture(gl.TEXTURE_2D, xr.linksTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, xr.linksCanvas);
  }
  const sideKey = xr.hover + "," + state.layer;
  if (SIDE.length && xr.sideKey !== sideKey) {
    xr.sideKey = sideKey;
    drawColumn(xr.sideCanvas, SIDE, 200, it => it.i === state.layer);
    gl.bindTexture(gl.TEXTURE_2D, xr.sideTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, xr.sideCanvas);
  }
  const key = [xr.hover, xr.swap, xr.spin, state.layer, xr.headMode].join();
  if (key !== xr.panelKey) {
    xr.panelKey = key;
    const c = xr.panelCanvas, g = c.getContext("2d"), bw = c.width / PCOLS, bh = c.height / PROWS;
    g.fillStyle = "#1b1b1f"; g.fillRect(0, 0, c.width, c.height);
    g.font = "600 44px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    PANEL_BUTTONS.forEach((b, i) => {
      const x = (i % PCOLS) * bw, y = Math.floor(i / PCOLS) * bh, dim = b.dim && b.dim(), on = b.on && b.on();
      g.fillStyle = dim ? "#2a2a2e" : on ? "#b8322b" : i === xr.hover ? "#3d6fe0" : "#3a3a42";
      g.beginPath(); g.roundRect(x + bw * 0.05, y + bh * 0.08, bw * 0.9, bh * 0.84, 22); g.fill();
      g.fillStyle = dim ? "#666" : "#fff"; g.fillText(b.text ? b.text() : b.label, x + bw / 2, y + bh / 2);
    });
    gl.bindTexture(gl.TEXTURE_2D, xr.panelTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
  }
}

function jointPos(frame, hand, name) {
  const j = hand.get(name), p = j && frame.getJointPose(j, xr.refSpace);
  return p ? V3.of(p.transform.position) : null;
}

function vrInput(frame, dt) {
  const ref = xr.refSpace, L = xr.layout;
  let hover = -1;
  xr.dots = []; xr.cursors = [];
  for (const src of xr.session.inputSources) {
    const key = src.handedness;
    // pointing ray (controllers and pinch-pointing hands): hover + cursor on the panel
    const rp = frame.getPose(src.targetRaySpace, ref);
    if (rp && L) {
      const o = V3.of(rp.transform.position), d = V3.rot(rp.transform.orientation, [0, 0, -1]);
      const hit = hitQuad(L.panel, o, d);
      if (hit) { xr.cursors.push(hit.p); const b = buttonAt(hit); if (b >= 0) hover = b; }
      const hl = L.links && hitQuad(L.links, o, d);
      if (hl) { xr.cursors.push(hl.p); const b = linkAt(hl); if (b >= 0) hover = b; }
      const hs = !hit && !hl && L.side && hitQuad(L.side, o, d);
      if (hs) { xr.cursors.push(hs.p); const b = sideAt(hs); if (b >= 0) hover = b; }
      const hb = hitQuad(L.handle, o, d) || hitQuad(L.label, o, d);
      if (hb) { xr.cursors.push(hb.p); hover = -2; }
    }
    if (src.hand && L) {
      // hand joints as small dots, so you can see your hands
      for (const j of src.hand.values()) {
        const p = frame.getJointPose(j, ref);
        if (p) xr.dots.push(V3.of(p.transform.position));
      }
      const hs = xr.hands.get(key) || { s: 1, fist: false };
      xr.hands.set(key, hs);
      // poke: index fingertip pushed through the panel
      const tip = jointPos(frame, src.hand, "index-finger-tip");
      if (tip) {
        const n = V3.cross(L.panel.u, L.panel.v);   // links share the panel's plane
        let s = V3.dot(V3.sub(tip, L.panel.c), n), b = -1;
        for (const [q, at] of [[L.panel, buttonAt], [L.links, linkAt]]) {
          if (!q) continue;
          const proj = hitQuad(q, tip, V3.mul(n, -1)) || hitQuad(q, tip, n);
          const bb = proj ? at(proj) : -1;
          if (bb >= 0) b = bb;
        }
        if (b >= 0 && s < 0.05) hover = b;
        if (hs.s > 0.008 && s <= 0.008 && s > -0.05 && b >= 0) pressButton(b);
        hs.s = s; hs.tip = tip;
      }
    }
    const gp = src.gamepad;
    if (gp && !src.hand) {
      // thumbstick: x rotates (about 90 deg/s at full tilt), y tilts on 2-axis scans
      const ax = gp.axes.length >= 4 ? [gp.axes[2], gp.axes[3]] : [gp.axes[0] || 0, gp.axes[1] || 0];
      if (Math.abs(ax[0]) > 0.15) {
        xr.stickAcc[0] += ax[0] * dt * 90 / STEP_DEG * HS;
        const n = Math.trunc(xr.stickAcc[0]);
        if (n) { setH(state.h + n); xr.stickAcc[0] -= n; }
      }
      if (V > 1 && Math.abs(ax[1]) > 0.15) {
        xr.stickAcc[1] += -ax[1] * dt * 8 * VS;
        const n = Math.trunc(xr.stickAcc[1]);
        if (n) { setV(state.v + n); xr.stickAcc[1] -= n; }
      } else if (V === 1 && Math.abs(ax[1]) > 0.15) {
        xr.scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, xr.scale * Math.exp(-ax[1] * dt * 0.7)));   // up = bigger
        vrPhotoGeometry();
      }
      // A / X = next layer, B / Y = swap eyes
      const press = (i, fn) => { const b = gp.buttons[i], k = key + i, was = xr.buttons.get(k);
        const now = !!(b && b.pressed); if (now && !was) fn(); xr.buttons.set(k, now); };
      press(4, () => vrLayer(1));
      press(5, () => { xr.swap = !xr.swap; });
    }
  }
  xr.hover = hover;
  for (const mv of xr.moves.values()) {   // grabbed panel or photo follows the hand
    const pose = frame.getPose(mv.space, ref);
    if (!pose || !L) continue;
    const c = V3.add(V3.of(pose.transform.position), mv.offset);
    if (mv.what === "panel") { L.panelC = c; vrPanelGeometry(); } else { L.photoC = c; vrPhotoGeometry(); }
  }
  // one hand dragging: half a metre of travel = one full sweep.
  // two hands (pinch, trigger, grip or fist): pull apart / together to resize, as in GlobeVisualizer.
  const pos = new Map();
  for (const [src, d] of xr.drags) {
    let p = null;
    if (d.kind === "wrist") p = jointPos(frame, src.hand, "wrist");
    else { const pose = frame.getPose(d.space, ref); p = pose && V3.of(pose.transform.position); }
    if (p && d.restart) { d.start = p; d.restart = false; }
    if (p) pos.set(src, p);
  }
  if (xr.drags.size >= 2 && pos.size >= 2) {
    const [a, b] = [...pos.values()], dist = V3.dist(a, b);
    if (!xr.pinch2) xr.pinch2 = { dist: Math.max(0.05, dist), scale: xr.scale };
    if (Math.abs(dist - xr.pinch2.dist) > 0.03) {   // ignore jitter until the hands really move
      xr.scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, xr.pinch2.scale * dist / xr.pinch2.dist));
      vrPhotoGeometry();
    }
  } else if (xr.drags.size === 1 && pos.size === 1 && L) {
    xr.pinch2 = null;
    const [src, d] = [...xr.drags][0], p = pos.get(src);
    const dd = V3.sub(p, d.start), dx = V3.dot(dd, L.r), dy = dd[1];
    setH(d.h + Math.round(dx / 0.5 * H) * HS);
    if (V > 1) setV(d.v - Math.round(dy / 0.5 * V) * VS);
  } else xr.pinch2 = null;
  if (xr.spin && !xr.drags.size) {            // slow turntable, 30 deg/s; partial sweeps rock back and forth
    xr.spinDir = xr.spinDir || 1;
    xr.spinAcc += dt * 30 / STEP_DEG * HS * xr.spinDir;
    const n = Math.trunc(xr.spinAcc);
    if (n) {
      xr.spinAcc -= n;
      if (!S.wrap && (state.h + n > H - 1 || state.h + n < 0)) xr.spinDir = -xr.spinDir;
      setH(state.h + n);
    }
  }
}

function vrSelectStart(e) {
  const L = xr.layout, src = e.inputSource;
  // pointing at the panel: click the button instead of starting a drag
  const rp = e.frame.getPose(src.targetRaySpace, xr.refSpace);
  if (rp && L) {
    const o = V3.of(rp.transform.position), d = V3.rot(rp.transform.orientation, [0, 0, -1]);
    // grab bars: the bar above the panel moves the panel, the caption bar under the photo moves the photo
    const grab = hitQuad(L.handle, o, d) ? "panel" : hitQuad(L.label, o, d) ? "photo" : null;
    if (grab) {
      const space = src.gripSpace || src.targetRaySpace, gp = e.frame.getPose(space, xr.refSpace);
      if (gp) {
        const c = grab === "panel" ? L.panelC : L.photoC;
        xr.moves.set(src, { what: grab, space, offset: V3.sub(c, V3.of(gp.transform.position)) });
      }
      return;
    }
    const hit = hitQuad(L.panel, o, d);
    if (hit) { pressButton(buttonAt(hit)); return; }
    const hl = L.links && hitQuad(L.links, o, d);
    if (hl) { pressButton(linkAt(hl)); return; }
    const hs = L.side && hitQuad(L.side, o, d);
    if (hs) { pressButton(sideAt(hs)); return; }
  }
  const space = src.gripSpace || src.targetRaySpace;
  const pose = e.frame.getPose(space, xr.refSpace);
  if (!pose || xr.drags.has(src)) return;
  vrAddDrag(src, { kind: "space", space, start: V3.of(pose.transform.position) });
}
function vrAddDrag(src, d) {
  d.h = state.h; d.v = state.v;
  xr.drags.set(src, d); xr.pinch2 = null;
}
function vrEndDragOf(src) {
  xr.drags.delete(src); xr.pinch2 = null;
  // the hand still holding on carries on rotating from where things are now
  for (const d of xr.drags.values()) { d.h = state.h; d.v = state.v; d.restart = true; }
}
function vrSelectEnd(e) {
  xr.moves.delete(e.inputSource);
  const d = xr.drags.get(e.inputSource);
  if (d && d.kind === "space") vrEndDragOf(e.inputSource);
}

function renderEmpty(s, frame) {
  const gl = xr.gl;
  gl.bindFramebuffer(gl.FRAMEBUFFER, s.renderState.baseLayer.framebuffer);
  gl.clearColor(0.09, 0.09, 0.1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
}
let lastT = 0;
function vrFrame(t, frame) {
  const s = frame.session; s.requestAnimationFrame(vrFrame);
  const dt = lastT ? Math.min(0.1, (t - lastT) / 1000) : 0; lastT = t;
  const pose = frame.getViewerPose(xr.refSpace);
  if (!pose) return;
  // place the scene only after head tracking has settled (the first poses can be off),
  // or straight away on Recenter
  if (!xr.layout) {
    if (++xr.settle < 30 && !xr.recentered) { renderEmpty(s, frame); return; }
    vrLayout(pose);
  }
  vrInput(frame, dt);
  // head tracking: step around the specimen as the head moves sideways (true parallax angle),
  // limited to +/- headFrames/2 frames around the dragged angle
  if (xr.headMode && S.headFrames > 0) {
    const L = xr.layout, d = V3.sub(V3.of(pose.transform.position), L.photoC);
    const ang = Math.atan2(V3.dot(d, L.r), Math.max(0.2, -V3.dot(d, L.f))) * 180 / Math.PI;
    const lim = Math.floor(S.headFrames / 2);
    if (RINGS) {                           // head up = higher ring
      const rise = Math.atan2(V3.dot(d, L.up), Math.max(0.2, -V3.dot(d, L.f))) * 180 / Math.PI;
      xr.headOffV = Math.round(rise / Math.abs(S.vAngles[1] - S.vAngles[0]));
    }
    xr.headOff = Math.max(-lim, Math.min(lim, Math.round(ang / STEP_DEG * ringWiden()) * HS * (xr.headMode === 2 ? -1 : 1)));
  } else xr.headOff = xr.headOffV = 0;
  vrPictures();
  vrTextures();
  const gl = xr.gl, layer = s.renderState.baseLayer, Lc = xr.loc, Ly = xr.layout;
  gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.09, 0.09, 0.1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(xr.prog); gl.uniform1i(Lc.tex, 0); gl.uniform1i(Lc.texU, 1); gl.uniform1i(Lc.texV, 2); gl.uniform1f(Lc.aspect, S.width / S.height); gl.activeTexture(gl.TEXTURE0);
  const bind = buf => {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(Lc.p); gl.vertexAttribPointer(Lc.p, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(Lc.t); gl.vertexAttribPointer(Lc.t, 2, gl.FLOAT, false, 20, 12);
  };
  const draw = (q, texture) => { bind(q.buf); gl.bindTexture(gl.TEXTURE_2D, texture); gl.drawArrays(gl.TRIANGLES, 0, 6); };
  // hand-joint dots and panel cursors, rebuilt every frame
  const pn = V3.mul(V3.cross(Ly.panel.u, Ly.panel.v), 0.002);
  const dots = xr.dots.map(c => ({ c, u: Ly.r, v: Ly.up, w: 0.007, h: 0.007 }))
    .concat(xr.cursors.map(c => ({ c: V3.add(c, pn), u: Ly.panel.u, v: Ly.panel.v, w: 0.012, h: 0.012 })));
  const dyn = new Float32Array(Math.max(1, dots.length) * 30);
  dots.forEach((q, i) => quadVerts(q, dyn, i * 30));
  gl.bindBuffer(gl.ARRAY_BUFFER, xr.dynBuf); gl.bufferData(gl.ARRAY_BUFFER, dyn, gl.STREAM_DRAW);
  const nHand = xr.dots.length;
  pose.views.forEach((view, i) => {
    const vp = layer.getViewport(view);
    gl.viewport(vp.x, vp.y, vp.width, vp.height);
    gl.uniformMatrix4fv(Lc.P, false, view.projectionMatrix);
    gl.uniformMatrix4fv(Lc.V, false, view.transform.inverse.matrix);
    const eye = view.eye === "right" ? 1 : view.eye === "left" ? 0 : Math.min(i, 1);
    gl.uniform2f(Lc.roll, Math.cos(xr.roll[eye]), Math.sin(xr.roll[eye]));
    const pic = xr.pic[eye];
    gl.uniform1f(Lc.i420, pic.i420 ? 1 : 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, pic.u);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, pic.v);
    gl.activeTexture(gl.TEXTURE0);
    draw(Ly.photo, pic.y);
    gl.uniform1f(Lc.i420, 0);
    gl.uniform2f(Lc.roll, 1, 0);
    draw(Ly.label, xr.labelTex);
    if (Ly.side) draw(Ly.side, xr.sideTex);
    draw(Ly.panel, xr.panelTex);
    draw(Ly.handle, xr.handleTex);
    if (Ly.links) draw(Ly.links, xr.linksTex);
    if (dots.length) {
      bind(xr.dynBuf);
      gl.bindTexture(gl.TEXTURE_2D, xr.dotTex); gl.drawArrays(gl.TRIANGLES, 0, nHand * 6);
      gl.bindTexture(gl.TEXTURE_2D, xr.cursorTex); gl.drawArrays(gl.TRIANGLES, nHand * 6, (dots.length - nHand) * 6);
    }
  });
  window.vrFrames = (window.vrFrames || 0) + 1;   // read by tests
}

async function enterVR() {
  if (xr) { xr.session.end(); return; }
  const session = await navigator.xr.requestSession("immersive-vr", { optionalFeatures: ["local-floor", "hand-tracking"] });
  vrInit(session);
  try { xr.refSpace = await session.requestReferenceSpace("local-floor"); }
  catch (e) { xr.refSpace = await session.requestReferenceSpace("local"); }
  session.addEventListener("selectstart", vrSelectStart);
  session.addEventListener("squeezestart", vrSelectStart);
  session.addEventListener("selectend", vrSelectEnd);
  session.addEventListener("squeezeend", vrSelectEnd);
  session.addEventListener("end", () => { xr = null; lastT = 0; vrBtn.textContent = "Enter VR"; show(); });
  vrBtn.textContent = "Exit VR";
  lastT = 0;
  session.requestAnimationFrame(vrFrame);
}

if (navigator.xr) {
  navigator.xr.isSessionSupported("immersive-vr").then(ok => {
    if (!ok) return;
    vrBtn.style.display = "block";
    vrBtn.addEventListener("click", () => enterVR().catch(e => { console.error(e); setMsg("Could not start VR: " + e.message); }));
  }).catch(() => {});
}

// ---- start
let sources;
(async () => {
  if (S.codec === "h264") {
    if (!("VideoDecoder" in window)) {
      setMsg("This browser has no WebCodecs video decoder. Open the page in a current Chrome, Edge, Safari or Firefox, or rebuild with -codec jpg.");
      return;
    }
    const L = S.layers[0];
    const sup = await VideoDecoder.isConfigSupported({ codec: L.codec, codedWidth: L.codedWidth, codedHeight: L.codedHeight }).catch(() => ({}));
    if (!sup.supported) { setMsg(`This browser cannot decode ${L.codec}. Rebuild with -codec jpg.`); return; }
  }
  sources = S.layers.map((L, i) => S.codec === "h264" ? h264Source(L, i) : imageSource(L, i));
  const box = document.getElementById("layers");
  if (S.layers.length > 1) S.layers.forEach((L, i) => {
    const b = document.createElement("button");
    b.textContent = `${i + 1}  ${L.name}`;
    b.addEventListener("click", () => setLayer(i));
    box.appendChild(b);
  });
  const nav = document.getElementById("nav");
  (window.SPECIMEN_LINKS ? [] : S.links || []).forEach(L => {
    const a = document.createElement("a");
    a.textContent = L.label; a.href = L.url;
    if (L.here) a.className = "here";
    nav.appendChild(a);
  });
  if (navigator.xr) navigator.xr.addEventListener("sessiongranted", () => {
    enterVR().catch(e => console.error(e));
  });
  readHash();
  await startUnpacking();
  fit();
  setLayer(state.layer);
  rowSlots = LEAN ? 2 : 4;
  loadRows();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
