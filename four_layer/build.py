"""Build the four-layer viewer from the renders.

    python build.py RINGS LAYERS       # folders written by render_rings.py and render_layers.py

Compresses the pictures to WebP (kept in a temporary folder), then runs pack360.py for the main page
and for this folder's index.html; both use the ring files stored here.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageEnhance

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INF = ("MIN_VERT_FRAME,0\nMAX_VERT_FRAME,95\nMIN_HORIZ_FRAME,1\n"
       "HORIZ_FRAME_INCREMENT,1\nVERT_FRAME_INCREMENT,5\nMAX_HORIZ_FRAME,257\n")
PER_TURN = "259.1374"            # frames in a full turn, from the fitted rig
PAGES = [("Four layers", "index.html"), ("Pictures + live 3D", "multimodal_vr_app/"), ("Seedling", "360_scan_seedling.html"),
         ("Purple flower", "360_scan_purple_flower.html"), ("White flower", "360_scan_white_flower.html"),
         ("Flower bud", "360_scan_flower_bud.html"), ("LED", "360_scan_led.html")]


def webp(job):                   # quality None: lossless
    src, dst, quality, vivid = job
    if not os.path.exists(dst):
        how = dict(quality=quality, method=6) if quality else dict(lossless=True, quality=80, method=4)
        im = ImageEnhance.Color(Image.open(src).convert("RGB")).enhance(vivid)
        im.save(dst + ".tmp", "WEBP", **how)
        os.replace(dst + ".tmp", dst)


def main():
    rings, layers = sys.argv[1:3]
    tmp = os.path.join(tempfile.gettempdir(), "four_layer_webp")
    scan = os.path.join(ROOT, "examples/360_scan_purple_flower")
    folders = [os.path.join(tmp, "scan")]                 # a copy: pack360 leaves a preview sheet in the folder
    shutil.copytree(scan, folders[0], ignore=lambda d, names: [n for n in names if not n.startswith("Frame")], dirs_exist_ok=True)
    jobs = []
    # Lossy WebP halves the resolution of colour, which mixes small dots with the black around them: 1.8 makes up for it.
    for name, src, quality, vivid in (("render", rings, 82, 1), ("wireframe", os.path.join(layers, "wireframe"), None, 1),
                               ("point_cloud", os.path.join(layers, "point_cloud"), 50, 1.8)):
        out = os.path.join(tmp, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "scan.inf"), "w") as f:
            f.write(INF)
        jobs += [(os.path.join(src, n), os.path.join(out, n[:-4] + ".webp"), quality, vivid)
                 for n in sorted(os.listdir(src)) if n.endswith(".png")]
        folders.append(out)
    with ProcessPoolExecutor() as pool:
        list(pool.map(webp, jobs, chunksize=32))
    for out, up in ((os.path.join(HERE, "index.html"), "../"), (os.path.join(ROOT, "index.html"), "")):
        links = ",".join(f"{label}={up}{url}" for label, url in PAGES)
        if up:
            links = links.replace("../index.html", "index.html", 1)
        subprocess.run([sys.executable, os.path.join(ROOT, "pack360.py"), *folders, "-split", HERE, "-out", out,
                        "-labels", "Real scan,Blender render,Wireframe,Point cloud", "-title", "Purple flower in four layers",
                        "-frames360", PER_TURN, "-ring_elev", "-6.6", "-links", links], check=True)


if __name__ == "__main__":
    main()
