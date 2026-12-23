"""Pack the real scan and the Blender render as GPU textures: one KTX2 file per ring, 256 pictures each.

    python tools/pack_textures.py --basisu /path/to/basisu        # github.com/BinomialLLC/basis_universal, v2 or later

XUASTC (Basis Universal 2): stored small, unpacked on the headset to ASTC and on a computer to BC7, which
the graphics chip reads as they are. The scan comes from its PNG photographs, the render from the WebP rings of
four_layer/. Also writes the 256-colour palettes that app.js uses for the wireframe and the point cloud
(those two are read from four_layer/ directly, see the README).
"""
import argparse
import io
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
ROOT = os.path.dirname(APP)
FOUR = os.path.join(ROOT, "four_layer")
PER_TURN = 259.1374                      # pictures in a full turn, from the fitted rig (blender_model/)


def manifest():
    page = open(os.path.join(FOUR, "index.html"), encoding="utf-8").read()
    return json.loads(re.search(r'<script type="application/json" id="scan">(.*?)</script>', page, re.S).group(1))


def ring(layer, row):
    """The 256 pictures of one ring of the four-layer viewer, uint8 [256, H, W, 3]."""
    data, at, out = open(os.path.join(FOUR, layer["rows"][row].split("?")[0]), "rb").read(), 0, []
    for n in layer["sizes"][row]:
        out.append(np.asarray(Image.open(io.BytesIO(data[at:at + n])).convert("RGB")))
        at += n
    return np.stack(out)


def scan_photos():
    folder = os.path.join(ROOT, "examples/360_scan_purple_flower")
    names = sorted(n for n in os.listdir(folder) if n.startswith("Frame"))
    return np.stack([np.asarray(Image.open(os.path.join(folder, n)).convert("RGB")) for n in names])


def pack(job):
    basisu, layer, row, name, how = job
    dst = os.path.join(APP, "data", name)
    if os.path.exists(dst):
        return name, os.path.getsize(dst)
    pics = ring(layer, row) if layer else scan_photos()
    with tempfile.TemporaryDirectory() as tmp:
        for i, p in enumerate(pics):
            Image.fromarray(p).save(os.path.join(tmp, f"p{i:03d}.png"), compress_level=1)
        subprocess.run([basisu, "-ktx2", "-tex_type", "2darray", *how.split(), "-no_multithreading",
                        "-multifile_printf", os.path.join(tmp, "p%03u.png"), "-multifile_num", str(len(pics)),
                        "-multifile_first", "0", "-output_file", dst + ".tmp"],
                       check=True, stdout=subprocess.DEVNULL)
    os.replace(dst + ".tmp", dst)
    return name, os.path.getsize(dst)


def palette(layer):
    """256 colours for a drawing on black, black first (k-means over a sample of its pictures)."""
    from sklearn.cluster import MiniBatchKMeans
    px = np.concatenate([ring(layer, r)[::32] for r in range(0, layer["vframes"], 3)]).reshape(-1, 3)
    px = px[px.max(1) > 8]
    px = px[np.random.default_rng(0).integers(0, len(px), 300000)].astype(np.float32)
    km = MiniBatchKMeans(255, batch_size=8192, n_init=1, max_iter=60, random_state=0).fit(px)
    colours = np.clip(np.round(km.cluster_centers_), 0, 255).astype(int)
    return [0, 0, 0] + colours[np.argsort(colours.sum(1))].ravel().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--basisu", default="basisu")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--rings", type=int, nargs="+", help="only these rings of the render (for a test)")
    a = p.parse_args()
    m = manifest()
    os.makedirs(os.path.join(APP, "data"), exist_ok=True)
    render = m["layers"][1]
    jobs = [(a.basisu, None, 0, "scan_00.ktx2", "-ldr_6x6i -effort 4")]
    jobs += [(a.basisu, render, r, f"render_{r:02d}.ktx2", "-ldr_8x8i -effort 2 -quality 70")
             for r in a.rings or range(render["vframes"])]
    with ProcessPoolExecutor(a.jobs) as pool:
        for name, size in pool.map(pack, jobs):
            print(f"{name}: {size / 1e6:.1f} MB", flush=True)
    describe(m)


def describe(m):
    """data/pictures.json: what the app needs to know about the four layers."""
    keep = ("name", "hframes", "vframes", "vAngles", "rows", "sizes")
    out = dict(width=m["width"], height=m["height"], step=360 / PER_TURN, hAngles=m["hAngles"], ringElev=m["ringElev"],
               layers=[{k: L[k] for k in keep} for L in m["layers"]])
    for i, name, block in ((0, "scan", 6), (1, "render", 8)):
        L = out["layers"][i]
        L.update(kind="ktx2", block=block)
        L["rows"] = [f"data/{name}_{r:02d}.ktx2" for r in range(L["vframes"])]
        del L["sizes"]                                           # KTX2 files know their own layout
    for i in (2, 3):
        L = out["layers"][i]
        L["kind"] = "webp"
        L["rows"] = ["../four_layer/" + u for u in L["rows"]]
        L["palette"] = palette(m["layers"][i])
    with open(os.path.join(APP, "data", "pictures.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
