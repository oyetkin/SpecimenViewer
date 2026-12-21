"""Pack SEVA grid results into a plain-viewer image set (synthetic_views/<set>/).

    python pack_grid.py runs/synth_vr_0 runs/synth_vr_1 runs/synth_vr_2 --out ../synthetic_views/vr

Row 0 is the real photo at each azimuth (exposure-normalised if the job was), rows 1.. are SEVA's
views sorted by elevation. Every picture is resized to the photo size and saved as JPEG
e<row>_a<col>.jpg, with manifest.json listing the elevations and angles.
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

from seva_client import exposure_gain, list_frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--quality", type=int, default=88)
    p.add_argument("--wrap", action="store_true", help="columns cover a full turn")
    a = p.parse_args()
    views = {}
    src = None
    for run in a.runs:
        spec = json.load(open(os.path.join(run, "cameras.json")))
        src = spec["source"]
        pngs = sorted(glob.glob(os.path.join(run, "grid", "*.png")))
        tg = spec["rings"][0]["targets"]
        assert len(pngs) == len(tg), (run, len(pngs), len(tg))
        for f, t in zip(pngs, tg):
            views[(round(t["elev"], 4), t["frame"])] = f
    elevs = sorted({e for e, _ in views})
    frames = sorted({k for _, k in views})
    files = list_frames(src["folder"].replace("../examples", os.path.join(os.path.dirname(__file__), "..", "examples")))
    if src.get("reverse"):
        files = files[::-1]
    gain = exposure_gain(files) if src.get("normalize_exposure") else None
    W, H = Image.open(files[0]).size
    os.makedirs(a.out, exist_ok=True)
    for c, k in enumerate(frames):
        im = np.asarray(Image.open(files[k]).convert("RGB"), np.float32)
        if gain is not None:
            im = im / gain[k]
        Image.fromarray(np.clip(im + 0.5, 0, 255).astype(np.uint8)).save(
            os.path.join(a.out, f"e00_a{c:03d}.jpg"), quality=a.quality)
        for r, e in enumerate(elevs, start=1):
            Image.open(views[(e, k)]).convert("RGB").resize((W, H), Image.LANCZOS).save(
                os.path.join(a.out, f"e{r:02d}_a{c:03d}.jpg"), quality=a.quality)
    step = src.get("step_deg")
    manifest = {"pattern": "e{r}_a{c}.jpg", "rows": [0.0] + elevs, "cols": [k * step for k in frames],
                "frames": frames, "wrap": a.wrap, "size": [W, H], "scan": src["folder"],
                "note": "row 0 = photographs, other rows = Stable Virtual Camera (SEVA) synthetic views; "
                        "elevations in degrees above the capture height, angles in turntable degrees"}
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(f"{a.out}: {len(elevs) + 1} rows x {len(frames)} columns")


if __name__ == "__main__":
    main()
