"""Build a SEVA job from a turntable scan, send it to the Modal web endpoint, fetch the result.

    python seva_client.py build ../examples/360_scan_purple_flower --meta ../gaussian_splatting/results/purple_flower_meta.json \
        --reverse --rings up20:20:40 up40:40:40 up60:60:40 down25:-25:40 --holdout 8 --out job.zip
    SEVA_URL=https://<workspace>--seva-views-api.modal.run SEVA_API_KEY=... \
        python seva_client.py run job.zip --out runs/purple_flower

Cameras come from the same synthetic turntable rig as gaussian_splatting/turntable.py:
world->camera X_c = Rz(tilt) Rx(elev) Ry(theta_k) X + (axis_x, 0, D), theta_k = k * 360/per_turn,
with the rig values the splat training refined (meta.json). A ring "name:elev:count" is `count`
views evenly around the turntable at `elev` degrees above (positive) or below the capture
height. --holdout N adds a ring at the capture height through N real frames that are NOT given
to SEVA, so its output can be scored against photographs.
"""
import argparse
import io
import json
import math
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image



def list_frames(folder):
    """Scan frames in natural order (same rule as gaussian_splatting/turntable.py)."""
    import glob
    import re
    files = [f for f in glob.glob(os.path.join(folder, "*")) if re.search(r"\.(png|jpe?g)$", f, re.I)
             and not os.path.basename(f).lower().startswith(("preview", "xpreview"))]
    key = lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(f))]
    return sorted(files, key=key)


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def exposure_gain(files):
    """Per-frame brightness gain, same rule as gaussian_splatting/turntable.normalize_exposure."""
    f = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in files]).astype(np.float32)
    med = np.median(f, 0)
    lit = med.mean(2) > 25
    gain = np.median((f[:, lit] / np.maximum(med[lit], 1)).reshape(len(f), -1), 1)
    print(f"exposure gain per frame: {gain.min():.3f} .. {gain.max():.3f}")
    return gain


class Rig:
    def __init__(self, meta, W, H, fov_deg=11.0):
        self.W, self.H = W, H
        self.f = (H / 2) / math.tan(math.radians(fov_deg) / 2)
        self.D = 1.0 / math.tan(math.radians(fov_deg) / 2)
        self.axis_x = meta["axis_x"]
        self.tilt = math.radians(meta["tilt_deg"])
        self.elev = math.radians(meta["elev_deg"])
        self.step = 2 * math.pi / meta.get("per_turn_refined", meta.get("per_turn_detected"))

    def K(self):
        return np.array([[self.f, 0, self.W / 2], [0, self.f, self.H / 2], [0, 0, 1.0]])

    def c2w(self, theta, extra_elev_deg=0.0):
        R = rz(self.tilt) @ rx(self.elev + math.radians(extra_elev_deg)) @ ry(theta)
        t = np.array([self.axis_x, 0.0, self.D])
        M = np.eye(4)
        M[:3, :3] = R.T
        M[:3, 3] = -R.T @ t
        return M


def cmd_build(a):
    files = list_frames(a.folder)
    if a.reverse:
        files = files[::-1]
    meta = json.load(open(a.meta))
    W, H = Image.open(files[0]).size
    rig = Rig(meta, W, H, a.fov)
    n = len(files)
    in_idx = np.linspace(0, n, a.inputs, endpoint=False).round().astype(int)
    spacing = n / a.inputs
    spec = {"inputs": [], "rings": [], "options": json.loads(a.options), "seed": a.seed,
            "source": {"folder": a.folder, "reverse": a.reverse, "normalize_exposure": a.normalize_exposure, "meta": meta, "input_frames": in_idx.tolist()}}
    buf = io.BytesIO()
    gain = exposure_gain(files) if a.normalize_exposure else None
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for j, k in enumerate(in_idx):
            name = f"inputs/{j:03d}.png"
            if gain is None:
                z.write(files[k], name)
            else:
                im = np.asarray(Image.open(files[k]).convert("RGB")).astype(np.float32) / gain[k]
                b = io.BytesIO()
                Image.fromarray(np.clip(im + 0.5, 0, 255).astype(np.uint8)).save(b, "PNG")
                z.writestr(name, b.getvalue())
            spec["inputs"].append({"file": name, "frame": int(k), "c2w": rig.c2w(k * rig.step).tolist(),
                                   "K": rig.K().tolist()})
        if a.holdout:
            hk = (in_idx[np.linspace(0, a.inputs, a.holdout, endpoint=False).astype(int)] + int(spacing // 2)) % n
            spec["rings"].append({"name": "holdout", "frames": hk.tolist(), "elev": 0.0,
                                  "targets": [{"c2w": rig.c2w(k * rig.step).tolist(), "K": rig.K().tolist()}
                                              for k in hk]})
        for r in a.rings:
            name, elev, count = r.split(":")
            elev, count = float(elev), int(count)
            thetas = np.linspace(0, 2 * math.pi, count, endpoint=False)
            spec["rings"].append({"name": name, "elev": elev, "thetas": thetas.tolist(),
                                  "targets": [{"c2w": rig.c2w(t, elev).tolist(), "K": rig.K().tolist()}
                                              for t in thetas]})
        z.writestr("cameras.json", json.dumps(spec))
    open(a.out, "wb").write(buf.getvalue())
    nt = sum(len(r["targets"]) for r in spec["rings"])
    print(f"{a.out}: {len(in_idx)} inputs ({W}x{H}), {nt} targets in {len(spec['rings'])} rings, "
          f"{len(buf.getvalue()) / 1e6:.1f} MB")


def _req(url, key, data=None, method=None):
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data is not None else "GET"),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/zip"})
    return urllib.request.urlopen(req, timeout=300)


def cmd_run(a):
    url, key = os.environ["SEVA_URL"].rstrip("/"), os.environ["SEVA_API_KEY"]
    os.makedirs(a.out, exist_ok=True)
    if a.call_id:
        cid = a.call_id
    else:
        cid = json.load(_req(f"{url}/submit", key, open(a.job, "rb").read()))["call_id"]
        print("submitted", cid, flush=True)
    open(os.path.join(a.out, "call_id.txt"), "w").write(cid)
    t0 = time.time()
    while True:
        r = _req(f"{url}/result/{cid}", key)
        if r.status == 200:
            data = r.read()
            break
        if time.time() - t0 > a.max_wait:
            print(f"still running after {a.max_wait}s; resume with --call_id {cid}")
            return
        time.sleep(a.poll)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(a.out)
    with zipfile.ZipFile(a.job) as z:
        z.extract("cameras.json", a.out)
    print(f"done in {time.time() - t0:.0f}s ->", a.out)
    print(open(os.path.join(a.out, "log.json")).read())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("folder")
    b.add_argument("--meta", required=True, help="meta.json from a splat run (rig values)")
    b.add_argument("--reverse", action="store_true")
    b.add_argument("--fov", type=float, default=11.0)
    b.add_argument("--normalize_exposure", action="store_true", help="divide out per-frame brightness flicker")
    b.add_argument("--inputs", type=int, default=32)
    b.add_argument("--rings", nargs="*", default=["up20:20:40", "up40:40:40", "up60:60:40", "down25:-25:40"])
    b.add_argument("--holdout", type=int, default=8)
    b.add_argument("--seed", type=int, default=23)
    b.add_argument("--options", default="{}", help='SEVA option overrides as JSON, e.g. \'{"T": 44, "use_traj_prior": false, "chunk_strategy": "gt-nearest"}\'')
    b.add_argument("--out", default="job.zip")
    r = sub.add_parser("run")
    r.add_argument("job")
    r.add_argument("--out", required=True)
    r.add_argument("--call_id")
    r.add_argument("--poll", type=float, default=15)
    r.add_argument("--max_wait", type=float, default=3600)
    a = p.parse_args()
    {"build": cmd_build, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
