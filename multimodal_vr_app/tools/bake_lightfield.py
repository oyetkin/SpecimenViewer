"""The yellow flower's light field for the app, from the build of light_field/lf_build_planar.py. The photos themselves are the scan
pictures that the app has anyway (yellow/scan_*.ktx2); this adds the depth of the flower and the sheet behind it.

    python tools/bake_lightfield.py ../light_field/runs/yellow_flower      # yellow/field.json, field.bin.gz, field_sheet.webp, field_lamps.png

Run it after bake_yellow.py, whose pictures.json says how each photo sees the app's space.
"""
import gzip
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../yellow")
sys.path.insert(0, os.path.join(HERE, "../../light_field"))
import planar_geometry as P


def main(build):
    g = P.Grid(os.path.join(HERE, "../../examples/raster_scan_yellow_flower"), os.path.join(HERE, "../../yellow_flower/fit/cameras.npz"))
    with open(os.path.join(OUT, "pictures.json")) as f:
        S = json.load(f)
    # which photo stands where in the app's table: rows and columns ordered by direction, a missing photo replaced by the one before it
    index = {tuple(p): i for i, p in enumerate(g.place.tolist())}
    pick = np.array([[index.get((c, r), index.get((c, r - 1))) for c in range(17)] for r in range(17)])
    e = g.eye - g.points(np.array([410.0]), np.array([548.0]), np.array([0.09]))[0]
    pick = pick[np.argsort(e[pick, 1].mean(1))[::-1]][:, np.argsort(-e[pick, 0].mean(0))]

    # from the light field's space to the app's: the same points seen by the same photos
    px, h, core, tri = (np.load(os.path.join(build, "proxy.npz"))[k] for k in ("px", "h", "core", "tri"))
    app = np.array([[q["to"] for q in row] for row in S["places"]]).reshape(17, 17, 4, 3).transpose(0, 1, 3, 2)
    some = np.random.default_rng(0).choice(len(px), 200, replace=False)
    X = g.points(px[:, 0].astype(float), px[:, 1].astype(float), h.astype(float))
    rows, seen = [], [(r, c) for r in range(0, 17, 4) for c in range(0, 17, 4)]
    look = lambda r, c, Y: (lambda q: (q[:, :2] / q[:, 2:] + 0.5) / [g.W, g.H])(np.c_[Y, np.ones(len(Y))] @ g.matrix(pick[r, c]).T)
    for r, c in seen:
        uv, M = look(r, c, X[some]), app[r, c]
        rows.append(np.stack([uv[:, k, None] * M[2] - M[k] for k in (0, 1)], 1))
    A = np.concatenate(rows, 1)
    Y = np.stack([np.linalg.lstsq(a[:, :3], -a[:, 3], rcond=None)[0] for a in A])
    T = np.linalg.lstsq(np.c_[X[some], np.ones(200)], Y, rcond=None)[0]                 # 4 x 3
    to_app = lambda Q: np.c_[Q, np.ones(len(Q))] @ T
    off = 0
    for r in range(17):
        for c in range(17):
            q = np.c_[to_app(X[some]), np.ones(200)] @ app[r, c].T
            off = max(off, np.abs((q[:, :2] / q[:, 2:] - look(r, c, X[some])) * [g.W, g.H]).max())
    print(f"app space found: photos agree to {off:.3f} pixels")
    assert off < 0.2, "the rows or columns are in another order"

    plate = Image.open(os.path.join(build, "plate.png"))
    m = (plate.width - g.W) // 2
    corner = g.points(np.array([-m, g.W + m, -m, g.W + m]) - 0.5, np.array([-m, -m, g.H + m, g.H + m]) - 0.5, np.zeros(4))
    # what the photos saw goes below the picture, not into an alpha channel: Safari on the iPhone turns colours black where alpha is 0
    q = np.asarray(plate)
    Image.fromarray(np.vstack([q[..., :3], q[..., 3:].repeat(3, 2)])).save(os.path.join(OUT, "field_sheet.webp"), quality=88, method=6)
    lamps = np.asarray(Image.open(os.path.join(build, "lamps.png"))).reshape(len(g.names), 32, 24, 3)
    Image.fromarray(lamps[pick.ravel()].reshape(-1, 24, 3)).save(os.path.join(OUT, "field_lamps.png"), optimize=True)
    blob = to_app(X).astype("<f4").tobytes() + tri.astype("<u4").tobytes() + np.uint8(core * 255).tobytes()
    with open(os.path.join(OUT, "field.bin.gz"), "wb") as f:
        f.write(gzip.compress(blob, 9, mtime=0))
    with open(os.path.join(OUT, "field.json"), "w") as f:
        json.dump(dict(vertices=len(px), triangles=len(tri), corners=[round(v, 5) for v in to_app(corner).ravel()], lamp=[24, 32]), f)
    print({n: os.path.getsize(os.path.join(OUT, n)) for n in ("field.json", "field.bin.gz", "field_sheet.webp", "field_lamps.png")})


if __name__ == "__main__":
    main(sys.argv[1])
