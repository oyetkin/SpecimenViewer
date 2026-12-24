"""Independent check of the files in files/: closed, one piece, wall thickness, 3MF readable, texture inside.

    pip install trimesh rtree lxml networkx scipy pillow
    python check_print.py"""
import os
import zipfile

import numpy as np
import trimesh

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "files")
NS = {"c": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}


def bodies(path):
    from lxml import etree
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        tex = z.getinfo("3D/Textures/color.png").file_size
        root = etree.fromstring(z.read("3D/3dmodel.model"), etree.XMLParser(huge_tree=True))
    for o in root.iterfind(".//c:object", NS):
        v = np.array([[float(p.get(k)) for k in "xyz"] for p in o.iterfind(".//c:vertex", NS)])
        f = np.array([[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in o.iterfind(".//c:triangle", NS)])
        if len(v):
            yield o.get("name"), trimesh.Trimesh(v, f, process=False), tex


for name in ("flower_bare.3mf", "flower_in_block.3mf", "flower_in_block_30mm.3mf", "flower_in_block_20mm.3mf", "flower_in_block_10mm.3mf"):
    for body, m, tex in bodies(os.path.join(HERE, name)):
        print(f"{name} / {body}: closed {m.is_watertight}, consistent {m.is_winding_consistent}, "
              f"{m.volume / 1000:.2f} cm3, size {np.round(m.extents, 1)} mm, texture {tex // 1024} KB")
        if body == "Flower":                                    # inward ray from random surface points
            pts, fi = trimesh.sample.sample_surface(m, 3000, seed=0)
            n = m.face_normals[fi]
            hit, ray, _ = m.ray.intersects_location(pts - n * 1e-3, -n, multiple_hits=False)
            t = np.linalg.norm(hit - pts[ray], axis=1)
            print("   wall thickness mm, percentiles 1/5/25/50:", np.round(np.percentile(t, [1, 5, 25, 50]), 2),
                  f"; thinner than 0.8 mm: {100 * (t < 0.8).mean():.1f}% of the surface")
