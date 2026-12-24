"""Turn the Blender flower into closed solids that a full-colour PolyJet printer can make.

    pip install bpy numpy scipy pillow manifold3d
    python make_print.py            # writes files/flower_bare.* and files/flower_in_block*.*

The Blender model is made of sheets without thickness. Every sheet is thickened, every tube is
capped, and all parts are merged into one closed solid. The texture coordinates survive the merge,
so the paint is the paint of the Blender model, collected in one texture (files/flower_color.png).

    bare    50 mm high, walls of 1 mm and stamens of 1.5 mm, because it has to survive handling
    block   a clear 40 x 40 x 50 mm block with the flower inside; petals of 1 mm (thinner ones print see-through), finer stamens;
            also as blocks 30, 20 and 10 mm high, with thinner petals
"""
import argparse
import os
import zipfile

import bpy
import manifold3d as m3
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
HEIGHT = 50.0                   # mm, finished height of either version
PUTTY_CUT = -2.45               # model mm: the putty is cut flat here
SHEET, STAMEN = {"bare": 1.0}, {"bare": 1.5}            # printed mm: wall, smallest stamen diameter
BLOCKS = {              # height -> clear resin around the flower, wall, smallest stamen diameter (printed mm)
    50: (3.0, 1.0, 1.0),
    30: (1.8, 0.7, 0.7),        # from here on below the shops' 1 mm: the resin carries the petals, but see README
    20: (1.2, 0.5, 0.5),
    10: (0.7, 0.3, 0.35)}
STEM = {"bare": 2.0}
PLAIN = {"Ovary": (0.2, 0.3, 0.07), "Receptacle": (0.2, 0.3, 0.07), "Style": (0.4, 0.38, 0.55)}  # linear RGB


def srgb8(c):
    c = np.asarray(c, float)
    return np.round(255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)).astype(np.uint8)


# ---------------------------------------------------------------- reading the Blender file
class Patch:
    """A grid of points [mu, mv, 3] with outward normals, texture position (v, u) per grid point."""

    def __init__(self, ob):
        me = ob.data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        q = np.empty(len(me.polygons) * 4, int)
        me.polygons.foreach_get("vertices", q)
        q = q.reshape(-1, 4)
        # vertices are stored as u * mv + v: the smallest step between neighbours in a quad is 1, the other mv
        d = np.abs(q[:, :1] - q[:, [1, 3]])
        mv = int(d[d > 1].min())
        mu = len(co) // mv
        self.P = co.reshape(mu, mv, 3)
        self.periodic = len(q) == mu * (mv - 1)
        n = np.zeros_like(co)
        a, b, c, e = (co[q[:, i]] for i in range(4))
        fn = np.cross(c - a, e - b)
        for i in range(4):
            np.add.at(n, q[:, i], fn)
        self.N = (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)).reshape(mu, mv, 3)
        # does the grid's own du x dv point outward?
        pu = np.roll(self.P, -1, 0) - self.P if self.periodic else np.gradient(self.P, axis=0)
        self.sign = np.sign((np.cross(pu, np.gradient(self.P, axis=1)) * self.N).sum())
        self.name = ob.name


def read_blend(path):
    bpy.ops.wm.open_mainfile(filepath=path)
    patches, images, solids = {}, {}, {}
    for ob in bpy.data.objects:
        if ob.type == "MESH" and any(c.name in ("Flower", "Mount") for c in ob.users_collection):
            patches[ob.name] = Patch(ob)
            for side in ("outer", "inner"):
                im = bpy.data.images[f"{ob.name}_{side}"]
                a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
                im.pixels.foreach_get(a)
                a = a.reshape(im.size[1], im.size[0], 4)[..., :3]           # row 0 at the bottom, as UV y
                images[ob.name, side] = np.round(a * 255).astype(np.uint8)
    dg = bpy.context.evaluated_depsgraph_get()
    tb = bpy.data.objects["Turntable"].matrix_world.inverted()
    for ob in bpy.data.objects:
        if "(assumed)" in ob.name:
            me = ob.evaluated_get(dg).to_mesh()
            me.calc_loop_triangles()
            M = tb @ ob.matrix_world
            v = np.array([M @ p.co for p in me.vertices])
            solids[ob.name.split(" (")[0]] = (v, np.array([t.vertices for t in me.loop_triangles]))
            ob.evaluated_get(dg).to_mesh_clear()
    return patches, images, solids


# ---------------------------------------------------------------- one texture for everything
def make_atlas(images, width=2048, pad=4):
    """Shelf packing. Returns the picture (row 0 at the bottom) and key -> (x, y, w, h)."""
    pics = dict(images)
    pics.update({(n, "outer"): np.tile(srgb8(c), (16, 16, 1)) for n, c in PLAIN.items()})
    order = sorted((k for k in pics if k != ("Putty", "inner")), key=lambda k: -pics[k].shape[0])
    x = y = shelf = 0
    place = {}
    for k in order:
        h, w = pics[k].shape[:2]
        if x + w + 2 * pad > width:
            x, y, shelf = 0, y + shelf, 0
        place[k] = (x + pad, y + pad, w, h)
        x, shelf = x + w + 2 * pad, max(shelf, h + 2 * pad)
    H = int(np.ceil((y + shelf) / 256) * 256)
    atlas = np.zeros((H, width, 3), np.uint8)
    for k, (px, py, w, h) in place.items():
        atlas[py - pad:py + h + pad, px - pad:px + w + pad] = np.pad(pics[k], ((pad, pad), (pad, pad), (0, 0)), "edge")
    return atlas, place


class Atlas:
    def __init__(self, images):
        self.img, self.place = make_atlas(images)

    def uv(self, name, side, s, t):
        x, y, w, h = self.place[name, side]
        H, W = self.img.shape[:2]
        return np.stack([(x + 0.5 + np.clip(s, 0, 1) * (w - 1)) / W, (y + 0.5 + np.clip(t, 0, 1) * (h - 1)) / H], -1)


# ---------------------------------------------------------------- solids
class Builder:
    def __init__(self):
        self.v, self.f, self.n = [], [], 0

    def grid(self, P, uv, flip):
        """P, uv: [a, b, .]; faces point along dP/da x dP/db, or the other way with flip."""
        a, b = P.shape[:2]
        i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing="ij")
        q = (i * b + j).ravel()
        f = np.concatenate([np.stack([q, q + b, q + b + 1], 1), np.stack([q, q + b + 1, q + 1], 1)])
        self.add(np.concatenate([P, uv], -1).reshape(-1, 5), f[:, ::-1] if flip else f)

    def fan(self, ring, uv, flip):
        """Closes a ring of points with a fan about its centre; ring[0] == ring[-1]."""
        c = np.concatenate([ring[:-1].mean(0), uv[:-1].mean(0)])
        k = len(ring)
        f = np.stack([np.full(k - 1, k), np.arange(k - 1), np.arange(1, k)], 1)
        self.add(np.vstack([np.concatenate([ring, uv], 1), c]), f[:, ::-1] if flip else f)

    def add(self, v, f):
        self.v.append(v)
        self.f.append(f + self.n)
        self.n += len(v)

    def solid(self, what):
        v, f = np.concatenate(self.v), np.concatenate(self.f)
        # points in the same place but with another texture position are one corner of the solid
        key = np.round(v[:, :3] * 1e5).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        rep = first[inv.ravel()]
        t = rep[f]
        f = f[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
        src = np.flatnonzero(rep != np.arange(len(v)))
        try:
            man = m3.Manifold(m3.Mesh(v.astype(np.float32), f.astype(np.uint32), merge_from_vert=src.astype(np.uint32),
                                      merge_to_vert=rep[src].astype(np.uint32)))
        except m3.ManifoldError as e:
            raise RuntimeError(f"{what}: {e}") from e
        if man.status() != m3.Error.NoError or man.volume() <= 0:
            raise RuntimeError(f"{what}: {man.status()}, volume {man.volume():.3f}")
        return man


def close(a):
    return np.concatenate([a, a[:1]])


def grid_uv(p):
    mu, mv = p.P.shape[:2]
    n = mu + 1 if p.periodic else mu
    t, s = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, mv), indexing="ij")
    return s, t


def sheet(p, atlas, thick):
    """Leaf or open tube: offset half the thickness to both sides and close the rim."""
    s, t = grid_uv(p)
    P, N = (close(p.P), close(p.N)) if p.periodic else (p.P, p.N)
    A, B = P + N * thick / 2, P - N * thick / 2
    ua, ub = atlas.uv(p.name, "outer", s, t), atlas.uv(p.name, "inner", s, t)
    b = Builder()
    neg = p.sign < 0
    b.grid(A, ua, neg)
    b.grid(B, ub, not neg)
    rims = [(np.s_[:, 0], not neg), (np.s_[:, -1], neg)]
    if not p.periodic:
        rims += [(np.s_[0, :], neg), (np.s_[-1, :], not neg)]
    for e, flip in rims:
        b.grid(np.stack([A[e], B[e]], 1), np.stack([ub[e], ub[e]], 1), flip)     # the inside's colour: the outside is pale
    return b.solid(p.name)


def rod(p, atlas, min_diameter):
    """Closed tube with capped ends, widened about its centre line where it is thinner than the minimum."""
    c = p.P.mean(0, keepdims=True)
    r = np.linalg.norm(p.P - c, axis=-1, keepdims=True)
    P = c + (p.P - c) * np.maximum(1, min_diameter / 2 / np.maximum(r.mean(0, keepdims=True), 1e-6))
    s, t = grid_uv(p)
    P, uv = close(P), atlas.uv(p.name, "outer", s, t)
    b = Builder()
    neg = p.sign < 0
    b.grid(P, uv, neg)
    b.fan(P[:, 0], uv[:, 0], not neg)
    b.fan(P[:, -1], uv[:, -1], neg)
    return b.solid(p.name)


def plain(name, v, f, atlas, s=0.5, t=0.5):
    """A solid in the one colour found at (s, t) of its texture."""
    uv = np.repeat(atlas.uv(name, "outer", np.array([s]), np.array([t])), len(v), 0)
    b = Builder()
    b.add(np.concatenate([v, uv], 1), f)
    return b.solid(name)


def foot(stamen, tube, atlas, diameter):
    """The fitted filaments end just short of the flower tube. This rod carries them into its wall."""
    c, r = stamen.P.mean(0), diameter / 2
    q = tube.P.reshape(-1, 3)
    end = q[np.argmin(np.linalg.norm(q - c[0], axis=1))]
    a, b = m3.Manifold.sphere(r, 24).translate(c[1]), m3.Manifold.sphere(r, 24).translate(end)
    me = m3.Manifold.batch_hull([a, m3.Manifold.sphere(r, 24).translate(c[0]), b]).to_mesh()
    return plain(stamen.name, np.asarray(me.vert_properties)[:, :3].astype(float), np.asarray(me.tri_verts).astype(int),
                 atlas, 0.1)


def rounded_box(size, r):
    """Box with rounded upright edges, standing on z = 0."""
    x, y, z = size
    cs = m3.CrossSection.square((x - 2 * r, y - 2 * r), True).offset(r, m3.JoinType.Round, 2.0, 64)
    return cs.extrude(z)


def assemble(patches, solids, atlas, version, scale):
    mm = 1 / scale                                              # one printed mm in model units
    parts = []
    for n, p in patches.items():
        if n.startswith(("Petal", "Sepal", "Tube")):
            parts.append(sheet(p, atlas, SHEET[version] * mm))
        elif n.startswith(("Filament", "Anther")):
            parts.append(rod(p, atlas, STAMEN[version] * mm))
            if n.startswith("Filament"):
                width = 2 * np.linalg.norm(p.P[:, 0] - p.P[:, 0].mean(0), axis=1).mean()
                parts.append(foot(p, patches["Tube"], atlas, max(width, STAMEN[version] * mm)))
        elif n == "Stem":
            parts.append(rod(p, atlas, STEM.get(version, 0) * mm))
        elif n == "Putty":
            parts.append(rod(p, atlas, 0))
    parts += [plain(n, v, f, atlas) for n, (v, f) in solids.items()]
    whole = m3.Manifold.batch_boolean(parts, m3.OpType.Add)
    whole = whole.trim_by_plane((0, 0, 1), PUTTY_CUT)
    pieces = sorted(whole.decompose(), key=lambda d: -d.volume())
    loose = [d.volume() * scale ** 3 for d in pieces[1:]]       # specks and pinholes where sheets cross
    if any(abs(v) > 0.1 for v in loose):
        raise RuntimeError(f"loose pieces, mm3: {loose}")
    return pieces[0]


def centre(man, x=None, y=None):
    b = man.bounding_box()
    return man.translate((-(b[0] + b[3]) / 2 if x is None else -x, -(b[1] + b[4]) / 2 if y is None else -y, -b[2]))


# ---------------------------------------------------------------- output
def arrays(man, textured):
    """Positions, texture positions and faces, with one index per corner of the solid."""
    me = man.to_mesh()
    vp = np.asarray(me.vert_properties, float)
    f = np.asarray(me.tri_verts).astype(int)
    rep = np.arange(len(vp))
    rep[np.asarray(me.merge_from_vert, int)] = np.asarray(me.merge_to_vert, int)
    while (rep[rep] != rep).any():
        rep = rep[rep]
    used, inv = np.unique(rep[f], return_inverse=True)
    return vp[used, :3], vp[:, 3:5] if textured else None, inv.reshape(-1, 3), f


def write_obj(path, bodies, texture):
    """bodies: (name, manifold, textured). Clear bodies get a transparent material called Clear."""
    mtl = os.path.splitext(os.path.basename(path))[0] + ".mtl"
    with open(os.path.join(os.path.dirname(path), mtl), "w") as fh:
        fh.write(f"newmtl Color\nKd 1 1 1\nmap_Kd {texture}\n")
        if any(not t for _, _, t in bodies):
            fh.write("\nnewmtl Clear\nKd 1 1 1\nd 0.05\nNi 1.5\nillum 7\n")
    nv = nt = 1
    with open(path, "w") as fh:
        fh.write(f"# millimetres, z up\nmtllib {mtl}\n")
        for name, man, textured in bodies:
            v, uv, fv, ft = arrays(man, textured)
            fh.write(f"o {name}\n")
            fh.writelines("v %.4f %.4f %.4f\n" % tuple(r) for r in v)
            if textured:
                fh.writelines("vt %.5f %.5f\n" % tuple(r) for r in uv)
                fh.write("usemtl Color\n")
                fh.writelines("f %d/%d %d/%d %d/%d\n" % tuple(r)
                              for r in np.stack([fv + nv, ft + nt], -1).reshape(-1, 6))
                nt += len(uv)
            else:
                fh.write("usemtl Clear\n")
                fh.writelines("f %d %d %d\n" % tuple(r) for r in fv + nv)
            nv += len(v)


def zip_obj(folder, stem, texture):
    """OBJ, material file and texture in one ZIP: the form in which most shops take a coloured OBJ."""
    with zipfile.ZipFile(os.path.join(folder, stem + "_obj.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in (stem + ".obj", stem + ".mtl", texture):
            z.write(os.path.join(folder, f), f)


def write_stl(path, man):
    v, _, f, _ = arrays(man, False)
    rec = np.zeros(len(f), np.dtype([("n", "<3f4"), ("t", "<9f4"), ("a", "<u2")]))
    rec["t"] = v[f].reshape(-1, 9)
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + np.uint32(len(f)).tobytes() + rec.tobytes())


def write_3mf(path, bodies, texture_png):
    """3MF core plus materials extension: textured bodies use the texture, clear bodies a transparent colour."""
    res, items = [], []
    res.append('<m:texture2d id="1" path="/3D/Textures/color.png" contenttype="image/png"/>')
    res.append('<basematerials id="2"><base name="Clear" displaycolor="#FFFFFF10"/></basematerials>')
    i = 3
    for name, man, textured in bodies:
        v, uv, fv, ft = arrays(man, textured)
        vs = "".join('<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(r) for r in v)
        if textured:
            res.append(f'<m:texture2dgroup id="{i}" texid="1">' +
                       "".join('<m:tex2coord u="%.5f" v="%.5f"/>' % tuple(r) for r in uv) + "</m:texture2dgroup>")
            ts = "".join('<triangle v1="%d" v2="%d" v3="%d" pid="%d" p1="%d" p2="%d" p3="%d"/>' % (*a, i, *b)
                         for a, b in zip(fv, ft))
            head = f'pid="{i}" pindex="0"'
            i += 1
        else:
            ts = "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(r) for r in fv)
            head = 'pid="2" pindex="0"'
        res.append(f'<object id="{i}" type="model" name="{name}" {head}><mesh><vertices>{vs}</vertices>'
                   f'<triangles>{ts}</triangles></mesh></object>')
        items.append(i)
        i += 1
    if len(items) > 1:                                          # keep the bodies in register: one object of parts
        res.append(f'<object id="{i}" type="model"><components>' + "".join(f'<component objectid="{k}"/>' for k in items) +
                   "</components></object>")
        items = [i]
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
             'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"><resources>' + "".join(res) +
             "</resources><build>" + "".join(f'<item objectid="{k}"/>' for k in items) + "</build></model>")
    rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
                   'relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-'
                   '3dmodel+xml"/><Default Extension="png" ContentType="image/png"/></Types>')
        z.writestr("_rels/.rels", f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{rel}"><Relationship '
                   'Target="/3D/3dmodel.model" Id="r0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
                   "</Relationships>")
        z.writestr("3D/_rels/3dmodel.model.rels", f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{rel}">'
                   '<Relationship Target="/3D/Textures/color.png" Id="r1" Type="http://schemas.microsoft.com/'
                   '3dmanufacturing/2013/01/3dtexture"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)
        z.write(texture_png, "3D/Textures/color.png")


def report(name, man):
    b = man.bounding_box()
    print(f"{name}: {b[3]-b[0]:.1f} x {b[4]-b[1]:.1f} x {b[5]-b[2]:.1f} mm, {man.volume()/1000:.2f} cm3, "
          f"{man.surface_area()/100:.1f} cm2, {man.num_tri()} triangles, {len(man.decompose())} piece(s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", default=os.path.join(HERE, "../blender_model/purple_flower.blend"))
    ap.add_argument("--out", default=os.path.join(HERE, "files"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    patches, images, solids = read_blend(a.blend)
    atlas = Atlas(images)
    tex = "flower_color.png"
    Image.fromarray(atlas.img[::-1]).save(os.path.join(a.out, tex))
    top = max(p.P[..., 2].max() for n, p in patches.items() if n != "Putty")

    scale = (HEIGHT - SHEET["bare"] / 2) / (top - PUTTY_CUT)
    bare = centre(assemble(patches, solids, atlas, "bare", scale).scale((scale,) * 3))
    report("bare", bare)
    write_obj(os.path.join(a.out, "flower_bare.obj"), [("Flower", bare, True)], tex)
    write_3mf(os.path.join(a.out, "flower_bare.3mf"), [("Flower", bare, True)], os.path.join(a.out, tex))
    zip_obj(a.out, "flower_bare", tex)

    fl = np.concatenate([p.P.reshape(-1, 3) for n, p in patches.items() if n != "Putty"])
    mid = (fl.min(0) + fl.max(0)) / 2                           # centre on the flower, not on the wider putty
    for h, (margin, sheet_mm, stamen_mm) in BLOCKS.items():
        SHEET["block"], STAMEN["block"] = sheet_mm, stamen_mm
        side, stem = 0.8 * h, "flower_in_block" + ("" if h == HEIGHT else f"_{h}mm")
        scale = (h - 2 * margin) / (top - PUTTY_CUT)
        inside = assemble(patches, solids, atlas, "block", scale).scale((scale,) * 3)
        inside = centre(inside, mid[0] * scale, mid[1] * scale)
        trim = rounded_box((side - 2 * margin, side - 2 * margin, h), 0.06 * h)     # trims the putty to the block
        inside = (inside ^ trim).translate((0, 0, margin))
        outside = rounded_box((side, side, h), 0.02 * h)
        clear = outside - inside
        report(f"inside the {h} mm block", inside)
        report("   clear resin", clear)
        bodies = [("Flower", inside, True), ("Clear_block", clear, False)]
        write_obj(os.path.join(a.out, stem + ".obj"), bodies, tex)
        write_3mf(os.path.join(a.out, stem + ".3mf"), bodies, os.path.join(a.out, tex))
        zip_obj(a.out, stem, tex)
        write_stl(os.path.join(a.out, stem + "_outside.stl"), outside)


if __name__ == "__main__":
    main()
