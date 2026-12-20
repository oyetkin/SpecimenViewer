"""Marching cubes on the SDF grid -> coloured triangle mesh (PLY and GLB, y up, metres-free units).

Vertex colour is the learned radiance seen head-on (view direction = -normal), so it is the
diffuse-looking colour of the surface without the highlights of any one photo."""
import math
import os
import sys

import numpy as np
import torch


@torch.no_grad()
def extract(model, level=0.0, keep_largest=True):
    from skimage.measure import marching_cubes
    sdf = model.sdf.data[0, 0].numpy()                       # [Z,Y,X]
    vox = model.voxel().numpy()                              # x,y,z
    # pad with "outside" so the surface closes where the specimen leaves the box (the base is
    # cut by the bottom of the frame): the mesh is then watertight, with a flat cut there
    sdf = np.pad(sdf, 1, constant_values=float(np.abs(sdf).max()))
    verts, faces, _, _ = marching_cubes(sdf, level, spacing=(vox[2], vox[1], vox[0]))
    verts = verts[:, ::-1] - vox + model.bmin.numpy()             # (z,y,x) -> (x,y,z) world
    faces = faces[:, ::-1]                                   # keep outward winding after axis swap
    import trimesh
    m = trimesh.Trimesh(verts, faces, process=True)
    if keep_largest:
        parts = m.split(only_watertight=False)
        if len(parts) > 1:
            big = max(parts, key=lambda p: len(p.faces))
            small = sum(len(p.faces) for p in parts) - len(big.faces)
            print(f"mesh: kept largest piece, dropped {len(parts) - 1} floaters ({small} faces)")
            m = big
    return m


@torch.no_grad()
def vertex_colors(model, verts):
    p = torch.from_numpy(np.asarray(verts, np.float32))
    grad = model.grad_grid()
    cols = []
    for i in range(0, len(p), 65536):
        q = p[i:i + 65536]
        g = model.sample(grad, q)
        n = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
        f = model.sample(model.feat, q)
        cols.append(model.color(f, n, model.band_dirs(-n)))
    return torch.cat(cols).clamp(0, 1).numpy()


def to_y_up(verts):
    """Rig coordinates have y pointing down the image; flip y and z (a 180 deg turn about x)."""
    v = verts.copy()
    v[:, 1] *= -1
    v[:, 2] *= -1
    return v


def coloured(model, m, linear=False):
    """linear=True for glTF, whose vertex colours are linear (the photos are sRGB)."""
    import trimesh
    cols = vertex_colors(model, m.vertices)
    if linear:
        cols = np.where(cols <= 0.04045, cols / 12.92, ((cols + 0.055) / 1.055) ** 2.4)
    rgba = np.concatenate([(cols * 255).astype(np.uint8), np.full((len(cols), 1), 255, np.uint8)], 1)
    return trimesh.Trimesh(to_y_up(np.asarray(m.vertices)), np.asarray(m.faces), vertex_colors=rgba, process=False)


def export(model, out, level=0.0, web_faces=200000, suffix="", elev=0.0):
    """mesh.ply (full resolution) and mesh.glb (decimated to web_faces for the browser viewer).
    Faces pointing up or down were never photographed head-on, so their colour is taken from the
    nearest photographed direction (the camera height, elev radians)."""
    if model.view_band is None:
        model.view_band = (math.sin(elev) - 0.05, math.sin(elev) + 0.05)
    m = extract(model, level)
    mesh = coloured(model, m)
    mesh.export(os.path.join(out, f"mesh{suffix}.ply"))
    print(f"mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, watertight={mesh.is_watertight} -> {out}/mesh{suffix}.ply")
    if len(m.faces) > web_faces:
        try:
            m = m.simplify_quadric_decimation(face_count=web_faces)
        except Exception as e:                       # fast-simplification not installed
            print("decimation unavailable:", e)
    web = coloured(model, m, linear=True)
    web.export(os.path.join(out, f"mesh{suffix}.glb"))
    print(f"web mesh: {len(web.faces)} faces -> {out}/mesh{suffix}.glb")
    return mesh


if __name__ == "__main__":
    import sdf_core as sc
    run = sys.argv[1]
    ck = torch.load(os.path.join(run, "model.pt"), weights_only=False)
    st = ck["state"]
    model = sc.SDFGrid(st["sdf"][0, 0].numpy(), ck["bmin"], ck["bmax"])
    model.feat = torch.nn.Parameter(st["feat"])
    model.load_state_dict(st)
    crop = "--crop" in sys.argv
    if crop:
        model.remove_floaters()
        c = model.auto_crop()
        if c:
            model.bake_crop(*c)
            print(f"crop: radius {c[0]:.3f}, floor y {c[1]:.3f}")
    elev = float(ck["rig"]["elev"])
    export(model, run, suffix="_cropped" if crop else "", elev=elev)
