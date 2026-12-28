"""The flower with fine relief as a Blender file, under a sun that can be turned: yellow_flower_sunlit.blend, and a picture of it.

    python sunlit_blend.py              # after export_sun.py; a minute or two

Turn the object "Sun" to move the light. It starts where the sun stood in the photographs.
"""
import gzip
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image

from clean_blend import look
from scene import B

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../../multimodal_vr_app/yellow/sun")
TURN = np.array([1, -1, -1.0])


def picture(name, a, colour):
    """An image inside the .blend; a: rows from the top, 0 to 1."""
    im = bpy.data.images.new(name, a.shape[1], a.shape[0], alpha=False)
    im.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    im.pixels.foreach_set(np.concatenate([a[::-1], np.ones(a.shape[:2] + (1,))], -1).astype(np.float32).ravel())
    im.pack()
    return im


def leafy(name, through, tint):
    """Paint that lets a share of the light through. Returns the material and what its colour goes into."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out, add, front, back, mix = [N.new("ShaderNode" + k) for k in ("OutputMaterial", "AddShader", "BsdfDiffuse", "BsdfTranslucent", "Mix")]
    mix.data_type, mix.blend_type, mix.inputs["Factor"].default_value = "RGBA", "MULTIPLY", 1
    mix.inputs[7].default_value = (*[through * t for t in tint], 1)
    L.new(mix.outputs[2], back.inputs["Color"]); L.new(front.outputs[0], add.inputs[0]); L.new(back.outputs[0], add.inputs[1]); L.new(add.outputs[0], out.inputs[0])
    return m, N, L, (front, back, mix.inputs[6])


def main():
    sys.path.insert(0, os.path.join(HERE, "../../multimodal_vr_app/tools"))
    from bake_yellow import PIVOT
    with open(os.path.join(DATA, "flower.json")) as f:
        H = json.load(f)
    raw, n = gzip.open(os.path.join(DATA, "flower.bin.gz")).read(), H["vertices"]
    P = np.frombuffer(raw, np.int16, 4 * n).reshape(-1, 4)[:, :3] / 32767 * H["reach"] / H["unit"] * TURN + PIVOT
    Nn = np.frombuffer(raw, np.int8, 4 * n, 8 * n).reshape(-1, 4)[:, :3] / 127.0 * TURN
    C = np.frombuffer(raw, np.uint8, 4 * n, 12 * n).reshape(-1, 4) / 255.0
    U = np.frombuffer(raw, np.uint16, 2 * n, 16 * n).reshape(-1, 2) / 65535.0
    T = np.frombuffer(raw, np.uint32, 3 * H["triangles"], 20 * n).reshape(-1, 3)
    pic = np.asarray(Image.open(os.path.join(DATA, "petals.webp")).convert("RGB")) / 255.0
    half = len(pic) // 2
    paint = B.srgb(np.clip(np.array(H["PAINT"]) * np.exp((pic[half:, :, :1] * 2 - 1) * [0.35, 1.0, 1.6]), 0, 1))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine, sc.cycles.samples, sc.cycles.use_denoising = "CYCLES", 64, True
    sc.view_settings.view_transform = "Standard"
    petals, N, L, (front, back, tint) = leafy("Petals", 0.5, (1, 0.8, 0.3))
    im, nm, mp = N.new("ShaderNodeTexImage"), N.new("ShaderNodeTexImage"), N.new("ShaderNodeNormalMap")
    im.image, nm.image = picture("petal paint", paint, True), picture("petal relief", (pic[:half] * 2 - 1) * TURN / 2 + 0.5, False)
    mp.space = "OBJECT"
    L.new(im.outputs[0], front.inputs[0]); L.new(im.outputs[0], tint); L.new(nm.outputs[0], mp.inputs["Color"]); L.new(mp.outputs[0], front.inputs["Normal"]); L.new(mp.outputs[0], back.inputs["Normal"])
    mats = [petals]
    for name, share, t in (("Florets", 0.2, (1, 0.9, 0.3)), ("Receptacle and stem (assumed)", 0.12, (0.8, 1, 0.4))):
        m, N, L, (front, back, tint) = leafy(name, share, t)
        a = N.new("ShaderNodeVertexColor"); a.layer_name = "Paint"
        L.new(a.outputs[0], front.inputs[0]); L.new(a.outputs[0], tint)
        mats.append(m)
    for name, a, b, m in (("Petals", 0, H["petals"], mats[0]), ("Florets", H["petals"], H["florets"], mats[1]), ("Receptacle and stem (assumed)", H["florets"], H["triangles"], mats[2])):
        used, t = np.unique(T[a:b], return_inverse=True)
        t = t.reshape(-1, 3)
        q = P[used]                                             # faces look where the normals do
        turned = (np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]) * Nn[used][t].sum(1)).sum(1) < 0
        t[turned] = t[turned][:, ::-1]
        me = bpy.data.meshes.new(name)
        me.from_pydata(q.tolist(), [], t.tolist())
        me.shade_smooth()
        me.uv_layers.new(name="UV").data.foreach_set("uv", (np.c_[U[used][:, 0], 1 - U[used][:, 1]])[t.ravel()].astype(np.float32).ravel())
        c = me.color_attributes.new("Paint", "BYTE_COLOR", "POINT")
        c.data.foreach_set("color_srgb", C[used].astype(np.float32).ravel())
        if name != "Petals":
            me.normals_split_custom_set_from_vertices((Nn[used] / np.linalg.norm(Nn[used], axis=1, keepdims=True)).tolist())
        me.materials.append(m)
        sc.collection.objects.link(bpy.data.objects.new(name, me))
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy, sun.angle, sun.color = 2.36 * math.pi, math.radians(0.53), (0.93, 1.0, 0.97)
    ob = bpy.data.objects.new("Sun", sun)
    ob.rotation_mode, ob.rotation_quaternion = "QUATERNION", (Vector(np.array(H["sun"]) * TURN)).to_track_quat("Z", "Y")
    ob.location = Vector(np.array(H["sun"]) * TURN) * 60
    sc.collection.objects.link(ob)
    sc.world = bpy.data.worlds.new("Light from all sides")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.30, 0.22, 0.17, 1)
    wn, wl = sc.world.node_tree.nodes, sc.world.node_tree.links                 # the camera sees a dark backdrop
    dark, mix, path = [wn.new("ShaderNode" + k) for k in ("Background", "MixShader", "LightPath")]
    dark.inputs[0].default_value = (0.008, 0.009, 0.01, 1)
    wl.new(path.outputs["Is Camera Ray"], mix.inputs[0]); wl.new(wn["Background"].outputs[0], mix.inputs[1]); wl.new(dark.outputs[0], mix.inputs[2]); wl.new(mix.outputs[0], wn["World Output"].inputs[0])
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.clip_end = 1000
    sc.collection.objects.link(cam); sc.camera = cam
    look(sc, 0, 60, 5.4, 1200)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "yellow_flower_sunlit.blend"), compress=True)
    pics = []
    for j, (s, e, turn) in enumerate(((0, 88, 0), (0, 50, 140), (210, -30, 200))):
        look(sc, s, e, 5.2 if j < 2 else 4.2, 560)
        ob.rotation_quaternion = (Matrix.Rotation(math.radians(turn), 3, "Z") @ Vector(np.array(H["sun"]) * TURN) + Vector((0, 0, 0.35 * (j == 1) - 0.8 * (j == 2)))).to_track_quat("Z", "Y")
        sc.view_settings.exposure = (0, -1.0, -0.7)[j]          # a camera would do the same under a higher sun
        sc.render.filepath = os.path.join(HERE, f"work/blend_{j}.png")
        bpy.ops.render.render(write_still=True)
        pics.append(np.asarray(Image.open(sc.render.filepath).convert("RGB")))
    Image.fromarray(np.hstack(pics)).save(os.path.join(HERE, "images/sunlit_blend.jpg"), quality=90)


if __name__ == "__main__":
    main()
