"""Pictures of the print files: python render_print.py  ->  images/*.png (Cycles, CPU).

Loads the OBJ files that go to the printer, so the pictures show what is in them."""
import math
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))


def light(name, pos, size, power):
    li = bpy.data.lights.new(name, "AREA")
    li.size, li.energy = size, power
    ob = bpy.data.objects.new(name, li)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = pos
    ob.rotation_euler = Vector(pos).to_track_quat("Z", "Y").to_euler()


def scene(obj, size, samples, height=50):
    """height: of the print in mm; it is drawn enlarged to 50."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    bpy.ops.wm.obj_import(filepath=os.path.join(HERE, "files", obj), forward_axis="Y", up_axis="Z")
    for ob in list(sc.objects):
        if ob.type != "MESH":
            continue
        for p in ob.data.materials:
            nt = p.node_tree
            pr = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            pr.inputs["Roughness"].default_value = 0.4
        if ob.name.startswith("Clear"):                         # the resin is bonded to the flower, so there is no
            bpy.data.objects.remove(ob)                         # inner surface to see: draw the plain block instead
            bpy.ops.wm.stl_import(filepath=os.path.join(HERE, "files", obj.replace(".obj", "_outside.stl")))
            g = bpy.data.materials.new("Resin")
            g.use_nodes = True
            pr = g.node_tree.nodes["Principled BSDF"]
            pr.inputs["Roughness"].default_value = 0.0
            pr.inputs["Transmission Weight"].default_value = 1.0
            pr.inputs["IOR"].default_value = 1.5
            bpy.context.object.data.materials.append(g)
    for ob in sc.objects:
        ob.scale = [v * 50 / height for v in ob.scale]
    bpy.ops.mesh.primitive_plane_add(size=2000, location=(0, 0, -0.05))
    m = bpy.data.materials.new("Table")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.55, 0.55, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    bpy.context.object.data.materials.append(m)
    light("Key", (-120, -120, 160), 90, 260000)
    light("Fill", (170, -60, 90), 120, 90000)
    light("Back", (30, 180, 140), 120, 120000)
    w = bpy.data.worlds.new("World")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.6, 0.6, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    sc.world = w
    cam = bpy.data.cameras.new("Camera")
    cam.lens, cam.clip_end = 85, 5000
    sc.camera = bpy.data.objects.new("Camera", cam)
    sc.collection.objects.link(sc.camera)
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising = samples, True
    sc.cycles.max_bounces, sc.cycles.transmission_bounces = 12, 12
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = True    # light has to reach through the resin
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x = sc.render.resolution_y = size
    sc.render.use_persistent_data = True
    return sc


def shoot(sc, angle, elev, path, dist=215, aim=24):
    a, e = math.radians(angle), math.radians(elev)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    sc.camera.location = Vector((0, 0, aim)) + d * dist
    sc.camera.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "images")
    size, samples = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (900, 96)
    for obj, tag, height in (("flower_bare.obj", "bare", 50), ("flower_in_block.obj", "block", 50),
                             ("flower_in_block_30mm.obj", "block30", 30), ("flower_in_block_20mm.obj", "block20", 20), ("flower_in_block_10mm.obj", "block10", 10)):
        sc = scene(obj, size, samples, height)
        for i, (a, e) in enumerate(((-70, 18), (30, 12), (-70, 60))):
            shoot(sc, a, e, os.path.join(out, f"{tag}_{i}.png"))
