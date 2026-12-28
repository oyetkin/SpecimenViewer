"""The Blender scene with clean paint in soft light: yellow_flower_clean.blend, and pictures of it.

    python clean_blend.py               # after delight.py, disc.py, scene.py; a few minutes
"""
import math
import os

import numpy as np
from PIL import Image

from finish import IMG, hstack, text
from scene import B, clean_scene, orbit, AX, CENTRE, UNIT


def look(sc, spin, elev, dist, size):
    """The camera of the web viewer, in the scene's millimetres."""
    R, t = orbit(spin, elev, dist)
    eye = AX.T @ (-R.T @ t) * UNIT + CENTRE
    M = np.eye(4)
    for k, ax in enumerate((R[0], -R[1], -R[2])):
        M[:3, k] = AX.T @ ax
    M[:3, 3] = eye
    cam = sc.camera
    cam.matrix_world = B.Matrix(M.tolist())
    cam.data.sensor_fit, cam.data.sensor_height, cam.data.sensor_width, cam.data.lens = "VERTICAL", 24, 24, 2.255 * 24
    sc.render.resolution_x = sc.render.resolution_y = size


GAIN = np.array([1.75, 1.9, 1.75])                              # as in the VR app (bake_yellow.py)


def shown(c):
    c = c * GAIN
    top = c.max(-1, keepdims=True)
    return B.srgb(np.where(top > 0.6, c * (1 - 0.4 * np.exp((0.6 - top) / 0.4)) / np.maximum(top, 1e-6), c))


def main():
    import bpy
    sc, _ = clean_scene()
    here = os.path.dirname(os.path.abspath(__file__))
    look(sc, 0, 52, 6.0, 1400)
    sc.view_settings.exposure = math.log2(1.75)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(here, "yellow_flower_clean.blend"), compress=True)
    sc.view_settings.exposure = 0
    # a dark backdrop for the eye of the camera only
    N, L = sc.world.node_tree.nodes, sc.world.node_tree.links
    dark, mix, path = N.new("ShaderNodeBackground"), N.new("ShaderNodeMixShader"), N.new("ShaderNodeLightPath")
    dark.inputs[0].default_value = (0.004, 0.005, 0.006, 1)
    L.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    L.new(N["Background"].outputs[0], mix.inputs[1]); L.new(dark.outputs[0], mix.inputs[2]); L.new(mix.outputs[0], N["World Output"].inputs[0])
    pics = []
    for s, e in ((0, 88), (20, 35), (200, 2), (250, -38)):
        look(sc, s, e, 5.6, 620)
        pics.append(Image.fromarray((shown(B.render(sc, 1.0, 48)) * 255 + 0.5).astype(np.uint8)))
    text(pics[0], "Blender model, clean paint, soft light")
    hstack(pics, 0).save(os.path.join(IMG, "clean_model.jpg"), quality=90)


if __name__ == "__main__":
    main()
