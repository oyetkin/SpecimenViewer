# Splat and light field pipelines, fed with Blender renders

**The inputs here are generated.** They are renders of the [Blender model](../../blender_model/) of the purple flower, not
photographs: the 256 pictures of one turn at the scan's height, plus 52 pictures on each of 18 rings up to 90° above
it (1,192 in all, part of the [four-layer set](../../four_layer/)). The scan itself has only the one turn, so these runs
show what the same two pipelines do once the flower has been seen from above.

## Light field

**[Open the light field](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/purple_flower_render.html)** (26 MB)

![Light field at 0, 17, 45 and 80 degrees](images/light_field.jpg)

*Capture height, +17° (between two rings), +45° and +80°. Every pixel comes from one render, without mixing.*

From above it now shows real petal insides, where the [photo-only version](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/purple_flower.html)
has to fill in. What went wrong:

- **Calibration.** Working the camera out from the silhouettes of the sweep gave 4.0° below horizontal and a 12.5° field of view;
  the renders were made with 6.6° and 11°. One ring hardly notices, 19 rings do not fit together, so this build uses the known camera.
- **Speckles and gaps on the pale petal.** Its back is close to the backdrop's colour, so parts of it are cut out
  with the backdrop.
- **Lumpy shape.** The carved surface is thicker than the petals, which leaves thin outlines at some edges.

![Speckles, and the carved shape underneath](images/light_field_failures.jpg)

```bash
python light_field/lf_build.py examples/360_render_purple_flower -out runs/render --reverse --rings /tmp/rings \
    --per_turn 259.1374 --no_calibrate --fov 11 --elev -6.599 --tilt -1.3496 --axis_x 0.50399 --photo_iters 20
```

## Gaussian splat

Training; it will be added here.
