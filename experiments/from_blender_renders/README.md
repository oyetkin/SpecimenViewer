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

**[Open the splat](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=purple_flower_render)** (17 MB)

![Blender renders above, splat below](images/splat.jpg)

*Top: Blender renders at capture height, +30°, +60° and +90°. Bottom: the splat from the same cameras.*

71,268 splats, 5,000 steps, 45 minutes on 4 CPU cores. The petals keep their shape and markings all the way to straight above.

| | Trainer found | Used for the renders |
|---|---|---|
| Camera height angle | -6.59° | -6.60° |
| Camera roll | -1.36° | -1.35° |
| Pictures per turn | 259.18 | 259.14 |

It scores 28.1 dB on capture-height renders left out of training. The [photo-only splat](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=purple_flower)
scores 32.1 dB, but on photographs, so the two numbers are not a like-for-like comparison. Spot check on the
flower part of ring pictures it never saw, at full 420 x 560 size: 25.2 and 24.2 dB at +60° (two pictures), against 32.1 and 27.0 dB at
capture height. It is clearly weaker from above, and most of that error is in the throat.

What went wrong:

- **The throat is a blur.** The stamens and the green centre seen from above run together (right-hand picture).
  It was trained on pictures of 210 x 280 pixels, half the size of the renders.
- **Fog and streaks over the clay at capture height.** The splats that paint the table for the views from above
  are seen edge-on from the side.
- **The backdrop is missing** at capture height; the comparison picture puts plain grey behind the splat.

```bash
python blender_model/rings_for_splats.py /tmp/rings /tmp/splat_rings --every 5   # ring pictures and their cameras
cd gaussian_splatting
python train.py ../examples/360_render_purple_flower -out /tmp/splat_r --reverse --per_turn 259.1374 --iters 5000 \
    --extra_views /tmp/splat_rings --extra_prob 0.7 --extra_weight 1
```

Training log: [`splat_train_log.txt`](splat_train_log.txt).
