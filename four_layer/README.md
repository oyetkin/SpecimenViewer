# Four layers: real scan, render, wireframe, point cloud

**[Open the viewer](https://oyetkin.github.io/SpecimenViewer/)** (also the site's main page; it has *Enter VR*).

One flower, four pictures of it from the same camera. Keys 1 to 4 or the buttons switch layer.
The [multimodal VR app](../multimodal_vr_app/) has the same layers with faster pictures and as live 3D.

![The four layers at capture height and from 45 degrees above](images/layers.jpg)

| Layer | What it is | Views |
|---|---|---|
| 1 Real scan | The [microscope photographs](../examples/360_scan_purple_flower/) | 256 around, one height |
| 2 Blender render | The [fitted model](../blender_model/) rendered in Cycles. **Not photographs**: what the scan camera could not see, mainly the throat and part of the petals' insides, is filled in or assumed | 256 around × 19 heights |
| 3 Wireframe | Every few grid lines of the model's meshes, all of them on the anthers, on black; surfaces in front hide what is behind. Stored without loss, so the thin lines stay sharp | 256 × 19 |
| 4 Point cloud | 23,000 evenly spaced points on the same surfaces, on black, in a brightened version of the colour the lamps give each part in layer 2. Points on hidden surfaces are left out, so nothing shows through the gaps | 256 × 19 |

## Alignment

Every layer uses the scan's own turntable steps (1.39°), lens, picture size and eyepiece edge, so a switch
changes the drawing and not the view. Shifting the renders against the photographs by up to 4 pixels and 3 turntable steps
in every combination (25 angles) gave the best match at no shift and the same step, so no correction is applied. What
still moves in a switch is where the model differs from the flower: petal edges by a pixel or two, sepal curls by more.

The real scan has only one height. Switching to it from above first glides down, ring by ring, to the height
where the photographs were taken, and switches there. The heights are degrees above the scan camera, which itself looked
up at the flower from 6.6° below, so the "90°" ring is 83.4° above the horizontal.

![Rings from the capture height to 90 degrees](images/rings.jpg)

*Layer 2. Rows from the bottom: capture height, then +15° to +90°. Columns: scan frames 256, 216, 176, 136, 96 and 56.*

## VR

Move your head sideways to look round the flower and up or down to change ring; the thumbstick or a pinch turns and
tilts further; the layer names beside the photo, or the panel, switch layer. On the high rings the eyes sit further apart along the ring (up to 24°) and
each picture is rolled back upright. Without that, two neighbouring pictures from above differ by a spin and show no depth.

![Left and right eye](images/vr_eyes.jpg)

*What the left and right eye get at capture height, +40°, +70° and +90°.* VR was checked with a simulated headset in a desktop
browser, not on a real one.

## Files

`1_real_scan/` to `4_point_cloud/` hold the pictures, one file per ring: its 256 WebP images one after the other (an image program shows only the first). The page loads all of them
(about 325 MB) into memory at launch and unpacks as many as fit, nearest rings first. It has to be on a web server (`python -m http.server`), not opened from disk.

```bash
cd blender_model
python render_rings.py --out /tmp/rings --worker 0/2 --threads 2 & python render_rings.py --out /tmp/rings --worker 1/2 --threads 2
python render_layers.py --out /tmp/layers --match /tmp/rings          # wireframe/ and point_cloud/
cd ..
python four_layer/build.py /tmp/rings /tmp/layers                     # WebP, scan.inf, then pack360.py
```

The renders took about two hours on 4 CPU cores, the wireframe and points about one more. `pack360.py` takes the
layers' differing structure from their folders: a plain `Frame####.png` sweep next to folders with a `scan.inf`.
