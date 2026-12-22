# Purple flower, rendered: every scan step on 19 rings, with VR

**[Open the viewer](https://oyetkin.github.io/SpecimenViewer/examples/360_render_purple_flower_rings/)**
(@@SIZE@@ MB, one file). On a headset, open the same page in its browser and press *Enter VR*.

**These are Blender renders of a [fitted model](../../blender_model/), not photographs.** What the scan camera
could not see from its height, mainly the throat and part of the petals' insides, is filled in or assumed.

![Rings from the capture height to 90 degrees](overview.jpg)

*Rows from the bottom: capture height, then +15° to +90°. Columns: scan frames 256, 216, 176, 136, 96 and 56.*

## Matching the scan

| | |
|---|---|
| Around | 256 pictures, 1.39° apart, the same steps as [`360_scan_purple_flower`](../360_scan_purple_flower/) |
| Up | 19 rings, 5° apart, from the scan's own camera height (0) to 90° above it |
| Names | `Frame<ring>_<scan frame>.webp`: `Frame000_017.webp` has the camera of the photograph `Frame0017.png`, `Frame045_017.webp` is the same turntable position from 45° higher |
| Size | 420 × 560, as the scan. WebP here; the capture-height ring is also in [`360_render_purple_flower`](../360_render_purple_flower/) as lossless PNG |

The scan camera looked up at the flower from about 6.6° below, so the "90°" ring is 83.4° above the
horizontal. As in the scan, 256 steps stop 3 steps short of a full turn.

## Viewer and VR

Drag or use the arrow keys: left and right turn, up and down change ring. In VR:

- move your head sideways to look round the flower and **up or down to change ring**;
- the thumbstick, or dragging with a pinch, turns and tilts it further;
- the high rings keep real depth. Looking down, turning the table mostly spins the picture, so two neighbouring
  pictures would show no depth and a twist. The viewer puts the eyes further apart along the ring there (up to
  24°) and rolls each picture back upright.

![Left and right eye on four rings](vr_eyes.jpg)

*What the left and right eye get at capture height, +40°, +70° and +90°.*

VR was checked with a simulated headset in a desktop browser, not on a real one.

## How it was made

```bash
cd blender_model
python render_rings.py --out rings --worker 0/2 --threads 2 & python render_rings.py --out rings --worker 1/2 --threads 2
cd ..
python pack360.py examples/360_render_purple_flower_rings -frames360 259.137 -ring_elev -6.6 -quality 82 \
    -out examples/360_render_purple_flower_rings/index.html
```

The renders took about two hours on 4 CPU cores (6 light samples per pixel, then denoised).
