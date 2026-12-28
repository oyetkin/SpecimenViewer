# SpecimenViewer

**[Open the VR viewer](https://oyetkin.github.io/SpecimenViewer/)**: flowers from microscope and stepper scans as live 3D objects, on screen or in a headset with *Enter VR*. No app needed.

[![The yellow flower in the headset: the board that explains hands and controllers, the sun to pick up, the layers](multimodal_vr_app/images/hands_and_sun.jpg)](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow&l=8)

*In an emulated headset, with controllers and with hands. The flower is generated from the [Blender model](yellow_flower/), its paint and relief from the photographs. Original scan by Bünyamin Emre Efe.*

- **Live 3D and VR:** [purple flower](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=purple) · [yellow flower](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow) · [☀ sunlit flower, move the sun by hand](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow&l=8). How it works: [`multimodal_vr_app/`](multimodal_vr_app/)
- **Photographs, also in VR:** [four layers: real scan, Blender render, wireframe, point cloud](https://oyetkin.github.io/SpecimenViewer/four_layer/) · [purple flower](https://oyetkin.github.io/SpecimenViewer/360_scan_purple_flower.html) · [seedling](https://oyetkin.github.io/SpecimenViewer/360_scan_seedling.html) · [white flower](https://oyetkin.github.io/SpecimenViewer/360_scan_white_flower.html) · [flower bud](https://oyetkin.github.io/SpecimenViewer/360_scan_flower_bud.html) · [LED](https://oyetkin.github.io/SpecimenViewer/360_scan_led.html)

*All views* on every page leads to every other one. The list is in [`views.js`](views.js).

## Pack your own scan

`pack360.py` packs turntable / multi-layer specimen scans into a single self-contained HTML viewer (drag to rotate, switch layers, WebXR stereo mode for VR headsets).

### Requirements

Python 3 and Pillow (`pip install pillow`). PyAV is only needed for `-codec h264`.

### Usage

```
python pack360.py [-inf_location DIR] layer1/ [layer2/ ...] [-out 3dviewer.html]
```

Without a `scan.inf`, a folder of `Frame####.png` is treated as a single-axis 360° sweep. Use `-links "Seedling=index.html,Purple flower=360_scan_purple_flower.html"` to add links between viewer pages, or `-menu views.js` for this site's menu. Use `-flip_order` for a scan that turned the other way (the LED example). Run `python pack360.py -h` for all options (`-codec webp|jpg|h264`, `-reverse`, `-stereo_deg`, ...).

### Examples

```
# single-axis 360 scan
python pack360.py examples/360tarama1 -out seedling.html
python pack360.py examples/360_scan_purple_flower -out purple_flower.html

# 2018 two-layer, two-axis scan (scan.inf + preview.jpg per layer)
python pack360.py examples/2018_heart/katman1B examples/2018_heart/katman2B -out heart.html

# layers with different structure: one sweep next to three layers of 19 rings (0 to 90 degrees up)
python four_layer/build.py /tmp/rings /tmp/layers        # prepares the layer folders and runs pack360.py
```

Layers do not have to match. Each folder is read for what it is: its own `scan.inf` (rows are heights, columns turntable
steps) or, without one, a single sweep. The viewer shows each layer at its nearest frame, and when a layer lacks the
current height it glides to one the layers share before switching. See [`four_layer/`](four_layer/).

- `-frames360 N`: with a `scan.inf`, its horizontal numbers are then frame numbers, N to a full turn.
- `-split DIR`: keeps the frames out of the page, one file per layer and row, all loaded into memory at launch. For big scans; the page then needs a web server.
- `-ring_elev DEG`: camera elevation of the lowest ring. VR then keeps real depth and an upright picture on the high rings, and moving your head up or down changes ring.
- Frames may also be `.webp` or `.jpg`.

**Memory.** Pictures are unpacked at launch and kept that way, at full resolution: a single 256-frame scan entirely, a
bigger one up to a budget (about 1 GB on a Quest, 2.4 GB on a computer with 8 GB or more). Phones close a page that
takes too much, so there it keeps 160 MB of pictures and the files of the nearest rings only. A tab that has crashed
starts again with half the memory.
The current ring and two above and below come first, then the rest of the layer, then the other layers. Where
the browser allows it they stay in WebP's own colour format (I420), 0.35 MB for a 420x560 picture instead of 0.94.

## VR in the packed pages

![The LED scan in VR mode: the photo, the control panel and the page links](docs/vr_led.jpg)

*VR mode on the [LED scan](https://oyetkin.github.io/SpecimenViewer/360_scan_led.html), one eye's view (captured in Meta's Quest 3 emulator).*

Every viewer has an **Enter VR** button (WebXR, no app needed). Each eye gets a real photo a few degrees apart
(`-stereo_deg`), so the specimen appears in stereo. Eyes start swapped; use the panel's Swap eyes (or `-noswap`) if depth looks inside-out.

| Action | Controllers | Hands |
|---|---|---|
| Rotate | Hold trigger or grip and move sideways, or thumbstick left/right | Pinch (away from the panel) and move sideways |
| Resize | Both triggers and pull apart / together, thumbstick up/down (single-axis scans) | Pinch with both hands and pull apart / together |
| Move the panel or the photo | Point at the bar above the panel (or the caption under the photo), hold the trigger and move | Point at the bar or caption, pinch and move |
| Switch layer | Point at a layer name to the right of the photo and pull the trigger, or use the panel, or press A / X | Point at a layer name and pinch, or poke the panel |
| Go to another scan | Point at a page in the column left of the panel and pull the trigger | Poke it, or point and pinch |
| Look around the specimen | Move your head sideways (head tracking, ±24 frames; `-head_frames`) | same |
| Panel: layers, swap eyes, depth −/+, size −/+, spin, recenter, reset size, head tracking on/reversed/off (starts reversed; `-head_forward`), exit | Point and pull the trigger | Poke a button with your fingertip, or point and pinch |

VR mode needs HTTPS (GitHub Pages works) or localhost.

## Pictures and live 3D in one VR app

[![Pictures above, live 3D below](multimodal_vr_app/images/pictures_and_live.jpg)](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/)

[`multimodal_vr_app/`](multimodal_vr_app/) shows the four layers as pictures, held on the graphics chip in compressed form, and the Blender model,
wireframe, point cloud and a Gaussian splat of the scan as live 3D objects that stand in the room and need no steps.
**[Open it](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/)**.

It also has a [yellow flower](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow), next section.

## A flower rebuilt from photographs taken from above

[![Photograph and render](yellow_flower/images/photo_vs_render.jpg)](yellow_flower/)

*Left: photograph. Right: Blender render. Original scan by Bünyamin Emre Efe.*

The yellow flower was not on a turntable: a stepper rig took 288 photographs from straight above, through a window of about 2½ degrees.
[`yellow_flower/`](yellow_flower/) turns them into a Blender scene, using the parallax and the shadows. The underside is made up.

The same photographs also make a [light field](light_field/#planar-scan-the-yellow-flower): move the viewpoint and [change the focus afterwards](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/yellow_flower.html).

In [`relighting/yellow_flower/`](relighting/yellow_flower/) the sunlight is taken off the flower and put back as a [sun that can be moved](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/relight_sun.html), with the shadows it casts.

[![The flower under four suns](relighting/yellow_flower/images/moving_sun.jpg)](relighting/yellow_flower/)

[![Light field views](light_field/images/yellow/views.jpg)](light_field/)

*Made from the photographs. Pink: sheet that no photograph saw.*

## From a scan to a Blender model with one command

[![Photographs above, the Blender model below](blender_model_creator/images/white_flower.jpg)](blender_model_creator/)

[`blender_model_creator/`](blender_model_creator/) is a folder that works on its own, on Linux and Windows: `./reconstruct.sh 360image_composite.png output.blend`.
Claude names and marks the parts of the specimen, and the script fits a surface to each one and builds the Blender scene.

## Acknowledgements

The original concept comes from a student project at Izmir Science High School (İzmir Fen Lisesi) in 2018:

> Yetkin, O., Akcin, E., Gokcan, H., Karaoglu, F., Savasan, B., Sendemir, A. Development of a Low Cost Open Source 3D Scanner and Viewer for Biological Specimens. IITEEC 2019 International Instructional Technologies in Engineering Education Conference, March 29, 2019, Ege University, Izmir, Turkey. [Full text (PDF)](docs/IITEEC2019_Yetkin_et_al.pdf)

The microscopic scans were performed by another group of students in 2022 ([Cansu Yetkin](https://www.linkedin.com/in/cansu-yetkin-a60032339/), [Kerem Bozkaya](https://www.linkedin.com/in/kerem-bozkaya-6101a0418/), Bulut Bolcal, Caglar Balik) as an entry into the 2023 TEKNOFEST competition.

The [yellow flower](examples/raster_scan_yellow_flower/) was scanned by Bünyamin Emre Efe.
