# Pictures and live 3D in one VR app

**[Open the app](https://oyetkin.github.io/SpecimenViewer/)** (the site's main page) in the Quest browser and press *Enter VR*, or look at it on a computer.

The [four layers](../four_layer/) of the purple flower and a Gaussian splat, in two forms:

- **Pictures**: the photographs and renders themselves, at full size, kept on the graphics chip in the form it reads directly.
- **Live 3D**: the same thing as an object, drawn fresh for each eye in every frame. Nothing steps when the head moves.

![Pictures above, live 3D below](images/pictures_and_live.jpg)

*Top: pictures. Bottom: live 3D from the same camera. Left to right: real scan above the Gaussian splat trained on it, then Blender render, wireframe, point cloud.*

| Layer | As pictures | Live |
|---|---|---|
| 1 Real scan | 256 photographs, one height | None: *Live 3D* is grey |
| 2 Blender render | 256 around × 19 heights | The [Blender model](../blender_model/) itself, 168,000 triangles, with the scan's lamps |
| 3 Wireframe | 256 × 19 | 37,000 line segments |
| 4 Point cloud | 256 × 19 | 23,000 points |
| 5 Gaussian splat | None: *Pictures* is grey | [Trained on the photographs of layer 1](../gaussian_splatting/), 41,000 splats |

Layers 1 and 5 come from photographs alone. Layers 2 to 4 come from the fitted model, in which the throat and the table are assumed.

## The yellow flower

**[Open it](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow)**, or press *Yellow flower* on the page (also in the headset, left of the panel).

![Photo, live model, and the live model from the side and from below](images/yellow.jpg)

*Top left: photograph. The other three: the live model, generated from the [Blender scene](../yellow_flower/). Sides and underside were never photographed.*

| Layer | As pictures | Live |
|---|---|---|
| 1 Real scan | 288 photographs from 17 × 17 places straight above | None: *Live 3D* is grey |
| 2 Blender render | The same 17 × 17 places | The [Blender model](../yellow_flower/), light and shadow included |
| 3 Wireframe, 4 Point cloud | None: *Pictures* is grey | Yes |
| 5 [Light field](../light_field/#planar-scan-the-yellow-flower) | None: *Pictures* is grey | The photographs of layer 1, looked up through the height of the flower |
| 6 [Clean model](../relighting/yellow_flower/) | None | The Blender model with the sun and its shadows taken out of the paint, in soft light |
| 7 [Clean splat](../relighting/yellow_flower/) | None | A Gaussian splat with the same paint, 59,000 splats, **lit in the app** |
| 8 [Clean light field](../relighting/yellow_flower/) | The 288 photographs, repainted without sun and shadows | The same, looked up through the height of the flower |
| 9 [Sunlit model](../relighting/yellow_flower/#under-a-sun-that-moves) | None | The model with fine relief and a new receptacle, under a **sun you can move**, casting real shadows |
| 10 [Sunlit splat](../relighting/yellow_flower/#under-a-sun-that-moves) | None | A Gaussian splat of that model, 83,000 splats, under the same sun |
| 11 [Sunlit light field](../relighting/yellow_flower/#under-a-sun-that-moves) | None | The repainted photographs of layer 8 under the same sun |

The original scan was performed by Bünyamin Emre Efe.

![Layers 5 to 8](images/clean.jpg)

*Top left and middle: light field and Blender render as before. The other four: the clean layers. Model and splat are generated from the Blender scene, not photographed.*

The clean model is shown about 1.8 times brighter than it was baked, a little more in green, so that its yellow matches the paint.

**The lamp of layer 7** stands in the room while the flower turns under it. *Soft light*, *Lamp left*, *Lamp right*, *Lamp behind* and *No light* follow each other with the button under the layer names, or G on a keyboard.
A worker works out the light and shadow of every splat each time the flower has turned by about a degree, so the shadows can come a moment late. Layers 6 to 8 load after everything else (about 10 MB, and 20 MB for the pictures of layer 8).

**The sun of layers 9 to 11** starts where it stood during the scan. On the page, drag the yellow dot on the dial: its middle is your side of the flower, its rim lies behind the flower. In the headset a sun hangs beside the flower: point at it, pinch or pull the trigger,
and carry it. The light comes from where your hand is, and the sun stays where you let go. With *☀ Sun in hand* on, any pinch or trigger brings the sun to that hand. *Photo sun* puts it back. The sun stands still in the room while the flower turns. Shadows are worked out in every frame (a 2048 × 2048 shadow map, 220,000 triangles).
The light field takes its light from the model, so its shadows are the model's.
*Paper* shows or hides the sheet, in every live layer that has one. In the photographs it is part of the picture.

![The same flower under four suns](../relighting/yellow_flower/images/moving_sun.jpg)

This flower did not turn, the camera moved over it, so two things work differently:

- **Pictures lie on the paper.** Each photograph is laid on the sheet where the camera saw it, so the paper stays still and the flower stands out from it. Each eye gets the photograph taken nearest to its own direction, and moving
  your head picks others. *Head* is not needed and grey; *Swap eyes* is there, off at the start. Nothing is blended.
- **The window is small.** The photographs span about 2½ degrees, a little less than the 3 degrees between two eyes at 1.2 m. By default a head or eye movement therefore counts 0.6 times. *Depth − / +* changes that: more depth, or more room to move the head.
  Eyes that see photographs from different columns also see moments up to 3 minutes apart, while the flower sagged a little.

**Light field (layer 5)** is the way to see the photographs themselves in full depth. Each eye gets the photograph nearest to its direction, bent to the flower's measured shape, so head and eyes count fully
and the view carries on up to 25° past the window. It needs 1.4 MB more: the photographs are the ones of layer 1.

![Left and right eye in the light field](images/light_field.jpg)

*Light field, left and right eye in the emulated headset.*

The sun stands still with the flower, so its light is baked into the paint once. From below, the paper disappears to show the underside, which was baked with a soft light from below.
The files take about 5 MB for the live model, 29 MB for the photographs (41 dB) and 31 MB for the renders.
The render pictures were made just before the underside was remodelled. From above, that change is hidden or smaller than a pixel.

## In VR

![With controllers, and with hands and "Sun in hand" on](images/hands_and_sun.jpg)

*Emulated headset. Left: controllers in use, the sun waits beside the flower. Right: hands in use, Sun in hand is on.*

**Hands or controllers.** The board on the left shows which of the two is in use and what each gesture does. To change, put both controllers down and hold up your hands, or pick a controller up. Press the other tab to read its help
first; *Help* on the panel hides the board. With hands, only the right one takes the sun and the left one turns the flower. With controllers either can, and the other one turns.

**Live first.** In the headset every layer opens live if it can. *Pictures* on the panel, or the thumbstick, shows the pictures.

![Left and right eye in the emulated headset](images/vr.jpg)

*Both eyes' views in an emulated headset. Top: live model. Bottom: pictures.*

| Action | Controllers | Hands |
|---|---|---|
| Live 3D or pictures | Panel, or press the thumbstick | Panel |
| Take the sun (sunlit layers) | Point at it, hold the trigger and carry it | Right hand: point at it or touch it, pinch and carry it |
| Go to another specimen | Column left of the panel | Same |
| Transparent lines and points | Panel, or button under the layer names | Same |
| Change layer | Names beside the flower, panel, or A / X | Same, by pinch or poke |
| Turn and tilt | Hold trigger or grip and move, or thumbstick | Pinch and move |
| Resize | Both triggers, pull apart | Both hands |
| Move the flower or the panel | Hold the caption or the grey bar | Same |
| Swap eyes (pictures only) | Panel, or B / Y | Panel |

Pictures start with eyes swapped and head tracking reversed, like the other viewers. That is also the geometrically right way
round: the left eye then gets the view from further left, and the pictures turn the way the live flower does. The live flower has no such
settings, because each eye simply looks at an object in the room. The caption shows the frame rate.

On a phone, the arrow at the top hides and shows the buttons.

On a computer: drag, arrow keys, wheel to zoom, 1 to 9 and 0 for the layer, L for live or pictures, T for transparent, G for the lamp of the clean splat.
The live flower can be tilted without limit there, right over the top and from below. In VR it stops at 15° below and 90° above.

**Transparent** (on at the start) is for the live wireframe and point cloud: what a surface would hide shows through, fainter.
The pictures are finished drawings, so the box is grey there.

![Wireframe and point cloud, each without and with Transparent](images/transparent.jpg)

*Wireframe and point cloud, each without and with Transparent. Generated from the model.*

## How the pictures fit

Unpacked to plain RGBA, the 14,848 pictures take 14 GB. Here all of them take 1.4 GB in the form a Quest uses, at the full 420 × 560:

| Layer | Form on the graphics chip | Memory a picture | Difference from the source picture |
|---|---|---|---|
| Plain RGBA, for comparison | | 941 KB | |
| Real scan | ASTC 6×6 from [KTX2](https://www.khronos.org/ktx/) | 105 KB | 49 dB |
| Blender render | ASTC 8×8 from KTX2 | 59 KB | 44 dB |
| Wireframe | tiles, 1 byte a pixel | about 110 KB | 54 dB |
| Point cloud | tiles, 1 byte a pixel | about 115 KB | 45 dB |

*The differences were measured on screen, pixel for pixel, over 3 to 9 pictures a layer. Above 40 dB is hard to see. The app draws at
the original pixel size with no blending of neighbouring pictures.*

**Scan and render** are packed with [Basis Universal 2](https://github.com/BinomialLLC/basis_universal) (XUASTC), one KTX2 file per
height. Workers unpack them to ASTC on the headset. Computers without ASTC get BC7, which takes four times the memory of ASTC 8×8.

**Wireframe and point cloud are not KTX2, on purpose.** Block compression gives each 4×4 or 5×5 block one or two colour ramps, and where
a green line crosses a blue one the colours bleed:

![Block compression on the wireframe](images/failure_blocks.png)

*Left to right: the source, then one colour ramp per 4×4, 5×5 and 6×6 block (38, 35 and 31 dB).*

Basis Universal's own encoder did better (44 dB at 4×4) but needed 59 KB of file per picture, 290 MB for this layer alone, and GitHub Pages allows
1 GB for the whole site. So the app reads the lossless files the four-layer viewer already has, and stores only
the 8×8 tiles that are not black, one byte a pixel with a 256-colour palette. The graphics chip looks up tile, then colour.

**Loading.** All 58 rings are loaded at launch, nearest first, and unpacked in the background. The live flower appears first (about 15 MB); the pictures follow
(about 430 MB). In VR, new pictures get at most 2 ms of each frame. If a browser runs out of memory, the
page restarts with half the budget and keeps the nearest rings only. Phones load pictures only when they are asked for.

## The live flower

**Placement.** Pictures and live objects share one frame of reference, the scan camera's. On the page the live flower is seen through
exactly that lens, so it can be compared with the pictures:

| | Best match when shifted by up to 4 pixels and 2 steps |
|---|---|
| Wireframe, points | no shift, same step, at 0°, 45° and 75° up |
| Splat against photographs | no shift in any of 6 views; same step in 4, one step off in the other two |
| Model against renders | no shift, same step, at capture height and 45° up; 1 pixel off at 75° up |

In VR a head at 1.2 m sees more perspective than the microscope did, so there the two agree at the turntable's axis and differ a little in front of and behind it.

**Light.** The lamps stand still while the flower turns, so shadows move over it. Cycles baked the light on both sides of every vertex for 24 turntable
angles (every 15°), and the app goes from one to the next as the flower turns. The paint is applied per pixel. Shine and the lens blur of the renders are left out.

**Backdrop.** The scan's backdrop stands behind the splat and the model. The splat needs it. Its soft edges were trained against that backdrop, and on black they
show as a pale halo. Taking out the pale splats instead made the petals transparent:

![Splat without backdrop, and with the pale splats removed](images/failure_halo.jpg)

*Top: the splat on black, with its halo. Middle: pale splats removed. Bottom: with the backdrop, as used.*

**Limits.** The photographs were all taken from one height, so the splat falls apart when seen from above or below. In VR
it tilts only 15° either way; on a computer it tilts freely, to see how it breaks up. The putty of the model is hollow underneath. The putty is cut off at the lower
edge of the photographs in VR.

## What was tested

In desktop Chromium with software graphics: every layer in each of its forms, ASTC and BC7. In an emulated headset ([IWER](https://github.com/meta-quest/immersive-web-emulation-runtime)):
layer buttons, panel, thumbstick, grabbing, head tracking, and gliding down to the scan's height; the clean and sunlit layers of the yellow flower in both eyes, and the lamp button; taking, carrying and letting go of the sun with controllers and hands; changing from controllers to hands. **Not tested on a real Quest 2**, so
the frame rate (the yellow model has 288,000 triangles) and whether its browser grants 1.4 GB are open questions. `?mb=800` at the end of the address sets a smaller budget, `?scale=1.3` a sharper picture in the headset.

## Files

| File | |
|---|---|
| `index.html`, `app.js`, `vr.js`, `gpu.js` | Page, state and loading, VR, drawing. Plain WebGL 2 and WebXR, no framework |
| `guide.js` | The board on hands and controllers, the sun's icon and hints |
| `../views.js` | The list of all views by specimen, for the menu and the buttons in VR |
| `pictures.js`, `splats.js`, `lit.js` | Workers: unpacking pictures, sorting splats, lighting the clean splat |
| `data/`, `yellow/` | KTX2 rings, live flower, paint, palettes; the same for the yellow flower |
| `tools/pack_textures.py`, `tools/bake_model.py` | Make `data/` |
| `tools/bake_yellow.py` | Makes `yellow/`; the commands are at its top |
| `tools/bake_lightfield.py` | Makes `yellow/field*`, the light field |
| `sun.js`, `order.js`, `yellow/sun/` | The movable sun: drawing, the order of the splats, and the data, made by `../relighting/yellow_flower/export_sun.py` |
| `tools/bake_clean.py` | Makes the pictures in `yellow/clean/`; its clean splat is `../experiments/gaussian_splatting/yellow_flower_relight.bin` |
| `lib/` | Basis Universal transcoder, unchanged, Apache 2.0 |

```bash
# basisu: build github.com/BinomialLLC/basis_universal (v2) with cmake
pip install bpy numpy scipy pillow scikit-learn                        # Python 3.13
python tools/pack_textures.py --basisu path/to/basisu                  # about 15 min on 4 cores
for i in 0 1 2 3; do python tools/bake_model.py --worker $i/4 & done; wait
python tools/bake_model.py                                             # collects the light, writes data/live.*
python -m http.server                                                  # from the repository's top folder
```
