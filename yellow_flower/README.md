# Blender model of the yellow flower

A yellow daisy, photographed from straight above by a stepper rig, rebuilt as a Blender scene. The turntable flowers
were seen from all round; this one was seen from one side only, through a window of about 2½ degrees. The shadows did much of the rest.

The original flower scan was performed by **Bünyamin Emre Efe**.

**[Open it in the viewer, with VR](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow)**: the real photos, renders from the same places, and the model as a live 3D object.
Scene file: [`yellow_flower.blend`](yellow_flower.blend) (textures packed, millimetres).

A second version without the shadows of the photographs in its paint is in [`relighting/yellow_flower/`](../relighting/yellow_flower/), next to a Gaussian splat and a light field made with the same paint.
The newest one, with fine relief, an organic receptacle and a sun that can be moved, is [`yellow_flower_sunlit.blend`](../relighting/yellow_flower/yellow_flower_sunlit.blend).

![Photograph and render](images/photo_vs_render.jpg)

*Left: photograph. Right: the Blender scene through the same camera.*

## Which flower is it?

Taken to be ***Euryops pectinatus***, a South African bush daisy that is common in gardens. *E. chrysanthemoides* looks nearly the same from above:

| | Rays |
|---|---|
| This flower | 15 |
| [*E. pectinatus*](https://hortflora.rbg.vic.gov.au/taxon/ada514a8-5340-11e7-b82b-005056b0018f) | to 22 mm long, head to 5 cm |
| [*E. chrysanthemoides*](https://vicflora.rbg.vic.gov.au/flora/taxon/a6f42d1c-cf2d-42c1-b8fe-f125ed8eb57c) | 8 to 15, 14 to 18 mm long |

The leaves would settle it, and they are not in the pictures. The name is therefore an assumption, and so is the **size**: the scan has no scale, so the flower is set to 48 mm across.

## What is measured and what is not

| Part | Where it comes from |
|---|---|
| Outlines of the 15 petals | Traced on the middle photo |
| Height and curve of the petals | Parallax over 288 photos, then corrected so that every petal's shadow falls where the photo shows it |
| Grooves of the petals | Shading: under a low sun, small slopes show as light and dark. The least certain of the three |
| 43 closed and 31 open florets | Placed one by one from the photo; their form is modelled by hand |
| 30 more open florets | **Assumed**, to fill the rim where the photo is a blur |
| Sun, sky, paper, shade at the lower left | Fitted to the photo |
| Undersides of the petals | **Assumed**: the paint of the top, duller, with the veins that such petals show from below |
| Cup of 13 bracts, stem, white down | **Assumed**, built after photographs of the genus (next picture). In their own collection, "Assumed parts" |
| Clear block with tape | Corners from the photo, thickness assumed |

![Seen from the sides](images/views.jpg)

*Generated from the model. No photograph shows the flower from here.*

![Underside of the model and of a real flower](images/underside_vs_reference.jpg)

*Left: the made-up underside, generated from the model, in brighter light. Right: a real* Euryops chrysanthemoides, *[photograph by Nicola van Berkel](https://www.inaturalist.org/observations/338469908), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cropped.
The bracts of a daisy, often called sepals, are joined into a cup here. All references with their authors: [`reference/`](reference/). The white down is what* E. pectinatus *has and* E. chrysanthemoides *has not. The clearest photographs of the cup were of the second species.*

The stem goes on below the paper. No real one could, but the flower can then be looked at from below in the viewer.

## How it was done

1. **Cameras.** The [scan](../examples/raster_scan_yellow_flower/) is a raster of 17 × 17 places, one of them missing. The grain of the paper gives each photo's place, to 0.16 pixels.
2. **Sun and zoom.** From above, a flat flower under a low sun looks the same as a tall one under a high sun. The clock settled it. The photos were taken at 15:52, UTC+3, which allows a sun
   16 to 20° high. Only a zoom of about 1.6, which the photo files do not mention, gives that. The fit puts the sun at 18.4°.
3. **Petals.** Each is one smooth sheet. Its height comes from parallax, with a slow drift allowed because the flower sagged during the 5½ minutes of the scan.
4. **Shadows.** Seen from the sun, the edge of a shadow and the petal edge that casts it are the same point. That is a second view, from 72° away. Shadow edges now agree to 0.6 pixels (median).
5. **Relief, then paint and light**, by rendering, comparing and correcting.

## How well it matches

Paint and light were set on the middle photo alone, so the other positions test the shapes:

![Other camera positions](images/other_positions.jpg)

*Pairs, photograph then render, at the corners, edges and middle of the raster.*

| | Middle column of the raster | First and last column |
|---|---|---|
| Petal outlines off by (median) | 1 pixel | 2 to 2.8 pixels |
| Overlap of the yellow areas | 0.94 to 0.95 | 0.90 to 0.92 |

The outer columns are off mainly up and down, although the camera moved sideways between them. They were also taken first and last, so this looks like the flower sagging. The model stands still.

**What is still wrong**

- Some petals carry shade in slightly the wrong place, most visibly the bottom ones. ([The clean version](../relighting/yellow_flower/) has no such shade.)
- One petal's shadow ends in a point. The real one is round.
- Seen from the side, how the petals curve is partly a guess.

## What went wrong on the way

**Petals that folded to please the shadow.** With enough freedom, the fit matches the edge of a shadow by twisting the petal into a loop and leaves holes in the middle. The petals had to be made
stiffer, and dark paper had to count as evidence too.

![Folded petals](images/failure_folds.jpg)

*Outlines of the petals' shadows. Left: too flexible. Right: as used. Red: shade that the photo does not have. Blue: shade that is missing here; much of the large area in the middle is the shadow of the disc, which this picture leaves out.*

- **Cameras from the flower.** The first fit followed points on the petals, which move. The paper came out bent.
- **Petals in their own shade.** The grooves were first fitted without asking whether a raised rim keeps the sun off the rest of the petal. Several petals went dark.
- **Green petals.** The red of the petals is burnt out in the photo. Correcting each colour by itself turned them green, so the paint now only gets lighter or darker, with one hue for all.

## Files

| File | |
|---|---|
| `prepare_frames.py` | Names the photos by place and takes out their metadata |
| `cameras.py`, `petals.py` | Camera places; traced outlines |
| `fit_heights.py`, `fit_sun.py`, `fit_disc.py`, `fit_relief.py` | Parallax; shadows; florets; grooves |
| `build_scene.py`, `calibrate.py` | The Blender scene; its paint and light |
| `compare.py`, `render_views.py` | The comparison above; renders for the viewer |
| `fit/` | What the fits found |
| `reference/` | Photographs by others, for the underside |

```bash
pip install bpy numpy scipy pillow opencv-python-headless torch cma      # Python 3.13
python cameras.py && python fit_heights.py && python fit_sun.py && python fit_disc.py && python fit_relief.py
python calibrate.py --rounds 3
python build_scene.py --out yellow_flower.blend
python compare.py
```
