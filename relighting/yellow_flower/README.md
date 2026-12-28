# The yellow flower without its sunlight

The yellow flower was photographed in low sun. Petals threw shadows on petals, and those shadows went into everything made from the photographs: the paint of the
[Blender model](../../yellow_flower/), its renders, and the [light field](../../light_field/#planar-scan-the-yellow-flower). Here the light is taken off **once**, and the same clean paint goes into
a Gaussian splat, the Blender model and the light field. The splat can be lit again by any lamp.

The original flower scan was performed by **Bünyamin Emre Efe**.

| Open it | |
|---|---|
| **Model under a movable sun, with its shadows** | [in the VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=8) |
| Splat with a movable lamp | [viewer](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/relight.html?scan=yellow_flower_relight) · [in the VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=6) |
| Splat with the light removed, plain .ply | [viewer](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=yellow_flower_unlit) |
| Blender model in soft light | [in the VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=5) · [`yellow_flower_clean.blend`](yellow_flower_clean.blend) |
| Light field in soft light | [viewer](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/yellow_flower_clean.html) · [in the VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=7) |

The earlier versions are still there, as layers 1 to 5 of the VR app.

![Photograph, light removed, lit again](images/before_after.jpg)

*Left to right: photograph; splat with the light removed; the same splat lit by a computed sun from the place where it stood, to compare with the photograph; the splat under a soft lamp.*

![The splat under other lamps](images/lamps.jpg)

*Five views in six kinds of light. Sides and underside come from the model and were never photographed. Video: [lamp_orbit.mp4](images/lamp_orbit.mp4).*

![The clean Blender model](images/clean_model.jpg)

*The Blender model with the clean paint.*

## How the light was taken off

The [seedling](../) turned under a fixed lamp, so its light moved over the leaf and could be told from its colour. This flower stood still in the sun, so every photograph has the same shadow in the same place.
What helps instead is that it has **15 petals pointing in 15 directions**.

1. **Lay every petal flat.** All 288 photographs are read through the model's petals and merged. The petals sagged during the scan, so each photograph is shifted into place first.
2. **Cut at the shadow edges.** Inside a patch that is all sun or all shade, the slow changes of brightness are light, and go. Smoothing never crosses the edge of a shadow, which is what left ghosts before.
3. **Fill the edges.** The narrow strip where the shadow edge ran is filled along the petal, the way its veins run.
4. **Put back the real change from base to tip.** It is what all 15 petals have in common, whichever way they point to the sun. Measured from the sunlit parts and from the shaded parts it comes out the same within about 4 %.
5. **Disc.** Its slow light and shade is replaced by what is usual at each distance from the middle, and the dark gaps between the florets are made half as deep.

![Petals laid flat](images/petals_flat.jpg)

*All 15 petals. Top: in the photographs. Middle: the paint of the first Blender model, with ghosts of the shadows. Bottom: the clean paint.*

## What it went into

- **Splat.** One layer of flat splats on the surface of the model, with one colour for each side of a petal. It was trained on pictures of the clean model without any light, 260 from all round and 48 from places of the real camera.
  For every splat, 128 directions were tried to see how much light gets there; that is what makes shadows under a new lamp. Petals let some light through, and pass some on to each other.
- **Blender model.** The same scene with the clean paint, under a soft lamp and a bright sky.
- **Light field.** All 288 photographs repainted: each petal keeps the outline it had in that photograph and gets the clean paint. The paper is plain.

| Splat against pictures of the clean model left out of training | Before training | After |
|---|---|---|
| From all round | 22.0 dB | 26.9 dB |
| From places of the real camera | 24.2 dB | 33.2 dB |

56,500 splats, trained in about 17 minutes on 4 CPU cores. These numbers say how well the splat repeats the clean model, **not** how true the clean colours are: nobody photographed this flower without its shadows.

## What went wrong on the way

**Thorns at the petal tips.** From above, the height of a petal's tip hardly shows, so the fit of the Blender model let some tips stand up like thorns. The heights are now smoothed along the line of sight of the camera, so the view from above stays the same.

![Thorns, and the same tips after](images/failure_thorns.jpg)

**Olive shade and lemon highlights.** In the first relit splat, bright parts lost their red and went lemon, and shade was olive. Bright yellow now keeps its hue. The shade needed a second look: lit by the blue of the sky, yellow turns green, but the real
shade is ochre, because light there has passed through or bounced off other petals. Its colour is now **set to match** the shaded petals of the photograph.

![Photograph, first try, second try, final](images/failure_green.jpg)

*Splat lit by the computed sun.*

- **Dull orange model.** In Blender's soft light the petals came out dark and orange. The pictures, the VR app and the .blend are now shown brighter; the first two also a little greener.
- **Petals cut off on the page.** Tilted towards the viewer, petals of every live yellow layer were clipped by the front plane of the VR app's page view. That plane is now closer.
- **Stair steps in the paint.** A well-known edge-keeping filter (Perona–Malik) left terraces on the petals. Smoothing each patch by itself does not.
- **White gaps around the disc** in the first repainted photographs, and ragged edges where petals overlap. The gaps are now closed and the edges blended.
- **A disc like a yellow button.** With one bright colour for all florets the disc went flat. Each floret now has its own.

## Under a sun that moves

The clean versions above lost the life of the photographs: soft light on smooth petals looks flat. So the model was taken further, until a computed sun gives back the photograph, and then the sun can go anywhere.

![Photograph, model with computed sun and shadows, the same without cast shadows](images/sun_match.jpg)

1. **Shadow or slope?** Each dark place on a petal is either in the shadow of something, or turned away from the sun. The model knows what stands between it and the sun, and decides (`sunlit.py`, `relief.py`).
2. **Relief from brightness.** Sunlight grazed the petals at 18 degrees, so every fold shows as light and dark. Read backwards, that brightness gives the slope of each place, and the slopes give folds of up to half a millimetre. What slopes cannot explain at a fine scale stays in the paint as veins.
3. **Check.** Lit by a computed sun from the same place, the petals match the photographed ones at 30.6 dB, laid flat. In the whole picture it is 23.4 dB where the sun reaches and 20.0 dB with the model's own shadows (`sun.py`): outlines are a pixel or two off, and some shadows fall too long at the base of the lower petals.

![The new receptacle](images/receptacle.jpg)

**The receptacle was too regular** and looked like plastic. It is grown anew (`cup.py`) after the [reference photographs](../../yellow_flower/reference/): every bract with its own width, length, bend, twist and dry tip, paler ones between them, ribs that fade, a bumpy and blotched skin,
a cup that sits askew on a crooked stem. **All of this is made up**; the scan never saw it.

![Four suns](images/moving_sun.jpg)

It is layer 9 of the [VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=8). How much light passes through a petal, and the brightness under a high sun (it follows as a camera's exposure would), are choices.

## What to keep in mind

- **Assumed:** the sides, the underside, the stem and the white down come from the Blender model, not from the scan. The overall brightness of the yellow is the model's.
- The colour of the light in the shade is a choice, made to match the photograph; so is the slightly warm light from all sides under the other lamps.
- Fine lines on the petals may partly be the shade of small ridges, not colour.
- In the splat and the model a floret has one colour; the light field shows the disc as photographed, evened out.
- Two petals lie in shade over most of their length (sixth and eighth in the picture above). Their colour rests mostly on the other petals.
- From far off to the side, the clean light field shows faint outlines on the paper.

## Other ways, not tried yet

| Way | Would give | Risk |
|---|---|---|
| Take the light off the splat first, and paint the model from it | One pipeline, as for the seedling | With a window of 2½ degrees and a sun that stands still, a splat cannot tell shadow from paint |
| Fit paint and light together in Blender until render and photograph agree | Shadows that match to the pixel | Where the model's shadow is off by a pixel, a thin ghost stays in the paint |
| An image model that removes light from photographs | Little work, natural looking | Needs a graphics card, and invents detail |

## Run it

```bash
pip install -r ../../gaussian_splatting/requirements.txt bpy scipy opencv-python-headless embreex trimesh
python petal_textures.py && python delight.py && python disc.py     # clean paint, about 2 min
python scene.py                                                     # the clean model, pictures of it
python train_yellow.py --iters 2500                                 # splat, about 15 min
python finish.py                                                    # pictures, video, web viewer data, .ply
python clean_photos.py                                              # 288 repainted photographs, 3 min
python clean_blend.py                                               # yellow_flower_clean.blend
python ../../light_field/lf_build_planar.py ../../examples/raster_scan_yellow_flower --clean work/clean_photos \
    --cameras ../../yellow_flower/fit/cameras.npz --sun=-0.8055,-0.4710,0.3596 -out work/lf --title "Yellow flower"
python ../../multimodal_vr_app/tools/bake_yellow.py live --clean    # VR app: model
python ../../multimodal_vr_app/tools/bake_clean.py --basisu path/to/basisu    # VR app: light field
python sunlit.py && python relief.py && python sun.py               # relief, and the check against the photograph, 1 min
python export_sun.py                                                # VR app: the model for the movable sun
```
