# Relighting: taking the light out of a scan

| Specimen | How its light was told from its colour | Result |
|---|---|---|
| **Seedling** (this page) | It turned under a fixed lamp, so the light moved over it | Relightable splat |
| **[Yellow flower](yellow_flower/)** | It stood still in the sun, but its 15 petals point in 15 directions; shadows are cut out petal by petal, and the sunlight is read backwards for the relief | Model, splat and light field under a sun that moves, with the shadows it casts |

**Live:** [yellow flower under a movable sun](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/relight_sun.html) · [the same in the VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=8) · [seedling with a movable lamp](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/relight.html)

![Photograph, model with a computed sun, the same without cast shadows](yellow_flower/images/sun_match.jpg)

![Four suns](yellow_flower/images/moving_sun.jpg)

*The yellow flower: photograph beside the model under the same sun, computed; then the sun moved. Receptacle, stem and sides are made up. Original scan by Bünyamin Emre Efe. Everything below is about the seedling.*

# The seedling: Gaussian splat with the light taken out

The [earlier seedling splat](../gaussian_splatting/) stores each splat's colour exactly as
photographed, so the microscope lamp, its shadows and its highlights are baked into the leaf.
Here the light is estimated and separated from the leaf colour, and the splat is trained again
from scratch. The result can be shown with no light at all, or lit by any lamp.

**Live:** [seedling with a movable lamp](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/relight.html) ·
[seedling with the light removed](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=seedling_unlit) (plain .ply, opens in any splat viewer)

![Photo, old splat, light removed, re-lit](results/before_after.jpg)

Rows: photo; the old splat with the light baked in; the new splat with the light removed; the new
splat lit again with the estimated microscope light, which should look like the photo.

![The same splat under six other lamps](results/lamps.jpg)

Video: [results/lamp_orbit.mp4](results/lamp_orbit.mp4). First 5 s: a lamp circles the still
specimen, seen from both faces. Last 5 s: the specimen turns, light removed (left) and under a
fixed lamp (right).

## Result

It worked on the leaves. Two checks:

**Is the light really gone?** Mean brightness of the leaves in 24 views around the turn,
brightest view divided by darkest:

| | Brightest / darkest view |
|---|---|
| Old splat (light baked in) | 7.7x |
| Control: same training, no light model | 7.0x |
| **Light removed** | **2.0x** |
| Light removed, then lit with the estimated light | 7.6x |

Some of the remaining 2x is real: one face and the leaf tips are browner than the rest.

**Does the lighting model predict photos it never saw?** PSNR on every 8th frame, left out of training:

| | Whole picture | Specimen only |
|---|---|---|
| Old splat | 30.9 dB | not measured |
| Control: one fixed colour per splat, no light model | 29.9 dB | 32.2 dB |
| Relightable, estimated light only | 30.6 dB | 33.2 dB |
| Relightable, plus leftovers (see below) | 31.0 dB | 35.1 dB |

The new splat matches the photos as well as the old one, with 40k splats instead of 68k (the control used 60k).

![Estimated light](results/light.jpg)

The estimated light, as seen from the specimen: one lamp about 55° to the left of the camera at
roughly the specimen's height, and a dim glow from behind, where the pale backdrop is. Nobody told
the program where the lamp was.

## Why a turntable scan is good for this

From one photo, a dark patch could be dark leaf or shadow. Most relighting methods need extra
captures under different lights, or a neural network's guess, to tell them apart. In this scan
the camera and lamp stand still and the specimen turns, so seen from the leaf the lamp circles all
the way round it. Every patch is photographed under many light directions. What stays the same
is the leaf; what changes with the angle is the light.

## Methods looked at

| Method | Idea | Used here? |
|---|---|---|
| [Relightable 3D Gaussian](https://arxiv.org/abs/2311.16043v2) | Normal, albedo and roughness per splat, shared environment light, ray-traced visibility | Yes, the basic recipe |
| [GS-IR](https://arxiv.org/html/2311.16473v3) | Normals from depth, baked occlusion | Occlusion idea, but from a visual hull |
| [RotLight](https://arxiv.org/html/2602.08724v1) | Turn the object 2 or 3 times under a fixed light to pin down albedo | Yes: this scan has 256 such turns |
| [Free Your Hands / turntable relighting](https://arxiv.org/html/2503.05511v3) | Learns appearance against turntable angle with a small network, no albedo | No: it does not remove the light |
| [Subsurface scattering for 3DGS](https://arxiv.org/pdf/2408.12282) | Network for light inside the material, needs a light stage | Replaced by a simple translucency term |
| [Diffusion relighting](https://arxiv.org/html/2409.08947v2) | An image model invents the other lightings | No: needs a GPU and invents detail |
| [Intrinsic decomposition of splats](https://arxiv.org/pdf/2606.31637) | Albedo from a video diffusion model, then shading and residual layers | Only the separate residual layer |

## How it works

    colour = albedo x (light from the front + translucency x light from behind) + gloss x highlight + leftovers

* **Light:** 128 directions fixed to the camera, shared by all splats, white on average.
* **Shape:** surface direction and shadows come from a solid visual hull of the silhouettes. Each
  splat may tilt its own normal a little. Visibility is a table of splats x 128 directions.
* **Leftovers:** in the last 40% of training a small penalised view-dependent term picks up what
  the model misses, mostly fine glints. It is thrown away in every relit or unlit picture.
* **Speed:** 7,000 steps at 210x280 took 79 minutes on 2 CPU threads, with no GPU.

## What failed on the way

**Constant colour does not remove the light.** The control run gives every splat a single colour
and no light model, which ought to average the lamp away. Instead training stacks differently
coloured splats in thin layers, so each side shows its own brightness and the light is still there.

![Control run against the light model](results/control_no_light_model.jpg)

**The first silhouettes were blobs.** They were compared with a guessed backdrop, which gave the
wrong shape and so wrong normals. Averaging the backdrop only over frames where the specimen is
out of the way, and repeating three times, fixed it.

![Silhouettes](results/silhouettes.jpg)

**Dark and glowing patches under new lamps.** In a short 500-step test, splats in the middle of
the thin leaf carried the normal of the far face, so they went dark when lit from the front (top)
and glowed when lit from behind (bottom). Splats seen clearly from behind now use the face being seen.

![Patches in the test run](results/failure_dark_patches.jpg)

**Pale rim.** The outline is out of focus, so its splats soaked up the pale backdrop and glowed on
a dark page (top). About 4,400 of 40,231 splats at the outline are removed before display (bottom).
The PSNR figures above are from before this trim.

![Rim before and after trimming](results/failure_pale_rim.jpg)

## Limits

* Overall brightness and tint of the leaf cannot be known from the scan. The light is assumed
  white on average, so a coloured lamp would tint the albedo.
* The lamp only ever circled at one height. Lamps from above or below are extrapolated.
* Glints are softer than in the photos: the 128 light directions are about 18° apart.
* Light through the leaf is a simple guess and stays patchy with a lamp behind.
* A faint pale edge remains in some views, and the underside of the putty was never photographed.
* There is no known true albedo for this seedling, so the split was checked only as described above.

## Run it

```
pip install -r ../gaussian_splatting/requirements.txt scipy
python train_relight.py ../examples/360tarama1 -out runs/seedling_relight --reverse --normalize_exposure --rig ../gaussian_splatting/results/seedling_meta.json
python render_relight.py runs/seedling_relight -baked ../experiments/gaussian_splatting/seedling.ply
```

Add `--no_light` for the control run. `--rig` takes the turntable geometry from an earlier plain
splat run of the same scan, so run `gaussian_splatting/train.py` first for a new specimen.

| File | |
|---|---|
| `relight_core.py` | light, shading, visual hull, visibility, lamps |
| `train_relight.py` | training and held-out scores |
| `render_relight.py` | pictures, video, web viewer data, unlit .ply |
| `../experiments/gaussian_splatting/relight.html` | web viewer with the movable lamp, for both specimens |
