# 3D experiments: live previews

Interactive previews of the free-viewpoint experiments on the turntable scans. Code, method notes
and full results live in [`light_field/`](../light_field/), [`sdf_mesh/`](../sdf_mesh/) and
[`gaussian_splatting/`](../gaussian_splatting/); this folder only holds the web viewers and the
assets they load, so GitHub Pages can serve them.

| Experiment | Live preview | Size | Notes |
|---|---|---|---|
| Light field (unstructured lumigraph, WebGL2) | [purple flower](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/purple_flower.html) | 7.4 MB, self-contained | Drag to turn and look from above or below; "Mark filled-in" shows surface no photo saw. |
| Light field of a planar scan (two-plane, with depth) | [yellow flower](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/yellow_flower.html) | 17 MB, self-contained | Drag to move the viewpoint, open the aperture and click to focus. Original scan by Bünyamin Emre Efe. Method and failures in [`light_field/`](../light_field/). |
| The same without sun and shadows (**repainted photographs**) | [yellow flower, clean](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/yellow_flower_clean.html) | 9 MB, self-contained | The light is taken off the petals and a soft one put on. [`relighting/yellow_flower/`](../relighting/yellow_flower/). |
| SDF / watertight mesh (NeuS on CPU) | [purple flower](https://oyetkin.github.io/SpecimenViewer/experiments/sdf_mesh/purple_flower.html) | 3.8 MB glb | Clay mount cropped. Switch colour, lit, and geometry-only views. |
| Gaussian splatting | [purple flower](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=purple_flower) · [LED](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=led) · [seedling](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=seedling) | 20 / 28 / 16 MB ply | Standard 3DGS .ply with SH degree 3, drawn with [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D). Left drag orbits, right drag pans, wheel zooms. |
| Gaussian splatting + SEVA views | [purple flower, +20° ring](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=purple_flower_seva) · [purple flower, all rings](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=purple_flower_seva_all) · [seedling, +20/+40° rings](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=seedling_seva) · [seedling, all rings](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=seedling_seva_all) | 16-18 MB ply each | Same splats trained with extra synthetic views from [Stable Virtual Camera](../seva/README.md) above and below the capture height. Best seen from above; compare with the plain flower. |
| Blender model (separate fitted petals, sepals, stamens; Cycles renders) | [purple flower](https://oyetkin.github.io/SpecimenViewer/blender_model/wide.html) · [next to the real scan, wireframe and point cloud](https://oyetkin.github.io/SpecimenViewer/four_layer/) | 22 MB, 988 pictures · about 325 MB, loaded at launch | Drag to turn and rise to straight above. Method, failures and the .blend file in [`blender_model/`](../blender_model/). |
| Blender model from a raster scan taken from above | [yellow flower](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow) | 5 MB for the live model, then the pictures | 288 photographs, parallax and cast shadows. The underside and the size are assumed. Method, failures and the .blend file in [`yellow_flower/`](../yellow_flower/). |
| Light field from Blender renders (**generated input, not photographs**) | [purple flower, rendered](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/purple_flower_render.html) | 26 MB, self-contained | One turn plus 18 rings up to 90°, rendered from the Blender model. Results and failures in [`from_blender_renders/`](from_blender_renders/). |
| Gaussian splat from Blender renders (**generated input, not photographs**) | [purple flower, rendered](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=purple_flower_render) | 17 MB ply | Same renders as the light field above. 28.1 dB on left-out renders. Results and failures in [`from_blender_renders/`](from_blender_renders/). |
| Relightable Gaussian splat | [seedling with a movable lamp](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/relight.html) · [seedling, light removed](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=seedling_unlit) | 6.5 / 2.4 MB | The microscope lamp is estimated and taken out of the colours; method and failures in [`relighting/`](../relighting/). |
| **Yellow flower under a movable sun**, splat and model (**relief and paint from the photographs, receptacle made up**) | [relighting viewer](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/relight_sun.html) · [in the VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=8) | 5 MB | Under the sun of the scan it matches the photograph. Original scan by Bünyamin Emre Efe. [`relighting/yellow_flower/`](../relighting/yellow_flower/#under-a-sun-that-moves). |
| The first version of it, in softer light (**shape from the Blender model, paint from the photographs**) | [with a movable lamp](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/relight.html?scan=yellow_flower_relight) · [light removed](https://oyetkin.github.io/SpecimenViewer/experiments/gaussian_splatting/viewer.html?scan=yellow_flower_unlit) | 4.8 / 6.1 MB | Shadows cut out of the petals before training. Original scan by Bünyamin Emre Efe. Method and failures in [`relighting/yellow_flower/`](../relighting/yellow_flower/). |

Held-out PSNR (frames left out of training): light field n/a (it shows the photos themselves),
SDF mesh 30.7 dB, splats 32.1 dB (purple flower), 28.7 dB (LED) and 30.9 dB (seedling, 360tarama1); with SEVA views 31.2 dB
(+20° ring) and 31.8 dB (all rings) for the flower, 30.0 dB (+20/+40°) and 30.1 dB (all rings) for the seedling.

## Failed splat runs

Kept because they show what goes wrong:

- [Backdrop shell (LED)](gaussian_splatting/failures/1_backdrop_shell_led.jpg): splats painted the static backdrop onto a shell around the specimen.
- [Wrong spin direction (flower)](gaussian_splatting/failures/2_wrong_spin_direction_flower.jpg)
- [Wrong axis tilt (LED)](gaussian_splatting/failures/3_wrong_axis_tilt_led.jpg)
- [Backdrop shell, angle grid (LED)](gaussian_splatting/failures/4_led_shell_angle_grid.jpg)

## Files

```
light_field/purple_flower.html        copy of light_field/demo/purple_flower_lightfield.html
light_field/yellow_flower.html        built by light_field/lf_build_planar.py
light_field/yellow_flower_clean.html  the same with --clean
sdf_mesh/purple_flower.html           sdf_mesh/viewer.html, defaulting to purple_flower.glb
sdf_mesh/purple_flower.glb            copy of sdf_mesh/results/purple_flower/mesh_cropped.glb
gaussian_splatting/viewer.html        splat viewer (?scan=purple_flower | purple_flower_render | purple_flower_seva | purple_flower_seva_all | led | seedling | seedling_seva | seedling_seva_all | seedling_unlit | yellow_flower_unlit)
gaussian_splatting/relight.html       relightable splat viewer (?scan=seedling_relight | yellow_flower_relight)
gaussian_splatting/relight_sun.html   the yellow flower under a movable sun; uses the code and data of multimodal_vr_app/
gaussian_splatting/*.ply, *.json      trained splats and their training metadata
```

Every page here loads `../views.js` for its *All views* menu. A page that is built again needs that script tag again.

The three.js and GaussianSplats3D viewers load their libraries from jsDelivr, so they need a network connection.
