# Blender model of the purple flower

A Blender scene of the [purple flower scan](https://oyetkin.github.io/SpecimenViewer/360_scan_purple_flower.html):
every petal, sepal, stamen and the putty is its own clean surface, fitted to the scan frames, with
the scan's camera, light, backdrop and eyepiece rebuilt around it.

**[Open the viewer](https://oyetkin.github.io/SpecimenViewer/blender_model/wide.html)**: 988 Blender
renders at the spacing of the [SEVA wide-angle set](../synthetic_views/README.md) (7° around, 5° up).
Scene file: [`purple_flower.blend`](purple_flower.blend) (textures packed, millimetres).

**[Open it in the specimen viewer, with VR](https://oyetkin.github.io/SpecimenViewer/)**:
every step of the scan (1.4°) on 19 rings from the capture height to 90° higher,
[4,864 renders](../four_layer/), next to the real scan, a wireframe and a point cloud. The same renders were also put through the
[Gaussian splat and light field pipelines](../experiments/from_blender_renders/).

![Scan frames above, Blender renders below](images/scan_vs_blender.jpg)

*Top: photographs, 60° apart. Bottom: the Blender scene from the same camera at the same angles.*

The [yellow flower](../yellow_flower/) is a second model, built from photographs taken only from above.

## Which flower is it?

**Most likely *Veronica polita*, the grey field-speedwell.**

![What identifies it](images/identification.jpg)

| Seen in the scan | What it says |
|---|---|
| Two stamens on a short tube, four sepals | Genus *Veronica* (speedwells): [4 calyx segments, 2 stamens](https://eflora.library.sydney.edu.au/taxon/veronica) |
| Petal lobes about 1.4 to 1.8 mm long, sepals 1.7 to 2.1 mm (taking the flower as 3 mm tall) | Fits *V. polita* ([lobes 1.0 to 1.5 mm, calyx 1.5 to 3.0 mm](https://www.nzflora.info/factsheet/taxon/Veronica-polita.html)). The common *V. persica* is far too big ([lobes 5 to 8 mm, calyx 5 to 7 mm](https://nzflora.info/factsheet/taxon/Veronica-persica.html)) |
| Blue all round, white at the base; pointed sepals with hairy margins | *V. polita* again. *V. cymbalaria*, the speedwell most often recorded around İzmir, has white flowers |
| Spring, roadside | *V. polita* [grows on roadsides and flowers from autumn to June in Turkey](https://turkiyebitkileri.com/foto%C4%9Fraf-galerisi/plantaginaceae-sinirotugiller/veronica-mavi%C5%9Fot/veronica-polita.html); iNaturalist has records within 100 km of İzmir |

Two caveats. **This flower has five petal lobes, and speedwells normally have four.** All five can be
followed right round the turntable, so it looks like an unusual individual rather than a
misreading. And fruit and leaves, which would settle a small speedwell for certain, are not in the scan.

## The model

![Views from above](images/wide_grid.jpg)

*Rows from the bottom: capture height, +15°, +30° ... +90°. Columns: every 56° or so.*

What is measured and what is not:

| Part | Where it comes from |
|---|---|
| 5 petals, 4 sepals, tube, stem | Fitted to the photographs. The outsides are 59 to 90% photographed; the inside of the drooping front petal and of the sepals only 15 to 26%, so the rest of their colour is spread from what was seen |
| 2 stamens | Position and curve fitted, thickness and colour set by hand (they are a few pixels wide) |
| Putty | Fitted as a height map; below the frame it is simply continued to the table |
| Hairs | Scattered at random with the length seen in the photos, not placed individually |
| Ovary, style, bottom of the throat | **Assumed.** The camera sat about 6° *below* the rim, so nothing in there was photographed. In their own collection, "Assumed parts" |
| Table | **Assumed.** Only the backdrop wall is in the photographs |

Compared with the SEVA images of the seedling, nothing changes shape between views here, because it is
one solid object: views from above are extrapolated only in what the camera could not see.

### Wireframe and point cloud

![Wireframe](images/wireframe.png)

![Colour point cloud](images/point_cloud.png)

*Made by `render_model_views.py`: 76,324 vertices and 74,817 faces. The picture shows 23,323 evenly spaced points; [`point_cloud.ply`](point_cloud.ply)
holds 104,990, coloured by the paint without the lamps. An earlier picture drew all points at random spacing, and the far side
of the petals showed through the gaps as pale specks.*

## How it was made

1. **Landmarks.** Petal tips, sepal tips, anthers and stem were read by eye off twelve frames, 30° apart.
   Tracking each across the turn gives its 3D position and showed that there are five petals.
2. **Surfaces** (`fit_surfaces.py`). Each part starts as a smooth B-spline patch through its landmarks.
   The patch is covered in flat Gaussians and drawn with the rasterizer from
   [`gaussian_splatting/`](../gaussian_splatting/), so the difference to the photo pushes the patch into shape.
   Paint and light are separated: the lamp stays put while the flower turns. Result: 28.7 dB on frames
   left out of the fit (free-form splats reach 32.1 dB, the SDF mesh 30.7 dB, but neither gives separate parts).
3. **Texture** (`bake_textures.py`). Veins are copied from the sharpest square-on frame of each spot.
   The outer edge of each petal borrows its paint from further in.
4. **Scene** (`build_scene.py`). Meshes with a separate outer and inner texture, light passing through the
   petals, depth of field, the backdrop as a curved sheet, and the turntable as an animated empty.
5. **Light** (`calibrate_lights.py`). The scene is rendered once per lamp and the lamp strengths are solved
   against the photos. The answer is one lamp at the front left. The remaining error on the specimen is
   0.11 (0 to 1 brightness scale); over whole frames the finished renders score 24.4 dB against the photos.
6. **Renders** (`render_rings.py`). Cycles on a 4-core CPU, about two hours for all 4,864 pictures; the
   988 pictures of the viewer above are every 5th column. No paid GPU was used.

```bash
pip install bpy torch numpy scipy pillow opencv-python-headless trimesh ninja   # Python 3.13, g++ for the rasterizer
python fit_surfaces.py --stages 4:400:28,2:1800:56,1:900:104    # 15 min; --init continues from an earlier fit
python bake_textures.py && python calibrate_lights.py           # 2 min
python build_scene.py                                           # writes purple_flower.blend
python render_rings.py --out rings --worker 0/2 --threads 2 & python render_rings.py --out rings --worker 1/2 --threads 2
python render_grid.py --from_rings rings                        # wide/, for wide.html
python render_model_views.py                                    # wireframe and point cloud
```

The SEVA set covers half a turn (27 angles). These renders keep its spacing but cover the whole turn
(52 angles), because the open front of this flower is in the other half.

## What went wrong on the way

**The first full fit was too stiff.** A strong smoothness penalty kept the sepals flat and the paint
blurred, and silhouettes that ran 2 pixels wide inflated every part (27.8 dB). Letting the stiffness fade
during the fit, and counting only the certain core of the silhouette, fixed most of it.

![Stiff fit against final fit](images/failure_stiff_fit.jpg)

**Light and putty.** Sorting pixels into petal, leaf and putty by hue put the pale petal backs with the
putty, and the render came out dull; the fitted shapes now say which part a pixel shows. Smoothing the
creased putty by distance in plan raised a false ridge at its steep edge; it is now smoothed along its own surface.

![Light and putty failures](images/failure_light_and_putty.jpg)

**Thick-looking petals.** The petals are sheets with no thickness, but the first version looked thick, with
a pale border like a cut edge. The fitted outline ran a little past the real petal, and the fit hid the surplus by
painting it the grey of the backdrop. That matched the photos and showed up from every other direction. So the
thickness was not needed to match the scan. Now the outer 12% of each petal has to use the paint from further in, so a
surplus edge costs error and the outline shrinks to the real one; the same rule applies when the veins are
baked, where some grey had crept back in on the inside of one petal.

![Before and after the rim fix](images/failure_petal_rim.jpg)

*Top: first version. Bottom: now. Same cameras.*

**Still not right:**

- The petals are thinner-looking and crisper than the photos, and some sepal curls are flattened: the narrow
  curled sepal at the front hides more of the tube than it should.
- The first petal shows its pale outer side at 300°, where the photo shows blue.
- The leaf scrap stuck to the putty is only paint, not a shape, and the blurred dark spot that drifts through
  the right of some scan frames is left out.
- Petals cross slightly at their bases, visible from above.

## Files

| File | |
|---|---|
| `purple_flower.blend` | The scene |
| `render_rings.py`, `render_grid.py`, `render_model_views.py` | All scan steps on 19 rings; the subset for `wide/`; wireframe and point cloud |
| `rings_for_splats.py` | Lays the rings out for the splat trainer |
| `wide.html`, `wide/` | Image grid viewer and its 988 renders |
| `point_cloud.ply` | The colour point cloud |
| `fit/purple_flower.npz`, `fit/textures.npz`, `fit/lights.json` | Fitted surfaces, textures, lamp and paint values |
| `surfaces.py` | Surface patches shared by the scripts |
