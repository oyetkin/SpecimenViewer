# Light field viewers

Two scans, two shapes of light field, one idea: every pixel comes from a real photograph, looked up through a rough 3D shape of the specimen.

| | Purple flower | Yellow flower |
|---|---|---|
| The camera | stood still, the flower turned | travelled over the flower in a 17 × 17 grid |
| Photographs | 256, all the way round | 288, through a window of about 2½ degrees |
| Shape from | silhouettes and carving | parallax (plane sweep) |
| Open it | [viewer](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/purple_flower.html) | [viewer](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/yellow_flower.html) · [in the VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=4) · [without the sun's shadows](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/yellow_flower_clean.html) |
| Read on | [Turntable scans](#turntable-scans) | [Planar scan](#planar-scan-the-yellow-flower) |

# Planar scan: the yellow flower

This scan was made to become a light field, and now it is one. **The original scan was performed by Bünyamin Emre Efe.**

![Seen from five sides](images/yellow/views.jpg)

*The photographs were all taken within about 1¼ degrees of the middle. The views at 12 degrees are made from them. Pink: sheet that no photograph saw, filled in. [Video](images/yellow/orbit.mp4)*

In the [viewer](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/yellow_flower.html), drag to move the viewpoint. The dots at the lower left are the places of the 288 photographs, orange the one in use.
Open the **aperture** and click a petal to focus on it. In the [VR app](../multimodal_vr_app/#the-yellow-flower) it is layer 5, and each eye gets its own view.

## Focus after the fact

![Focus on the sheet, the low petals and the highest tips](images/yellow/focus.jpg)

*All 288 photographs laid on one plane and averaged, which acts like one lens as wide as the whole grid. Left to right, the plane rises from the sheet to the highest petal tips.*

The blur is mild because the grid is small: things on the sheet move only about 64 pixels across the whole raster, and a petal tip about 10 pixels more than that.

## How it works

The classic two-plane light field ([Levoy and Hanrahan 1996](https://doi.org/10.1145/237170.237199), [Gortler et al. 1996](https://doi.org/10.1145/237170.237200)): one plane holds the camera places, the other is the sheet of paper.

1. **Camera places** come from the grain of the paper, fitted for the [Blender model](../yellow_flower/) to 0.16 pixels.
2. **Height of the flower.** All photographs are laid on 53 planes, one above the other. At the right height they agree. Photographs are compared only with those of the same few columns, because the flower sagged during the 5½ minutes of the scan.
   Then the heights are smoothed, but not across the step from one petal to the next.

   ![Photo, height, relief](images/yellow/height.jpg)

   *The middle photograph, the heights found (blue low, red high), and the same as a relief.*
3. **What belongs to the flower** is decided by colour: petals have almost no blue, the sheet and its shadows do.
4. **The sheet under the flower** was never photographed (30 % of the picture). Its brightness is carried on from around it, and its shade is the shadow that the measured heights cast in the direction of the sunlight.
5. **Light.** The phone threw a shadow of its own, which travelled with it. A small brightness map per photograph takes it out (*Even light*).
6. **Drawing.** The photograph nearest to the viewpoint is laid over sheet and flower. Photographs are not mixed unless *Blend photos* is on.

## How good is it?

Photographs were left out and rebuilt from the others (`check_planar.py`; slow brightness differences taken out first):

| | Next to a photograph: flower | Detail kept | Outer edge of the grid, from the inner 9 × 9 only: flower |
|---|---|---|---|
| **Height from the photos, nearest photo** (as used) | 27.6 dB | 99 % | 25.7 dB |
| The same, four photos mixed | 28.3 dB | 82 % | 25.8 dB |
| One height for the whole flower | 27.6 dB | 99 % | 25.4 dB |
| Flower flat on the sheet | 27.4 dB | 99 % | 24.0 dB |

- **Inside the grid, depth hardly matters.** The photographs are so close together that even a flat flower gets nearly the same score. What remains is mostly the flower sagging by a pixel or so.
- **Mixing** scores better and looks softer: it averages noise away, and a sixth of the detail with it.
- **Outside the grid, depth is everything**, and no photograph can check it there:

![One height, measured heights, and too far](images/yellow/depth_matters.jpg)

*Left: a flat flower is only a card that turns. Middle: with the measured heights the petals bend. Right: at 50 degrees it falls apart. The viewers stop at 25.*

## What went wrong on the way

**Pale halos.** The sheet under the flower was first filled in with the average of all photographs. At the edge of the hidden part that average comes from a few far-off photographs only, and those are brighter or darker.
Now all photographs are evened out against each other before they are merged.

![Halos before, gone after](images/yellow/failure_halos.jpg)

**Two eyes, two shadows.** In the headset the lower left was bright for one eye and dark for the other: the phone's shadow. This was the reason for the brightness maps.

![Both eyes before and after](images/yellow/failure_two_shadows.jpg)

**A violet glow around the petals.** The first brightness maps took in yellow from the petals next door and "corrected" the paper to violet. They now look at the sheet only.

**Black outlines on the iPhone.** The filled-in sheet kept "how much the photographs saw" in the picture's alpha channel, with 0 under the flower. Safari turns colours black where alpha is 0. The two are now kept as two pictures.

**Still wrong:** a faint glow at the tips of the shadow in views from the right; petals end in thin air, since nothing under them was measured; where one petal lies over another, the step between them is stretched, not cut.

## The clean version

**[Open it](https://oyetkin.github.io/SpecimenViewer/experiments/light_field/yellow_flower_clean.html)**, or layer 8 in the VR app. The sun and its shadows are taken off the petals, the disc and the paper, and the same soft light from above is put on all of them.
Method, failures and limits: [`relighting/yellow_flower/`](../relighting/yellow_flower/).
Layer 11 of the [VR app](https://oyetkin.github.io/SpecimenViewer/multimodal_vr_app/?flower=yellow#l=10) puts these photographs under a sun that can be moved.

![The clean light field from three sides](images/yellow/clean.jpg)

*Middle, and 20 degrees to either side.*

Heights and camera places are still those of the original photographs. Only the colours changed, so **its pictures are repainted photographs, not photographs**: each petal keeps its outline in every one of the 288, and gets the clean paint of all of them together.
Seen from far off to the side, faint outlines of petals can show on the paper.

```
python lf_build_planar.py ../examples/raster_scan_yellow_flower --clean ../relighting/yellow_flower/work/clean_photos ...    # the rest as below
```

## Build it

```
pip install numpy pillow opencv-python-headless scipy
python lf_build_planar.py ../examples/raster_scan_yellow_flower --cameras ../yellow_flower/fit/cameras.npz \
    --sun=-0.8055,-0.4710,0.3596 -out runs/yellow_flower --title "Yellow flower"          # about a minute, no GPU

npm i playwright                                                                          # optional: stills, measurements
python check_planar.py runs/yellow_flower/viewer.html ../examples/raster_scan_yellow_flower ../yellow_flower/fit/cameras.npz
python ../multimodal_vr_app/tools/bake_lightfield.py runs/yellow_flower                   # the VR app's copy, 1.4 MB
```

| File | |
|---|---|
| `lf_build_planar.py` | Photographs and camera places in, `viewer.html` out |
| `planar_geometry.py` | Plane sweep, heights, the hidden sheet, brightness maps |
| `planar_viewer_template.html` | The viewer (WebGL 2); the builder puts the data in |
| `render_planar.js`, `check_planar.py` | Stills from the viewer; the measurements above |

# Turntable scans

Free-viewpoint viewing of a single 360° turntable sweep (fixed camera, specimen on a stepper):
turn the specimen to any angle between the captured frames, and tilt it to look from above or
below the height the camera was at.

```
pip install numpy pillow opencv-python-headless scipy scikit-image fast-simplification
python lf_build.py ../examples/360_scan_purple_flower -out runs/purple_flower --reverse --title "Purple flower"
# open runs/purple_flower/viewer.html in a browser (WebGL 2)

npm i playwright                                  # optional: stills and orbit frames
node render_views.js runs/purple_flower/viewer.html runs/purple_flower/stills --grid
node render_views.js runs/purple_flower/viewer.html runs/purple_flower/stills "45,30" "200,-20,1.5"
```

The build takes about 6 minutes on 4 CPU cores and needs no GPU. `viewer.html` is a single
self-contained file (about 8 MB for 256 frames at 420x560).

### How it works

This is an *unstructured light field* (Buehler et al. 2001, "Unstructured Lumigraph
Rendering"), not a neural network: every pixel on screen comes from one real photo, so
at and near the capture height the detail is the photos' own.

1. **Backdrop plate and mattes.** The camera never moves, so the backdrop, vignette and lens
   smudges are the same in every frame. A robust reweighted average over the sweep gives a
   clean backdrop plate; the colour (and chroma) difference to it gives a soft matte per frame,
   stored as the alpha channel of each embedded WebP frame.
2. **Rig calibration.** Poses come from the rig, not from feature matching (SIFT/COLMAP fail on
   these soft macro frames): frame *k* is the specimen turned by *k* × step. The axis is found
   from the silhouette mirror test (half a turn later the silhouette is mirrored), then axis
   offset, tilt, camera elevation, frames per turn and field of view are refined by maximising
   how well the visual hull reproduces every silhouette.
3. **Geometry proxy.** Visual hull from the mattes, then space carving by photo-consistency
   (Kutulakos and Seitz 2000): surface voxels whose colour disagrees between views about 11°
   apart, or that land on backdrop, are removed until it settles. This opens some of the
   concavities silhouettes cannot see. Marching cubes and decimation give an 80k-triangle mesh.
4. **Rendering (WebGL 2).** For the current angle the four nearest captured frames are picked.
   The proxy is rendered into a shadow map from each of them for visibility, then from the new
   viewpoint; each pixel's surface point is taken from the one frame that sees it from the
   closest direction and composited over the backdrop plate with that photo's own matte as
   alpha. Photos are not mixed (they were until 2026-12-22, and the stills below date from then),
   so nothing is blurred, but the picture steps from photo to photo as it turns.
5. **Surfaces no nearby photo saw.** Looking from above, much of what is visible (tops of
   petals, the inside of the cup) faces away from the four nearest frames. There the renderer
   uses a colour baked per vertex from whichever frames saw that surface, and for surfaces no
   frame ever saw (the camera sat about 4° below the specimen) colours diffused from around
   them. **Mark filled-in** tints these: orange = colour from other frames, pink = never
   photographed and therefore invented.

### What to expect

* Between captured frames and within roughly ±15° of the capture height the views are close to
  photographic.
* Higher up, shapes follow the carved proxy, which is coarse where colours are uniform (petal
  interiors) and the colours there are increasingly baked or invented. Use the tint toggle
  before drawing conclusions from those views.
* The base (blue putty) runs off the bottom of every frame, so its proxy is a rough slab.
* Spin direction matters: the purple flower needs `--reverse` (silhouette fit 0.828 versus
  0.820 the other way, and the splat training agrees).

### Files

| File | |
|---|---|
| `lf_build.py` | command-line builder: frames in, `viewer.html`, `rig.json`, `mesh.ply`, `debug/` out |
| `lf_geometry.py` | backdrop plate, mattes, rig, axis estimate, calibration, visual hull, photo carving, mesh, colour baking |
| `viewer_template.html` | the WebGL 2 viewer; the builder embeds the data into it |
| `render_views.js` | renders stills and orbit frames with the viewer itself in headless Chromium |
| `demo/` | built viewer and renders for the purple flower |

Viewer controls: drag left/right to turn, up/down (or the Height slider, or arrow keys) to look
from above or below, wheel or pinch to zoom. **Show proxy** shows the geometry proxy.
