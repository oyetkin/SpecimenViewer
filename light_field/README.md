# Light field viewer for turntable scans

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

## How it works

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

## What to expect

* Between captured frames and within roughly ±15° of the capture height the views are close to
  photographic.
* Higher up, shapes follow the carved proxy, which is coarse where colours are uniform (petal
  interiors) and the colours there are increasingly baked or invented. Use the tint toggle
  before drawing conclusions from those views.
* The base (blue putty) runs off the bottom of every frame, so its proxy is a rough slab.
* Spin direction matters: the purple flower needs `--reverse` (silhouette fit 0.828 versus
  0.820 the other way, and the splat training agrees).

## Files

| File | |
|---|---|
| `lf_build.py` | command-line builder: frames in, `viewer.html`, `rig.json`, `mesh.ply`, `debug/` out |
| `lf_geometry.py` | backdrop plate, mattes, rig, axis estimate, calibration, visual hull, photo carving, mesh, colour baking |
| `viewer_template.html` | the WebGL 2 viewer; the builder embeds the data into it |
| `render_views.js` | renders stills and orbit frames with the viewer itself in headless Chromium |
| `demo/` | built viewer and renders for the purple flower |

Viewer controls: drag left/right to turn, up/down (or the Height slider, or arrow keys) to look
from above or below, wheel or pinch to zoom. **Show proxy** shows the geometry proxy.
