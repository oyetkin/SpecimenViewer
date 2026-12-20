# SDF mesh reconstruction of turntable scans

Turns a single 360° turntable sweep (fixed camera, specimen on a stepper) into a signed distance
field: a clean, watertight surface that can be rendered from any viewpoint and exported as a
coloured mesh for measuring, 3D printing or a web viewer. It is the surface counterpart of the
Gaussian splats in `gaussian_splatting/`: splats look better on fuzzy detail, the SDF gives one
closed surface with no fog.

```
pip install -r requirements.txt
python train_sdf.py ../examples/360_scan_purple_flower -out runs/purple_flower --reverse
python render_sdf.py runs/purple_flower        # views/grid.jpg, grid_shaded.jpg, orbit.mp4
python export_mesh.py runs/purple_flower --crop # mesh_cropped.ply / .glb with the mount trimmed
```

Each run writes `mesh.ply` (full resolution), `mesh.glb` (decimated for the browser), `model.pt`,
`meta.json` (refined rig, held-out PSNR, log), `test/` (held-out photo | render) and
`progress_*.jpg`.

## Purple flower result (`results/purple_flower/`)

`--reverse`, 6000 steps, 192³ grid, about 75 minutes on 4 CPU cores. Held-out PSNR **30.7 dB**
over 32 frames never used in training (`test/`: photo left, render right).

* `views/grid.jpg`, `views/grid_shaded.jpg`: spin 0-300° × camera elevation -30° to +85°
  (the scan only covered about -4°); colour and shaded geometry.
* `views/orbit.mp4`: one turn with the camera bobbing between -20° and +50°.
* `mesh_cropped.glb` / `.ply`: clay mount cut to a cylinder plinth (auto crop), watertight.
  `mesh.glb` / `.ply`: everything inside the box.
* `viewer.html`: serve the folder (`python -m http.server -d results/purple_flower`) and open
  `viewer.html?src=mesh_cropped.glb`.
* `model.pt` (130 MB) is too large for GitHub; it is kept in the project files.

Free-viewpoint renders use `python render_sdf.py RUN` (auto crop, `--crop R Y`, `--no_crop`).
For viewpoints above or below the scanned height, the view direction given to the colour network
is clamped to the photographed band, otherwise view-dependent colour is extrapolated and goes dark.
`python export_mesh.py RUN --crop` writes the cropped mesh.

## How it works

* **Camera poses from the rig.** As in `gaussian_splatting/turntable.py` (copied here so this
  folder runs on its own): frame *k* is the specimen turned by *k* × step about the turntable
  axis. The axis is found from silhouettes; axis offset, tilt, camera elevation and the step are
  refined during training. Feature matching (COLMAP) fails on these soft macro frames.
* **Backdrop plate.** The camera never moves, so the backdrop is the same in every frame. Each
  pixel is averaged over the frames where it is clearly not specimen; where the specimen
  nearly always covers it (around the stem), a smooth polynomial fill is used. A small learned
  low-resolution correction absorbs exposure flicker. Silhouettes against this plate are much
  cleaner than against a temporal mean.
* **Visual-hull start.** The silhouettes are carved into a voxel hull, which sets the bounding
  box and the starting SDF (signed distance transform of the hull). The SDF is kept positive
  outside the dilated hull, so no surface can appear where every view sees backdrop.
* **Dense-grid NeuS.** The SDF lives in a voxel grid (96³ → 144³ → 192³, coarse to fine), colour
  in a coarser feature grid plus a small MLP that takes the surface normal and view direction
  (so highlights move as they should). Rays are rendered with the NeuS weighting, with an
  eikonal term and a Laplacian smoothness term near the surface. Grid lookups instead of a big
  MLP make it practical on a CPU: about 0.5 s per step with 3072 rays on 4 cores.
* **Focus.** The photometric loss is weighted by per-pixel sharpness, so each surface patch is
  learned mostly from views where it was in focus.
* **Mesh.** Marching cubes on the grid, largest connected piece kept, closed where the specimen
  leaves the box (the clay base is cut by the bottom of the frame, giving a flat cut). Vertex
  colours are the learned colour seen head-on.

## Limits

* One camera height: the top of the flower and the underside are only seen at grazing angles,
  so they come from the visual hull and smoothness, not from detail in the photos. A second
  sweep at another elevation (the 2018 two-axis rig) would fix this.
* Hairs, translucent petal edges and anything thinner than about one voxel (~1/190 of the box)
  are lost or thickened. The splats keep those better.
* The clay base extends past the frame, so its outer part is cut by the bounding box.

## Files

| File | |
|---|---|
| `train_sdf.py` | preprocessing, visual hull, training loop, evaluation |
| `sdf_core.py` | SDF and feature grids, NeuS renderer, backdrop plate, silhouettes |
| `turntable.py` | frame loading, axis estimate, carving, camera rig (from `gaussian_splatting/`) |
| `export_mesh.py` | marching cubes, vertex colours, PLY / GLB export |
| `render_sdf.py` | free-viewpoint grid, shaded geometry, orbit video |
| `viewer.html` | three.js viewer for `mesh.glb` (colour, lit, geometry) |
