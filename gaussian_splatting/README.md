# Gaussian splatting of turntable scans

Turns a single 360° turntable sweep (fixed camera, specimen on a stepper) into a 3D Gaussian
splat that can be viewed from new angles, including camera elevations that were never photographed.

```
pip install -r requirements.txt          # torch (CPU build is fine), numpy, pillow, opencv, ninja
python train.py ../examples/360_scan_purple_flower -out runs/purple_flower --reverse
python train.py ../examples/360_scan_led -out runs/led --axis_x 0.655 --tilt -18 --iters 6000
python render_views.py runs/purple_flower           # views/grid.jpg, compare.jpg, orbit.mp4
```

Each run writes `splat.ply` (standard 3DGS format: opens in SuperSplat, antimatter15/splat and
other splat viewers), `model.pt`, `meta.json` (refined rig, held-out PSNR) and held-out test
images (`test/`, photo on the left, render on the right).

## Results (half resolution, CPU)

| Scan | Steps | Splats | Held-out PSNR | Refined rig |
|---|---|---|---|---|
| Purple flower | 7000 | 83k | 32.1 dB | 259.7 frames/turn, tilt -1.7°, elevation -4.9° |
| LED | 6000 | 119k | 28.7 dB | 256.6 frames/turn, tilt -17.0°, elevation -3.9° |

PSNR is measured inside the aperture on every 8th frame, which was left out of training.
Rows of the grids are camera elevation (-15°, 0°, +15°, +30°); every photo was taken at one height.

![Purple flower from new angles](results/purple_flower_grid.jpg)
![LED from new angles](results/led_grid.jpg)

`results/*_compare.jpg`: held-out photo, render at the same angle, render 7.5° away.
`results/failure_backdrop_shell.jpg`: what happens without the backdrop handling below.

The LED is the hard case: clear epoxy refracts what is behind it, which splats cannot do, so
the dome comes out as a milky solid with the inside details painted on, and a moving shadow on
the backdrop leaves some streaks at the lower left.

## How it handles a turntable

Off-the-shelf splat and photogrammetry tools (COLMAP, nerfstudio, Postshot, RealityCapture)
assume a moving camera, so a turntable scan normally needs a hand-made matte on every frame to
hide the static background, plus feature matching, which fails on these soft, shallow
depth-of-field macro frames. Instead this code models the rig directly:

* **Poses from the rig, not from feature matching.** Frame *k* is the specimen rotated by
  *k* × step about the turntable axis (the stepper moves in fixed steps). The axis position and
  tilt in the image are estimated from silhouettes (half a turn later the silhouette is the
  mirror image across the axis). Axis offset, tilt, camera elevation and the step size are then
  refined together with the splats.
* **No hand matte.** Because the camera never moves, the backdrop, vignette and lens smudge sit
  in the same place in every frame. A background plate is built from pixels that never change
  and inpainted where the specimen always sits. Small learned low-resolution corrections (one
  global, one per frame) absorb exposure flicker and moving shadows. The splats are composited
  over this plate.
* **Keeping splats off the backdrop.** A static backdrop can be faked from every angle by a
  shell of splats, so the starting points are carved to the visual hull of the per-frame
  silhouettes, splats that drift out of it are pruned, and alpha over pixels that are surely
  backdrop is penalised.
* **Instead of focus stacking.** The depth of field is very shallow, but as the specimen turns,
  every part passes through the focal plane at some angle. The photometric loss is weighted by
  a per-pixel sharpness map, so each surface patch is learned mostly from the views where it was
  in focus.
* **Spin direction matters.** The wrong direction makes occlusions inconsistent (about 2-4 dB
  worse on held-out frames). Use `--reverse` if a short run (`--iters 1500`) scores better that
  way. The purple flower needs `--reverse`; the raw LED frames do not.

## Speed

No GPU is required. `cpu_raster.cpp` is a tile-based rasterizer (forward and backward, OpenMP)
compiled on first use through `torch.utils.cpp_extension`; it is about 15x faster than the pure
PyTorch fallback in `splat_core.rasterize`. At half resolution (210x280) one step takes 0.3-0.7 s
on 2-4 cores, so a 7000-step run is about 45-60 minutes. On a CUDA machine, the same poses and
background model could be plugged into gsplat for full-resolution training in minutes.

## Files

| File | |
|---|---|
| `train.py` | training loop, densification, evaluation |
| `turntable.py` | frame loading, background plate, silhouettes, axis estimate, visual hull, camera rig |
| `splat_core.py` | Gaussians, projection, spherical harmonics, rasterizer wrappers, SSIM, .ply export |
| `cpu_raster.cpp` | compiled CPU compositing kernel |
| `render_views.py` | angle grid, photo vs render comparison, orbit video |
