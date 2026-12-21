# Synthetic views of the seedling (360tarama1)

Plain image viewers, like the 2018 turntable viewer: every position shows one stored picture.
Row 0 holds the real photographs; every other row is a view the camera never took, generated
by [Stable Virtual Camera](https://github.com/Stability-AI/stable-virtual-camera) (SEVA,
Stability AI, non-commercial licence, which also covers these images).

| Set | Live viewer | Grid | What it is for |
|---|---|---|---|
| Wide coverage | [wide.html](https://oyetkin.github.io/SpecimenViewer/synthetic_views/wide.html) | 19 elevations (0, +5 ... +90 deg) x 27 angles (0-182 deg, 7.0 deg apart) | Look from the capture height up to straight down |
| Head tracking | [vr_headtracking.html](https://oyetkin.github.io/SpecimenViewer/synthetic_views/vr_headtracking.html) | 10 elevations (0, +1.4 ... +12.6 deg) x 128 angles (0-180 deg, 1.4 deg apart) | Small vertical parallax driven by your head through the webcam |

Elevations are relative to the capture height (the camera itself sat about 3 deg below
horizontal). Everything above roughly +40 deg is SEVA's guess: nothing up there was photographed.

**Controls.** Drag left/right to turn, up/down to change elevation (arrow keys also work). In
the head-tracking viewer press *Head tracking*, allow the camera, and move your head up and
down; the row follows your head (your current position = middle row, *Re-centre head* resets
it, the slider sets how far you move for the full range). Face detection runs in the browser
(MediaPipe BlazeFace); no video leaves your machine.

## How the synthetic views are made

1. **Camera poses.** The scan has no camera poses, only a fixed camera and a turntable, so the
   poses come from the turntable rig that the Gaussian-splat training refines
   (`gaussian_splatting/train.py` writes `meta.json`: axis position and tilt, camera elevation,
   degrees per step). Frame *k* is the specimen turned by *k* x step; a synthetic camera is the
   same rig with an extra elevation. `seva/seva_client.py` turns these into OpenCV
   camera-to-world matrices and intrinsics (11 deg field of view).
2. **Inputs.** 32 photos spread over the full turn (every 8th frame), exposure-normalised
   because this scan flickers by about +-10%.
3. **Generation.** `seva/seva_modal.py` runs SEVA on a Modal A100 GPU. Settings that work for
   turntable scans: single pass, `chunk_strategy gt-nearest`, `T = 44`, so every batch of 12
   new views is generated together with all 32 photos. SEVA's default two-pass `interp` mode
   invented a different specimen between its anchors (see `seva/README.md`).
4. **Ordering for consistency.** Targets are sent column by column (all elevations of one angle
   next to each other), so each batch renders a small vertical stack together and neighbouring
   rows agree. This matters most for head tracking, where row changes are what you see.
5. **Packing.** `seva/pack_grid.py` resizes SEVA's 576x768 output to the photo size (420x560),
   adds the photos as row 0 and writes `manifest.json` for the viewer.

Commands used:

```bash
cd seva
# wide coverage: every 5th frame over the first 131 frames (0-182 deg), +5..+90 deg
python seva_client.py grid ../examples/360tarama1 --meta ../gaussian_splatting/results/seedling_meta.json \
    --reverse --normalize_exposure --frame_stop 131 --frame_every 5 --elevations $(seq 5 5 90) \
    --jobs 2 --split elevation --out jobs/synth_wide
# head tracking: every frame of the first half (128 frames), 1..9 turntable steps up
python seva_client.py grid ../examples/360tarama1 --meta ../gaussian_splatting/results/seedling_meta.json \
    --reverse --normalize_exposure --frame_stop 128 --elevations 1 2 3 4 5 6 7 8 9 --elev_in_steps \
    --jobs 3 --split azimuth --out jobs/synth_vr
# send each job (SEVA_URL / SEVA_API_KEY: the deployed Modal endpoint), then pack
python seva_client.py run jobs/synth_vr_0.zip --out runs/synth_vr_0      # ... for every job
python pack_grid.py runs/synth_wide_0 runs/synth_wide_1 --out ../synthetic_views/wide
python pack_grid.py runs/synth_vr_0 runs/synth_vr_1 runs/synth_vr_2 --out ../synthetic_views/vr
```

Setting up the Modal side once (deploy, secrets) is described in `seva/README.md`; after that a
push to `seva/seva_modal.py` redeploys through GitHub Actions.

Cost: about 11.5 s of A100 time per view (roughly $2.50 an hour), so 1,638 views here were
about 5 GPU hours, run 4 at a time.
