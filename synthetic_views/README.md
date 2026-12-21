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
(MediaPipe BlazeFace); no video leaves your machine. Both viewers cross-fade between the nearest stored pictures while you
drag or move your head, then settle on the nearest real one; add `?blend=0` to the URL to see
the raw steps.

## How the synthetic views are made

1. **Camera poses.** The scan has no camera poses, only a fixed camera and a turntable, so the
   poses come from the turntable rig that the Gaussian-splat training refines
   (`gaussian_splatting/train.py` writes `meta.json`: axis position and tilt, camera elevation,
   degrees per step). Frame *k* is the specimen turned by *k* x step; a synthetic camera is the
   same rig with an extra elevation. `seva/seva_client.py` turns these into OpenCV
   camera-to-world matrices and intrinsics (11 deg field of view).
2. **Inputs.** 32 photos spread over the full turn (every 8th frame), exposure-normalised
   because this scan flickers by about +-10%.
3. **Generation.** `seva/seva_modal.py` runs SEVA on a Modal A100 GPU, single pass,
   `chunk_strategy gt`, `T = 44`: every batch is the 32 photos plus 12 new camera positions
   (see Caveats for why not the other modes).
4. **Ordering for consistency.** Targets are sent column by column (all elevations of one angle
   next to each other), so each batch renders a small vertical stack together and neighbouring
   rows agree. This matters most for head tracking, where row changes are what you see.
5. **Packing.** `seva/pack_grid.py` resizes SEVA's 576x768 output to the photo size (420x560),
   adds the photos as row 0 and writes `manifest.json` for the viewer.

Commands used:

```bash
cd seva
O='{"T": 44, "use_traj_prior": false, "chunk_strategy": "gt"}'
# wide coverage: every 5th frame over the first 131 frames (0-182 deg), +5..+90 deg
python seva_client.py grid ../examples/360tarama1 --meta ../gaussian_splatting/results/seedling_meta.json \
    --reverse --normalize_exposure --frame_stop 131 --frame_every 5 --elevations $(seq 5 5 90) \
    --jobs 2 --split azimuth --options "$O" --out jobs/synth2_wide
# head tracking: every frame of the first half (128 frames), 1..9 turntable steps up
python seva_client.py grid ../examples/360tarama1 --meta ../gaussian_splatting/results/seedling_meta.json \
    --reverse --normalize_exposure --frame_stop 128 --elevations 1 2 3 4 5 6 7 8 9 --elev_in_steps \
    --jobs 4 --split azimuth --options "$O" --out jobs/synth2_vr
# send each job (SEVA_URL / SEVA_API_KEY: the deployed Modal endpoint), then pack
python seva_client.py run jobs/synth2_vr_0.zip --out runs/synth2_vr_0      # ... for every job
python pack_grid.py runs/synth2_wide_0 runs/synth2_wide_1 --out ../synthetic_views/wide
python pack_grid.py runs/synth2_vr_0 runs/synth2_vr_1 runs/synth2_vr_2 runs/synth2_vr_3 --out ../synthetic_views/vr
```

Setting up the Modal side once (deploy, secrets) is described in `seva/README.md`; after that a
push to `seva/seva_modal.py` redeploys through GitHub Actions.

Cost: the final 1,638 views took 4.5 A100 hours (9.8 s per view, about $11 at roughly $2.50 an
hour), run 4 jobs at a time, about 1 h 40 min wall clock. The failed `gt-nearest` attempt
(below) cost about another 2.5 GPU hours.

## Caveats

**Everything above the photographs is invented.** SEVA never saw the seedling from above; it
draws what a seedling on a blob of putty plausibly looks like. Up to about +40 deg the views
stay close to the photos. By +60 deg the leaf shapes are SEVA's guess, and at +75 to +90 deg it
bends the leaves into shapes that are only loosely tied to the real ones. Treat the upper rows
as illustration, not measurement.

**How SEVA fills its batches matters.** SEVA cannot render 1,600 views at once: it works on
batches of 44 frames that it sees together, and the chunking mode decides what fills them.

- `gt` (used here; "gt" = ground truth): every batch gets the same 32 real photos plus 12 new
  camera positions. Each batch is anchored only to real data and knows nothing about the other
  batches, so errors cannot spread. The price is that two batches can disagree slightly, which is
  why the targets are sent column by column: one angle's elevations are always drawn together.
- `gt-nearest` (the first attempt): each batch gets the 32 photos, 8 new positions and 4 views
  SEVA itself made in an earlier batch (the nearest ones), to help neighbouring batches match.
  On 40-view rings (about 5 batches) this was fine. On these grids (30 to 50 batches) it became a
  chain of copies of copies: a small colour or gloss error in one batch was fed into the next,
  and after about 12 batches the views turned into glossy, oversaturated scenes with a dish and
  a purple wall that do not exist.
- SEVA's default two-pass `interp` mode failed in a different way on the purple flower: it
  invented a different flower between its few anchor views (see `../seva/README.md`).

The failed wide set (`gt-nearest`). Rows: photos, then +15, +30 ... +90 deg; columns: 0 to
about 170 deg. The first columns are fine, later ones drift:

![gt-nearest drift](failures/wide_gt_nearest_drift.jpg)

The 42-view test of `gt` mode that replaced it (photos, then +15 ... +90 deg, 7 angles): no
drift, plausible up to about +60 deg:

![gt mode test](failures/fix_test_gt_mode.jpg)

The final sets above were generated with `gt` mode.

The final head-tracking set (`gt` mode). Rows from bottom: photos, +4.2, +8.4, +12.6 deg;
columns: 0, 45, 90, 135, 178 deg. Rows agree with each other and with the photos, the leaves
keep their shape, and the putty base sinks as the camera rises, which is the parallax the head
tracking needs:

![head-tracking set](images/vr_grid.jpg)

The final wide set (`gt` mode). Rows from bottom: photos, +15, +30 ... +90 deg; columns: 0, 42,
91, 133, 183 deg. No drift anywhere in the grid. Up to +30 deg it matches the photos well; from
+45 deg the putty base grows into a mound and the leaves start to bend; at +75 and +90 deg the
views are SEVA's own idea of a top view:

![wide set](images/wide_grid.jpg)

**Other limits.** SEVA works at 576x768 and was trained on ordinary video, not a near-
orthographic 11 deg lens, so fine texture is softer than in the photos. The backdrop in the
synthetic rows is SEVA's guess too (the real backdrop does not turn with the specimen). The
photos are exposure-normalised in row 0 so rows match in brightness.
