# SEVA novel views for turntable scans

Generates synthetic views of a turntable scan from above and below the capture height with
[Stable Virtual Camera](https://github.com/Stability-AI/stable-virtual-camera) (SEVA, Stability AI,
non-commercial licence, which also covers its outputs), to use as extra training frames for the
Gaussian splats (`../gaussian_splatting`) and the light field (`../light_field`).

SEVA runs on [Modal](https://modal.com) serverless GPUs (A100 80 GB by default). Nothing runs
between jobs: the GPU container stops 30 s after its last job, so idle cost is only the cached
weights in a Modal Volume.

## Files

- `seva_modal.py`: the Modal app. A GPU class that loads SEVA once per container and renders
  rings of target views (`img2trajvid`, semi-dense settings: cfg 3, short side 576, two-pass
  `interp` sampling), plus a small HTTPS endpoint (`/submit`, `/result/{id}`, `/cancel/{id}`)
  guarded by a bearer key.
- `seva_client.py`: builds a job zip from a scan folder using the turntable rig values the splat
  training refined (`meta.json`), sends it, polls and unpacks the result.
- `jobs/`: the job zips that were sent.

## Setup (once, on a machine with `pip install modal` and `modal token set ...`)

```bash
modal secret create huggingface HF_TOKEN=<token of an HF account that accepted the SEVA terms>
modal secret create seva-api SEVA_API_KEY=<long random string>
modal deploy seva/seva_modal.py      # prints https://<workspace>--seva-views-api.modal.run
```

The HTTPS endpoint exists because some environments (including Claude's cloud sessions) cannot
reach Modal's gRPC API, but can reach `*.modal.run` over HTTPS. To run directly from your own
machine instead: `modal run seva/seva_modal.py --job seva/jobs/pilot_flower.zip --out result.zip`.

## Usage

```bash
python seva_client.py build ../examples/360_scan_purple_flower \
    --meta ../gaussian_splatting/results/purple_flower_meta.json --reverse \
    --rings up20:20:40 up40:40:40 up60:60:40 down25:-25:40 --holdout 8 --out jobs/full_flower.zip
SEVA_URL=https://<workspace>--seva-views-api.modal.run SEVA_API_KEY=... \
    python seva_client.py run jobs/full_flower.zip --out runs/purple_flower
```

A ring `name:elev:count` is `count` views evenly around the turntable at `elev` degrees above
(positive) or below the capture height. `--holdout N` adds views at the capture height through N
real frames that SEVA does not get, so its output can be scored against photographs.

## Results: purple flower (2026-12-21)

SEVA inputs: 32 of the 256 photos (every 8th, `--reverse`), cameras from the refined splat rig.
GPU: one A100 80 GB on Modal. Full job (168 views) 32 min, about $1.35; model load 20-40 s.

| | held-out score |
|---|---|
| Pilot 1, SEVA's two-pass `interp` (semi-dense default) | 19.6 dB vs photos: 6 of 8 views invent a different flower (only 2 anchors) |
| Pilot 2 / full run, single pass `gt-nearest`, T=44 (every chunk sees all 32 photos) | 29.3 dB vs photos |

Views: +20 deg looks faithful. +40 and +60 deg are smooth along each ring but invent the flower's
shape from above (petal count and outline drift), as expected for never-photographed regions.
SEVA's views. Rows 1-2: held-out photos and SEVA's views at the same cameras; then the
+20, +40, +60 and -25 deg rings:

![SEVA views of the purple flower](results/flower_seva_views.jpg)

Each ring as a turntable video, left to right +20, +40, +60, -25 deg:
[results/flower_seva_rings.mp4](results/flower_seva_rings.mp4)

Failure, first pilot (SEVA's default two-pass `interp` sampling). Rows 1-2 as above, row 3 the
+40 deg ring; six of the eight held-out views are a different flower:

![Failed pilot](results/failure_pilot1_interp.jpg)

Splats (7000 steps, half res, CPU; synthetic views on 30% of steps at weight 0.5):

| run | held-out photos | from above (+40/+60) |
|---|---|---|
| A photos only | 32.35 dB | spiky shards over the base, petal tops transparent |
| B photos + SEVA +20 ring (40 views) | 31.19 dB | best: fewer shards, petal interiors filled, flower shape kept |
| C photos + all SEVA rings (160 views) | 31.81 dB | cleanest base, but petals blurred into SEVA's averaged guesses |

Rows are camera elevation (0, +20, +40, +60, -25 deg); for each spin angle the tiles are A, B, C:

![Splats with and without SEVA views](results/flower_splat_compare.jpg)

Orbit videos, A | B | C, swinging +-50 deg in elevation:
[results/flower_splat_orbits.mp4](results/flower_splat_orbits.mp4).
Live previews: [experiments/](../experiments/README.md). The ~0.5-1 dB drop on
held-out photos is within the spread one would expect between two training runs but consistent
in both SEVA runs, so treat it as a small real cost at the capture height.

## Results: seedling (360tarama1, 2026-12-21)

This scan's exposure flickers by about +-10% frame to frame, so both the splat trainer and the
SEVA job builder divide out a per-frame gain first (`--normalize_exposure`); without it every
backdrop pixel looks like it moves and the silhouettes fail. Spin direction: `--reverse` (28.2
vs 27.2 dB in 1200-step test runs).

SEVA views: 29.5 dB against 8 held-out photos. With fewer occlusions than the flower the +20
and +40 deg rings look plausible; +60 deg is partly distorted.

![SEVA views of the seedling](results/seedling_seva_views.jpg)

Rings as video: [results/seedling_seva_rings.mp4](results/seedling_seva_rings.mp4).

| run | held-out photos | from above |
|---|---|---|
| A photos only | 30.91 dB | long needle-like spikes around the base from +20 deg up |
| B photos + SEVA +20/+40 rings (80 views) | 30.04 dB | spikes gone, leaves keep their shape up to +60 deg |
| C photos + all SEVA rings (160 views) | 30.05 dB | same as B, slightly softer |

Both SEVA runs leave a pale haze where SEVA's backdrop was learned as splats.

Artifact count: visible needle splats (opacity > 0.2, longest axis > 0.05 scene units and 8x the
middle axis) drop from 244 (photos only) to 161 (+20/+40) and 123 (all rings); for the flower
from 106 to 81 and 36. Photos only (left) vs all rings (right), from above:

![Seedling, photos only vs all SEVA rings](results/seedling_photos_vs_seva_side_by_side.jpg)

![Seedling splats with and without SEVA views](results/seedling_splat_compare.jpg)
