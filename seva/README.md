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
