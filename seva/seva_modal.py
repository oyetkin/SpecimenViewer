"""Stable Virtual Camera (SEVA) novel-view generation on Modal serverless GPUs.

SEVA (Stability AI, https://github.com/Stability-AI/stable-virtual-camera) takes posed input
images and renders new views along camera paths we give it. We use it to synthesise views of
turntable scans from above and below the capture height, as extra training frames for the
Gaussian splats and the light field.

Nothing here runs between jobs: the GPU container starts per job, stays up 30 s after its last
job, then stops. Model weights are cached in a Modal Volume so a cold start does not download
them again.

One-time setup (from your own machine, where `pip install modal` and `modal token set` work):

    modal secret create huggingface HF_TOKEN=<hf token that accepted the SEVA terms>
    modal secret create seva-api SEVA_API_KEY=<any long random string>
    modal deploy seva/seva_modal.py

`modal deploy` prints the web URL (https://<workspace>--seva-views-api.modal.run). Jobs are then
sent over plain HTTPS with seva_client.py, which is how a cloud agent without gRPC access drives
it. You can also run a job directly from your machine without the web endpoint:

    modal run seva/seva_modal.py --job job.zip --out result.zip

Job format (a zip, built by seva_client.py):
    cameras.json  {"inputs": [{"file": "inputs/000.png", "c2w": 4x4, "K": 3x3}, ...],
                   "rings":  [{"name": "up40", "targets": [{"c2w": 4x4, "K": 3x3}, ...]}, ...],
                   "options": {...SEVA option overrides...}, "seed": 23}
    inputs/*.png
c2w is camera-to-world in OpenCV convention (x right, y down, z forward); K is in pixels of the
input image. The result zip holds <ring>/NNN.png for every target, plus log.json with timings.
"""
import io
import json
import os
import time
import zipfile

import modal

SEVA_COMMIT = "fe19948e9b7bea261ab2db780a59656131404a83"
GPU = os.environ.get("SEVA_GPU", "A100-80GB")
CACHE = "/cache"

app = modal.App("seva-views")
cache_vol = modal.Volume.from_name("seva-cache", create_if_missing=True)
# progress notes readable through the web endpoint (GET /status/{call_id}), so a client that
# cannot see Modal's logs still knows whether a job is loading, sampling or stuck
progress = modal.Dict.from_name("seva-progress", create_if_missing=True)


def note(key, msg):
    print(msg, flush=True)
    try:
        progress[key] = {"t": time.time(), "msg": msg}
    except Exception as e:                       # never fail a job over a progress note
        print("progress note failed:", e)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", index_url="https://download.pytorch.org/whl/cu124")
    .run_commands(
        "git clone https://github.com/Stability-AI/stable-virtual-camera /opt/seva",
        f"cd /opt/seva && git checkout {SEVA_COMMIT}",
        "cd /opt/seva && pip install -e .",
    )
    # Stability AI took stabilityai/stable-diffusion-2-1-base off Hugging Face; SEVA only needs
    # its VAE, which the sd2-community mirror carries unchanged
    .run_commands("sed -i 's#stabilityai/stable-diffusion-2-1-base#sd2-community/stable-diffusion-2-1-base#' "
                  "/opt/seva/seva/modules/autoencoder.py")
    # seva imports scipy and safetensors without declaring them
    .pip_install("scipy", "safetensors")
    # fail the build (not every container start) if an import is still missing
    .run_commands("cd /opt/seva && python -c 'import seva.eval, seva.sampling, seva.model, seva.geometry, "
                  "seva.modules.autoencoder, seva.modules.conditioner'")
    .env({"HF_HOME": f"{CACHE}/hf", "TORCH_HOME": f"{CACHE}/torch", "PYTHONUNBUFFERED": "1"})
)

web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")

# SEVA's recommended settings for the semi-dense regime (more than 9 input views):
# cfg 3, aspect ratio kept with the short side at 576, two-pass procedural sampling with
# "interp" chunking along the target path.
DEFAULT_OPTIONS = {
    "chunk_strategy": "interp",
    "video_save_fps": 30.0,
    "beta_linear_start": 5e-6,
    "log_snr_shift": 2.4,
    "guider_types": 1,
    "cfg": 3.0,
    "camera_scale": 2.0,
    "num_steps": 50,
    "cfg_min": 1.2,
    "encoding_t": 1,
    "decoding_t": 1,
    "L_short": 576,
    "save_input": False,
}


@app.cls(gpu=GPU, image=gpu_image, volumes={CACHE: cache_vol},
         secrets=[modal.Secret.from_name("huggingface")],
         timeout=2 * 60 * 60, scaledown_window=30, max_containers=4, retries=0,
         memory=32768, cpu=8.0)
class Seva:
    @modal.enter()
    def load(self):
        # A crash here makes Modal restart the container over and over while the call stays
        # pending, so catch it, record the traceback where /status can show it, and fail the
        # job instead.
        self.load_error = None
        try:
            self._load()
        except Exception:
            import traceback
            self.load_error = traceback.format_exc()
            note("container", "LOAD FAILED: " + self.load_error[-1500:])

    def _load(self):
        import sys
        sys.path.insert(0, "/opt/seva")
        t0 = time.time()
        note("container", "loading SEVA weights")
        import torch
        from seva.model import SGMWrapper
        from seva.modules.autoencoder import AutoEncoder
        from seva.modules.conditioner import CLIPConditioner
        from seva.sampling import DiscreteDenoiser
        from seva.utils import load_model
        dev = "cuda:0"
        note("container", f"imports done ({time.time() - t0:.0f} s); loading SEVA transformer")
        self.model = SGMWrapper(load_model(model_version=1.1, device="cpu", verbose=True).eval()).to(dev)
        note("container", f"transformer on GPU ({time.time() - t0:.0f} s); loading autoencoder")
        self.ae = AutoEncoder(chunk_size=1).to(dev)
        note("container", f"autoencoder on GPU ({time.time() - t0:.0f} s); loading CLIP")
        self.conditioner = CLIPConditioner().to(dev)
        self.denoiser = DiscreteDenoiser(num_idx=1000, device=dev)
        cache_vol.commit()
        self.load_seconds = time.time() - t0
        note("container", f"SEVA loaded in {self.load_seconds:.1f} s on {torch.cuda.get_device_name(0)}")

    @modal.method()
    def generate(self, job: bytes) -> bytes:
        if self.load_error:
            raise RuntimeError("SEVA failed to load:\n" + self.load_error)
        import glob
        import shutil
        import numpy as np
        import torch
        from seva.eval import infer_prior_stats, run_one_scene

        t_job = time.time()
        cid = modal.current_function_call_id()
        note(cid, "job started")
        work = "/tmp/job"
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        with zipfile.ZipFile(io.BytesIO(job)) as z:
            z.extractall(work)
        spec = json.load(open(os.path.join(work, "cameras.json")))
        inputs = spec["inputs"]
        in_paths = [os.path.join(work, i["file"]) for i in inputs]
        in_c2w = np.array([i["c2w"] for i in inputs], np.float32)
        in_K = np.array([i["K"] for i in inputs], np.float32)
        P = len(inputs)

        out = io.BytesIO()
        log = {"gpu": torch.cuda.get_device_name(0), "load_seconds": self.load_seconds, "rings": []}
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zout:
            for ring in spec["rings"]:
                t0 = time.time()
                tg_c2w = np.array([t["c2w"] for t in ring["targets"]], np.float32)
                tg_K = np.array([t["K"] for t in ring["targets"]], np.float32)
                N = len(tg_c2w)
                options = dict(DEFAULT_OPTIONS, **spec.get("options", {}), **ring.get("options", {}))
                # "T" (frames per forward) and "use_traj_prior" (two-pass sampling) ride along in
                # the options so a job can switch strategy without a redeploy
                T = options.pop("T", 21)
                two_pass = options.pop("use_traj_prior", True)
                vd = {"H": 576, "W": 576, "T": T, "C": 4, "f": 8, "options": options}
                if two_pass:
                    n_anchor = infer_prior_stats(vd["T"], P, num_total_frames=N, version_dict=vd)
                    sel = np.linspace(0, N - 1, n_anchor).round().astype(np.int64)
                else:
                    n_anchor, sel = 0, None
                c2ws = torch.tensor(np.concatenate([in_c2w, tg_c2w])[:, :3]).float()
                Ks = torch.tensor(np.concatenate([in_K, tg_K])).float()
                save = os.path.join(work, "out", ring["name"])
                note(cid, f"ring {ring['name']}: {N} targets, {n_anchor} anchors, T={vd['T']}, "
                          f"{options['chunk_strategy']}, sampling")
                gen = run_one_scene(
                    "img2trajvid", vd, model=self.model, ae=self.ae, conditioner=self.conditioner,
                    denoiser=self.denoiser,
                    image_cond={"img": in_paths + [None] * N, "input_indices": list(range(P)),
                                "prior_indices": np.linspace(P, P + N - 1, n_anchor).tolist()},
                    camera_cond={"c2w": c2ws.clone(), "K": Ks.clone(), "input_indices": list(range(P + N))},
                    save_path=save, use_traj_prior=two_pass,
                    traj_prior_Ks=torch.tensor(tg_K[sel]).float() if two_pass else None,
                    traj_prior_c2ws=torch.tensor(tg_c2w[sel][:, :3]).float() if two_pass else None,
                    seed=spec.get("seed", 23))
                for _ in gen:
                    pass
                imgs = sorted(glob.glob(os.path.join(save, "samples-rgb", "*.png")))
                if len(imgs) == P + N:          # some SEVA versions also write the inputs back
                    imgs = imgs[P:]
                for k, f in enumerate(imgs):
                    zout.write(f, f"{ring['name']}/{k:03d}.png")
                dt = time.time() - t0
                log["rings"].append({"name": ring["name"], "targets": N, "written": len(imgs),
                                     "anchors": int(n_anchor), "T": vd["T"], "W": vd["W"], "H": vd["H"],
                                     "seconds": round(dt, 1)})
                note(cid, f"ring {ring['name']}: {len(imgs)}/{N} views in {dt:.1f} s")
            log["job_seconds"] = round(time.time() - t_job, 1)
            zout.writestr("log.json", json.dumps(log, indent=1))
        return out.getvalue()


@app.function(image=web_image, secrets=[modal.Secret.from_name("seva-api")], timeout=300)
@modal.asgi_app()
def api():
    """HTTPS front door: POST /submit (zip body) -> {"call_id"}; GET /result/{id} -> zip or 202;
    GET /status/{id} -> latest progress note; POST /cancel/{id}. Every route needs the header Authorization: Bearer <SEVA_API_KEY>."""
    import hmac
    from fastapi import FastAPI, HTTPException, Request, Response

    web = FastAPI()
    key = os.environ["SEVA_API_KEY"]

    def check(req: Request):
        got = req.headers.get("authorization", "")
        if not hmac.compare_digest(got, f"Bearer {key}"):
            raise HTTPException(401, "bad key")

    @web.get("/health")
    def health(request: Request):
        check(request)
        return {"ok": True, "gpu": GPU}

    @web.post("/submit")
    async def submit(request: Request):
        check(request)
        body = await request.body()
        if len(body) > 200 * 1024 * 1024:
            raise HTTPException(413, "job too large")
        call = Seva().generate.spawn(body)
        return {"call_id": call.object_id}

    @web.get("/status/{call_id}")
    def status(call_id: str, request: Request):
        check(request)
        now = time.time()
        out = {}
        for k in (call_id, "container"):
            v = progress.get(k)
            if v:
                out[k] = {"msg": v["msg"], "seconds_ago": round(now - v["t"])}
        return out

    @web.get("/result/{call_id}")
    def result(call_id: str, request: Request):
        check(request)
        fc = modal.FunctionCall.from_id(call_id)
        try:
            # timeout=0 can report "not ready" even for a finished call, so wait a little
            data = fc.get(timeout=20)
        except (TimeoutError, modal.exception.TimeoutError):
            return Response(status_code=202, content=b"running")
        except Exception as e:                   # failed or cancelled: say why instead of hanging
            return Response(status_code=500, content=f"{type(e).__name__}: {e}".encode())
        return Response(content=data, media_type="application/zip")

    @web.post("/cancel/{call_id}")
    def cancel(call_id: str, request: Request):
        check(request)
        modal.FunctionCall.from_id(call_id).cancel()
        return {"cancelled": call_id}

    return web


@app.local_entrypoint()
def main(job: str, out: str = "result.zip"):
    data = Seva().generate.remote(open(job, "rb").read())
    open(out, "wb").write(data)
    print(f"wrote {out}")
