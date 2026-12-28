"""Turn a 360 degree turntable scan into a Blender model.

    ./reconstruct.sh 360image_composite.png output.blend            (Linux, WSL, macOS)
    reconstruct.bat  360image_composite.png output.blend            (Windows)

Or, inside the prepared Python environment:  python blender_model_creator.py scan.png output.blend
"""

# ---------------------------------------------------------------- settings you may want to change
CLAUDE_API_KEY = ""             # paste your key between the quotes, or set the environment variable CLAUDE_API_KEY
MAX_USD = 5.00                  # never spend more than this on one reconstruction
CLAUDE_MODEL = "claude-opus-5-6"
REVIEW_ROUNDS = 3               # how often Claude may compare the model with the photographs and correct it
# Do not publish this file with a key in it. Without a key you get one textured mesh instead of named parts.
# ---------------------------------------------------------------------------------------------

import argparse                                                 # noqa: E402
import json                                                     # noqa: E402
import os                                                       # noqa: E402
import subprocess                                               # noqa: E402
import sys                                                      # noqa: E402
import time                                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scan", help="one picture with all frames in a grid, or a folder of frames")
    p.add_argument("output", help="the .blend file to write")
    p.add_argument("--ply", nargs="?", const="", metavar="FILE", help="also write a coloured .ply mesh (default: next to the .blend)")
    p.add_argument("--grid", help="columns x rows of the composite, for example 16x16 (default: detected)")
    p.add_argument("--parts", help="use this part list (.json) instead of asking Claude")
    p.add_argument("--no_claude", action="store_true", help="one textured mesh, even if a key is set")
    p.add_argument("--export_request", metavar="FOLDER", help="write the pictures and the question for Claude, then stop")
    p.add_argument("--max_usd", type=float, default=MAX_USD)
    p.add_argument("--reviews", type=int, default=REVIEW_ROUNDS)
    p.add_argument("--quality", choices=("draft", "normal"), default="normal", help="draft: a quarter of the time")
    p.add_argument("--height_mm", type=float, help="real height of the specimen without its mount (default: Claude's estimate)")
    p.add_argument("--fov", type=float, default=11.0, help="vertical field of view of the camera in degrees")
    p.add_argument("--per_turn", type=float, help="frames in one full turn (default: detected)")
    p.add_argument("--flip_spin", action="store_true", help="the specimen turned the other way from what was detected")
    p.add_argument("--work", help="folder for intermediate files (default: OUTPUT_work)")
    return p.parse_args()


def blender(script, *args):
    """Blender steps run in their own process: bpy and PyTorch do not share threads well."""
    cmd = [sys.executable, "-u", os.path.join(HERE, "lib", script), *map(str, args)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as r:
        for line in r.stdout:
            if " | Saved:" not in line and not line.startswith("Info: "):       # Blender reports every render
                print(line, end="", flush=True)
    if r.returncode:
        raise SystemExit(f"{script} failed (exit code {r.returncode}); the messages above say why.")


def main():
    a = arguments()
    t0 = time.time()
    out = os.path.abspath(a.output)
    if not out.lower().endswith(".blend"):
        raise SystemExit("The output must be a .blend file.")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    work = os.path.abspath(a.work or os.path.splitext(out)[0] + "_work")
    os.makedirs(work, exist_ok=True)
    key = CLAUDE_API_KEY.strip() or os.environ.get("CLAUDE_API_KEY", "").strip() or os.environ.get("ANTHROPIC_API_KEY", "").strip()
    grid = tuple(int(v) for v in a.grid.lower().split("x")) if a.grid else None

    import numpy as np
    from PIL import Image
    from lib import ask_claude, scan

    def step(s):
        print(f"\n[{(time.time() - t0) / 60:4.1f} min] {s}", flush=True)

    step("Reading the scan")
    frames = scan.even_exposure(scan.load(a.scan, grid))
    lit, plate, sil = scan.backdrop(frames)
    step("Working out how it was taken")
    rig, frames, sil = scan.calibrate(frames, sil, lit, a.fov, a.per_turn)
    if a.flip_spin:
        rig, frames, sil = scan.calibrate(frames, sil, lit, a.fov, a.per_turn, flip=True)
    rig = scan.refine_with_tracks(rig, frames, sil)
    plate = scan.smooth_plate(plate, lit)
    import cv2
    plate = cv2.resize(plate, tuple(rig["size"]), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    eye = scan.eyepiece(frames)
    np.savez_compressed(os.path.join(work, "scan.npz"), frames=frames, sil=sil, lit=lit, plate=plate,
                        eye=np.ones(lit.shape, np.float32) if eye is None else eye, rig=json.dumps(rig))

    pictures, px, spacing = ask_claude.view_pictures(frames, rig)
    prompt = ask_claude.first_prompt(rig, pictures[0].size, spacing)
    if a.export_request:
        os.makedirs(a.export_request, exist_ok=True)
        for i, im in enumerate(pictures):
            im.save(os.path.join(a.export_request, f"view_{i + 1:02d}.jpg"), quality=92)
        with open(os.path.join(a.export_request, "question.txt"), "w", encoding="utf-8") as f:
            f.write(prompt + "\n\nAnswer with JSON only, in this schema:\n" + json.dumps(ask_claude.FIRST, indent=1))
        print(f"wrote the pictures and question.txt to {a.export_request}")
        return

    talk, spec = None, None
    if a.parts:
        spec = json.load(open(a.parts, encoding="utf-8"))
    elif key and not a.no_claude:
        step("Asking Claude what the parts are and where they sit")
        talk = ask_claude.Conversation(key, CLAUDE_MODEL, a.max_usd, work)
        try:
            spec = talk.find_parts(pictures, prompt)
        except (ask_claude.NoAnswer, ask_claude.OverBudget) as e:
            raise SystemExit(f"\nStopped: {e}.\nAdd --no_claude to build one textured mesh without Claude.")
    fit_file = os.path.join(work, "fit.npz")
    for f in ("fit.npz", "hull.npz", "textures.npz"):           # left over from an earlier run
        if os.path.exists(os.path.join(work, f)):
            os.remove(os.path.join(work, f))
    if spec and spec["parts"]:
        import torch
        torch.manual_seed(0)
        s = spec["specimen"]
        print(f"specimen: {s['title']}. {s['identification']} (certainty: {s['certainty']}). {len(spec['parts'])} parts")
        spec, model, fitter = place_and_review(a, spec, talk, pictures, px, rig, frames, sil, lit, plate, step, work)
        with open(os.path.join(work, "parts.json"), "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=1)
        step("Fitting the surfaces to the photographs")
        q = 0.3 if a.quality == "draft" else 1.0
        fitter.run(model, 2, int(1500 * q), 1)
        psnr = fitter.run(model, 1, int(700 * q), 2) if a.quality == "normal" else fitter.score(model, 1)
        print(f"  match on frames left out of the fit: {psnr:.1f} dB")
        fitter.save(model, fit_file, psnr)
        step("Copying fine detail from the photographs")
        from lib import textures
        textures.bake(work)
    else:
        print("\nNo part list" + ("" if key else " and no Claude API key") + ": building one textured mesh.")
        step("Carving the mesh from the outlines")
        from lib import hull
        hull.build(work)
        spec = {"specimen": dict(title="Specimen", identification="", certainty="low", evidence="", height_mm=0)}
    json.dump(dict(spec["specimen"], height_mm=a.height_mm or spec["specimen"]["height_mm"] or 10.0),
              open(os.path.join(work, "specimen.json"), "w"))
    step("Matching the lamps and building the Blender scene")
    ply = [] if a.ply is None else ["--ply", os.path.abspath(a.ply) if a.ply else os.path.splitext(out)[0] + ".ply"]
    blender("blender_scene.py", work, out, *ply)
    if talk:
        print(f"\nClaude cost at most ${talk.spent:.2f} of the ${a.max_usd:.2f} allowed.")
    print(f"\nDone in {(time.time() - t0) / 60:.0f} minutes: {out}")


def place_and_review(a, spec, talk, pictures, px, rig, frames, sil, lit, plate, step, work):
    """Coarse fit, then let Claude compare it with the photographs until it is content."""
    from lib import ask_claude, parts as P
    from lib.fit import Fitter, Model
    vf = ask_claude.view_frames(rig)
    step("Placing the parts and fitting them coarsely")
    rig = P.refine_rig(spec, rig, vf, px)
    fitter = Fitter(frames, sil, lit, plate, rig)
    parts, report = P.build(spec, rig, frames, sil, lit, vf, px)
    if not parts:
        raise SystemExit("None of the parts could be placed.")
    print("  marks agree to within: " + "; ".join(report))
    for i in range(max(0, a.reviews) + 1):
        model = Model(parts, rig["size"][1], 4)
        print(f"  match so far: {fitter.run(model, 4, 350 if i == 0 else 250, 0):.1f} dB")
        shots = fitter.review_pictures(model, [(v + 1, vf[v]) for v in range(0, 12, 2)])
        for v, im in enumerate(shots):
            im.save(os.path.join(work, f"review_{i}_view_{2 * v + 1:02d}.jpg"), quality=90)
        if not talk or i == a.reviews:
            break
        step(f"Claude compares the model with the photographs (round {i + 1} of at most {a.reviews})")
        try:
            r = talk.review(shots, ask_claude.REVIEW_PROMPT.format(report="triangulation: " + "; ".join(report), n=len(vf)), i + 1)
        except (ask_claude.NoAnswer, ask_claude.OverBudget) as e:
            print(f"  going on without another review: {e}")
            break
        print("  Claude: " + r["comments"])
        if r["good_enough"] or not (r["remove"] or r["parts"]):
            break
        spec, new = ask_claude.apply_review(spec, r)
        fresh, report = P.build(spec, fitter.rig.values(), frames, sil, lit, vf, px)
        old = model.as_parts(parts)
        parts = {n: (fresh[n] if n in new or n not in old else old[n]) for n in fresh}
    kept, gone = fitter.drop_unseen(model, parts)
    if gone:
        old = model.as_parts(parts)
        light = {n: v.detach().clone() for n, v in model.light.items()}
        model = Model({n: old[n] for n in kept}, rig["size"][1], 4)
        for n in model.light:
            model.light[n].data = light[n]
    return spec, model, fitter


if __name__ == "__main__":
    main()
