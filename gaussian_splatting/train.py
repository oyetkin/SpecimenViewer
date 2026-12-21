"""Train a Gaussian splat of a turntable specimen scan.

    python train.py ../examples/360_scan_purple_flower -out runs/purple_flower
    python train.py ../examples/360_scan_led -out runs/led --iters 8000

Runs on CPU (slow but works) or CUDA if available. See README.md.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from splat_core import Gaussians, project, rasterize, rasterize_cpu, ssim, save_ply
import turntable as tt


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="folder of Frame####.png from one 360 degree sweep")
    p.add_argument("-out", default=None, help="output folder (default runs/<folder name>)")
    p.add_argument("--iters", type=int, default=7000)
    p.add_argument("--scale", type=float, default=0.5, help="training resolution relative to the frames")
    p.add_argument("--reverse", action="store_true", help="frames turn the other way")
    p.add_argument("--per_turn", type=float, default=None, help="frames per 360 degrees (default: detect)")
    p.add_argument("--fov", type=float, default=11.0, help="vertical field of view guess, degrees")
    p.add_argument("--holdout", type=int, default=8, help="every Nth frame is kept out for testing (0 = none)")
    p.add_argument("--init_points", type=int, default=30000)
    p.add_argument("--max_gaussians", type=int, default=120000)
    p.add_argument("--sh", type=int, default=3, help="spherical harmonics degree (view-dependent colour)")
    p.add_argument("--grad_thresh", type=float, default=None, help="densify threshold (default scales with resolution)")
    p.add_argument("--normalize_exposure", action="store_true", help="divide out per-frame brightness flicker")
    p.add_argument("--no_sharpness", action="store_true", help="do not weight the loss by focus")
    p.add_argument("--no_rig_refine", action="store_true", help="keep the turntable rig parameters fixed")
    p.add_argument("--axis_x", type=float, default=None, help="axis position as a fraction of width (default: detect)")
    p.add_argument("--tilt", type=float, default=None, help="axis tilt in degrees (default: detect)")
    p.add_argument("--bg_alpha_weight", type=float, default=0.3, help="penalty for splats covering surely-backdrop pixels")
    p.add_argument("--prune_hull", type=float, default=0.8, help="prune splats inside the silhouettes in fewer than this fraction of views (0 = off)")
    p.add_argument("--extra_views", default=None, help="SEVA run folder (seva/runs/...) with synthetic views to train on as well")
    p.add_argument("--extra_rings", nargs="*", default=None, help="ring names to use (default: all but holdout)")
    p.add_argument("--extra_prob", type=float, default=0.3, help="fraction of steps that use a synthetic view")
    p.add_argument("--extra_weight", type=float, default=0.5, help="loss weight of synthetic views relative to photos")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=250)
    return p.parse_args()


def adam_reindex(opt, params, idx, extra):
    """Replace each Gaussian parameter by p[idx] concatenated with extra[name], carrying Adam
    moments along (zeros for the new rows)."""
    out = {}
    for name, p in params.items():
        new = torch.cat([p.data[idx], extra[name]], 0) if extra is not None else p.data[idx]
        st = opt.state.pop(p, None)
        newp = torch.nn.Parameter(new)
        for g in opt.param_groups:
            if g["params"][0] is p:
                g["params"][0] = newp
        if st:
            for key in ("exp_avg", "exp_avg_sq"):
                v = st[key][idx]
                if extra is not None:
                    v = torch.cat([v, torch.zeros_like(extra[name])], 0)
                st[key] = v
            opt.state[newp] = st
        out[name] = newp
    return out


def pick_rasterizer():
    try:
        from splat_core import _ext
        _ext()
        return rasterize_cpu
    except Exception as e:                       # no compiler: fall back to the pure PyTorch path
        print("compiled rasterizer unavailable, using the (much slower) PyTorch one:", e)
        return rasterize


def main():
    global RASTER
    a = parse()
    RASTER = pick_rasterizer()
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = a.out or os.path.join("runs", os.path.basename(os.path.normpath(a.folder)))
    os.makedirs(out, exist_ok=True)

    frames, files = tt.load_frames(a.folder, a.scale, a.reverse)
    N, H, W, _ = frames.shape
    print(f"{N} frames at {W}x{H}")
    if a.normalize_exposure:
        frames, _ = tt.normalize_exposure(frames)
    per_turn = a.per_turn or tt.frames_per_turn(frames)
    aperture, bg0, sil = tt.estimate_background(frames)
    ax_px, tilt = tt.estimate_axis(sil, per_turn)
    if a.axis_x is not None:
        ax_px = a.axis_x * W
    if a.tilt is not None:
        tilt = a.tilt
    Image.fromarray((bg0 * 255).astype(np.uint8)).save(os.path.join(out, "background_estimate.png"))

    rig = tt.TurntableRig(H, W, N, per_turn, a.fov, ax_px, tilt)
    sil_d = tt.dilate_silhouettes(sil, max(3, round(W / 30)))
    cand = tt.init_points(a.init_points * 8, rig, seed=a.seed)
    hull = tt.carve(cand, rig, sil_d, aperture, views=range(0, N, 4))
    pts = cand[hull][:a.init_points]
    print(f"visual hull keeps {int(hull.sum())} of {len(cand)} candidate points; starting with {len(pts)}")
    cols = torch.rand(pts.shape[0], 3) * 0.3 + 0.35
    spacing = (math.pi * 0.8 ** 2 * 2.3 / a.init_points) ** (1 / 3)
    g = Gaussians(pts, cols, sh_degree=a.sh, init_scale=0.7 * spacing, init_opacity=0.1)

    frames_t = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()            # uint8 [N,3,H,W]
    ap_t = torch.from_numpy(aperture.astype(np.float32))
    bg0_t = torch.from_numpy(bg0.astype(np.float32)).permute(2, 0, 1).contiguous()
    outside_t = torch.from_numpy(~sil_d & aperture[None])           # surely backdrop in that frame
    sharp = None if a.no_sharpness else torch.from_numpy(tt.sharpness_weights(frames))
    gh, gw = max(4, H // 10), max(4, W // 10)
    bg_global = torch.nn.Parameter(torch.zeros(1, 3, gh, gw))
    bg_frame = torch.nn.Parameter(torch.zeros(N, 3, 6, 5))

    # ---- synthetic views (SEVA) at other camera elevations: a picture, a spin angle and an
    # elevation offset each. Their camera follows the refined rig like the photos do. The
    # backdrop in them is SEVA's guess, so each gets its own low-res background residual and no
    # backdrop-alpha penalty; the dark aperture is masked per view because SEVA redraws it.
    ex_imgs = ex_theta = ex_elev = ex_mask = bg_extra = None
    if a.extra_views:
        spec = json.load(open(os.path.join(a.extra_views, "cameras.json")))
        if spec.get("source", {}).get("reverse", a.reverse) != a.reverse:
            raise SystemExit("--reverse does not match the SEVA job's frame order")
        ims, ths, els = [], [], []
        for ring in spec["rings"]:
            if ring["name"] == "holdout" or (a.extra_rings and ring["name"] not in a.extra_rings):
                continue
            fs = sorted(f for f in os.listdir(os.path.join(a.extra_views, ring["name"])) if f.endswith(".png"))
            for f, th in zip(fs, ring["thetas"]):
                im = Image.open(os.path.join(a.extra_views, ring["name"], f)).convert("RGB").resize((W, H), Image.BOX)
                ims.append(np.asarray(im))
                ths.append(th)
                els.append(math.radians(ring["elev"]))
        ex_np = np.stack(ims)
        ex_imgs = torch.from_numpy(ex_np).permute(0, 3, 1, 2).contiguous()
        ex_theta, ex_elev = torch.tensor(ths), torch.tensor(els)
        import cv2
        ex_mask = torch.from_numpy(np.stack([cv2.erode((m.mean(2) > 25).astype(np.uint8), np.ones((7, 7), np.uint8))
                                             for m in ex_np]).astype(np.float32))
        bg_extra = torch.nn.Parameter(torch.zeros(len(ims), 3, 12, 9))
        print(f"{len(ims)} synthetic views from {a.extra_views}, used on {a.extra_prob:.0%} of steps at weight {a.extra_weight}")

    test_ids = list(range(a.holdout // 2, N, a.holdout)) if a.holdout else []
    train_ids = [i for i in range(N) if i not in set(test_ids)]

    names = ["means", "log_scales", "quats", "opacity_logit", "sh_dc", "sh_rest"]
    lr0_means = 1.6e-4 * 1.5
    lrs = {"means": lr0_means, "log_scales": 5e-3, "quats": 1e-3, "opacity_logit": 2.5e-2,
           "sh_dc": 2.5e-3, "sh_rest": 2.5e-3 / 20}
    groups = [{"params": [getattr(g, n)], "lr": lrs[n], "name": n} for n in names]
    groups += [{"params": [bg_global, bg_frame] + ([bg_extra] if bg_extra is not None else []), "lr": 5e-3, "name": "bg"}]
    if not a.no_rig_refine:
        groups += [{"params": [rig.axis_x, rig.tilt, rig.elev], "lr": 2e-4, "name": "rig"},
                   {"params": [rig.log_step], "lr": 2e-5, "name": "step"}]
    opt = torch.optim.Adam(groups, eps=1e-15)

    grad_thresh = a.grad_thresh or 3e-4 / W      # pixel-space version of the reference 2e-4 (NDC)
    grad_acc = torch.zeros(g.n)
    grad_cnt = torch.zeros(g.n)
    densify_from, densify_until, densify_every = 500, int(a.iters * 0.6), 100
    reset_every = 3000
    extent = 1.0
    log = []
    t0 = time.time()

    def background(k):
        bgl = F.interpolate(bg_global, size=(H, W), mode="bilinear", align_corners=False)[0]
        bgf = F.interpolate(bg_frame[k:k + 1], size=(H, W), mode="bilinear", align_corners=False)[0]
        return (bg0_t + bgl + bgf).clamp(0, 1)

    def render_frame(k):
        Wm, t, fx, fy, cx, cy, ctr = rig.view(rig.theta(torch.tensor(float(k))))
        m2d, conic, rad, z, rgb, op, valid = project(g, Wm, t, fx, fy, cx, cy, ctr)
        img, acc, _ = RASTER(m2d, conic, rad, z, rgb, op, valid, H, W, background(k))
        return img, acc, m2d, rad

    def render_extra(j):
        Wm, t, fx, fy, cx, cy, ctr = rig.view(ex_theta[j], ex_elev[j])
        m2d, conic, rad, z, rgb, op, valid = project(g, Wm, t, fx, fy, cx, cy, ctr)
        bgl = F.interpolate(bg_global, size=(H, W), mode="bilinear", align_corners=False)[0]
        bge = F.interpolate(bg_extra[j:j + 1], size=(H, W), mode="bilinear", align_corners=False)[0]
        img, acc, _ = RASTER(m2d, conic, rad, z, rgb, op, valid, H, W, (bg0_t + bgl + bge).clamp(0, 1))
        return img, acc, m2d, rad

    rng = np.random.default_rng(a.seed)
    order = []
    for it in range(1, a.iters + 1):
        frac = it / a.iters
        for grp in opt.param_groups:
            if grp["name"] == "means":
                grp["lr"] = lr0_means * (0.01 ** frac)
        if it % 1000 == 0 and g.active_sh < g.sh_degree:
            g.active_sh += 1
        if not order:
            order = list(rng.permutation(train_ids))
        synthetic = ex_imgs is not None and rng.random() < a.extra_prob
        if synthetic:
            j = int(rng.integers(len(ex_imgs)))
            img, acc, m2d, rad = render_extra(j)
            gt = ex_imgs[j].float() / 255.0
            w = ex_mask[j]
        else:
            k = int(order.pop())
            img, acc, m2d, rad = render_frame(k)
            gt = frames_t[k].float() / 255.0
            w = ap_t if sharp is None else ap_t * (0.4 + 1.2 * sharp[k].float())
        m2d.retain_grad()
        wsum = w.sum() * 3
        l1 = ((img - gt).abs() * w).sum() / wsum
        ssim_map = ssim(img.unsqueeze(0), gt.unsqueeze(0))[0]
        dssim = ((1 - ssim_map) * w).sum() / wsum
        if synthetic:
            reg = 1e-2 * (bg_global ** 2).mean() + 1e-1 * (bg_extra[j] ** 2).mean()
            bg_alpha = torch.zeros(())
            loss = a.extra_weight * (0.8 * l1 + 0.2 * dssim) + reg
        else:
            reg = 1e-2 * (bg_global ** 2).mean() + 1e-1 * (bg_frame[k] ** 2).mean()
            out_k = outside_t[k].float()
            bg_alpha = (acc * out_k).sum() / out_k.sum().clamp(min=1)   # no splats over the backdrop
            loss = 0.8 * l1 + 0.2 * dssim + reg + a.bg_alpha_weight * bg_alpha
        opt.zero_grad(set_to_none=True)
        loss.backward()

        with torch.no_grad():
            if it <= densify_until and m2d.grad is not None:
                gn = m2d.grad.norm(dim=-1)
                vis = rad > 0
                grad_acc[vis] += gn[vis]
                grad_cnt[vis] += 1
        opt.step()

        with torch.no_grad():
            if densify_from <= it <= densify_until and it % densify_every == 0:
                avg = grad_acc / grad_cnt.clamp(min=1)
                scales = torch.exp(g.log_scales).max(1).values
                op = torch.sigmoid(g.opacity_logit).squeeze(1)
                hi = avg >= grad_thresh
                room = a.max_gaussians - g.n
                if hi.sum() > max(room, 0):            # cap the count: keep only the strongest
                    keep = max(room, 0)
                    hi = torch.zeros_like(hi)
                    if keep:
                        hi[torch.topk(avg, keep).indices] = True
                big = scales > 0.01 * extent * 3
                clone = hi & ~big
                split = hi & big
                prune = (op < 0.005) | (scales > 0.25 * extent)
                if a.prune_hull > 0 and it % 500 == 0:  # drop splats that drifted out of the visual hull
                    prune |= ~tt.carve(g.means.data, rig, sil_d, aperture, views=range(it // 500 % 4, N, 8), min_frac=a.prune_hull)
                params = {n: getattr(g, n) for n in names}
                # split: two samples inside the parent, scaled down by 1.6
                si = split.nonzero().squeeze(1)
                std = torch.exp(g.log_scales[si]).repeat(2, 1)
                from splat_core import quat_to_rot
                R = quat_to_rot(g.quats[si]).repeat(2, 1, 1)
                samples = (R @ (torch.randn_like(std) * std).unsqueeze(-1)).squeeze(-1) + g.means[si].repeat(2, 1)
                extra = {}
                ci = clone.nonzero().squeeze(1)
                for n in names:
                    p = params[n].data
                    if n == "means":
                        extra[n] = torch.cat([p[ci], samples])
                    elif n == "log_scales":
                        extra[n] = torch.cat([p[ci], p[si].repeat(2, 1) - math.log(1.6)])
                    else:
                        extra[n] = torch.cat([p[ci], p[si].repeat(*([2] + [1] * (p.dim() - 1)))])
                keep_mask = ~(prune | split)
                kept = keep_mask.nonzero().squeeze(1)
                newp = adam_reindex(opt, params, kept, extra)
                for n in names:
                    setattr(g, n, newp[n])
                if it % 500 == 0:
                    q = torch.quantile(avg[grad_cnt > 0][:100000], torch.tensor([0.5, 0.9, 0.99])).tolist()
                    print(f"   densify: grad p50/p90/p99 {q[0]:.2e}/{q[1]:.2e}/{q[2]:.2e}  thresh {grad_thresh:.2e}  "
                          f"clone {len(ci)} split {len(si)} prune {int(prune.sum())}", flush=True)
                grad_acc = torch.zeros(g.n)
                grad_cnt = torch.zeros(g.n)
            if it % reset_every == 0 and it <= densify_until:
                g.opacity_logit.data.clamp_(max=math.log(0.01 / 0.99))

        if it % a.log_every == 0 or it == 1:
            el = time.time() - t0
            msg = (f"it {it:5d}  loss {loss.item():.4f} (l1 {l1.item():.4f} bg_alpha {bg_alpha.item():.3f})  gaussians {g.n:6d}  sh {g.active_sh}  "
                   f"elev {math.degrees(rig.elev.item()):+.2f}  tilt {math.degrees(rig.tilt.item()):+.2f}  "
                   f"per_turn {2 * math.pi / math.exp(rig.log_step.item()):.2f}  {el / it:.2f}s/it")
            print(msg, flush=True)
            log.append(msg)

    # ---- evaluate on held-out frames and save
    with torch.no_grad():
        psnrs = []
        os.makedirs(os.path.join(out, "test"), exist_ok=True)
        for j, k in enumerate(test_ids):
            img, acc, _, _ = render_frame(k)
            gt = frames_t[k].float() / 255.0
            mse = (((img - gt) ** 2) * ap_t).sum() / (ap_t.sum() * 3)
            psnrs.append(float(-10 * torch.log10(mse)))
            if j % 4 == 0:
                pair = torch.cat([gt, img.clamp(0, 1)], 2).permute(1, 2, 0).numpy()
                Image.fromarray((pair * 255).astype(np.uint8)).save(os.path.join(out, "test", f"frame{k + 1:04d}.png"))
        test_psnr = float(np.mean(psnrs)) if psnrs else None
        print(f"held-out PSNR (inside aperture): {test_psnr}")
        save_ply(g, os.path.join(out, "splat.ply"))
        torch.save({"gaussians": g.state_dict(), "sh_degree": g.sh_degree, "active_sh": g.active_sh,
                    "rig": rig.state_dict(), "rig_args": dict(H=H, W=W, n_frames=N, per_turn=per_turn, fov_deg=a.fov),
                    "bg0": bg0_t, "bg_global": bg_global.data, "aperture": ap_t, "scale": a.scale},
                   os.path.join(out, "model.pt"))
        meta = dict(folder=a.folder, frames=N, size=[W, H], iters=a.iters, gaussians=g.n,
                    per_turn_detected=per_turn, per_turn_refined=2 * math.pi / math.exp(rig.log_step.item()),
                    elev_deg=math.degrees(rig.elev.item()), tilt_deg=math.degrees(rig.tilt.item()),
                    axis_x=rig.axis_x.item(), test_psnr=test_psnr, seconds=time.time() - t0,
                    sharpness_weighting=not a.no_sharpness, reverse=a.reverse, holdout=a.holdout,
                    normalize_exposure=a.normalize_exposure,
                    extra_views=a.extra_views, extra_count=0 if ex_imgs is None else len(ex_imgs),
                    extra_prob=a.extra_prob if ex_imgs is not None else 0, extra_weight=a.extra_weight)
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
        open(os.path.join(out, "train_log.txt"), "w").write("\n".join(log) + "\n")
        print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
