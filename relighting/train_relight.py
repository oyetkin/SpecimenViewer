"""Train a relightable Gaussian splat of a turntable scan: the lighting is estimated and taken out.

    python train_relight.py ../examples/360tarama1 -out runs/seedling_relight --reverse \\
        --normalize_exposure --rig ../gaussian_splatting/results/seedling_meta.json

Writes model.pt, splat_unlit.ply (albedo only, outline not trimmed), meta.json and held-out images.
render_relight.py then makes the pictures, the web viewer's data and the trimmed splat.
See README.md.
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

from relight_core import (HALF, VOX, CameraLight, RelightGaussians, _blur3, _sample, hull_masks, hull_normals,
                          shade, solid_hull, to_srgb, visibility, voxel_centres)
import turntable as tt                                          # from ../gaussian_splatting
from splat_core import C0, project, quat_to_rot, save_ply, ssim
from train import adam_reindex, pick_rasterizer


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("-out", required=True)
    p.add_argument("--rig", required=True, help="meta.json of an earlier splat run of the same scan (rig start values)")
    p.add_argument("--iters", type=int, default=7000)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--normalize_exposure", action="store_true")
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--init_points", type=int, default=25000)
    p.add_argument("--max_gaussians", type=int, default=60000)
    p.add_argument("--resid_from", type=float, default=0.6, help="fraction of training after which leftovers are fitted")
    p.add_argument("--resid_weight", type=float, default=5.0)
    p.add_argument("--no_light", action="store_true", help="control run: constant colour per splat, no lighting model")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=250)
    return p.parse_args()


def export_unlit(g, path, gain=1.0):
    """Standard .ply whose colour is the albedo only: no light, no shadow, no highlight."""
    with torch.no_grad():
        g.sh_dc.data = ((to_srgb(g.albedo() * gain).clamp(0, 1) - 0.5) / C0).unsqueeze(1)
        save_ply(g, path)


def main():
    a = parse()
    raster = pick_rasterizer()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    frames, _ = tt.load_frames(a.folder, a.scale, a.reverse)
    N, H, W, _ = frames.shape
    if a.normalize_exposure:
        frames, _ = tt.normalize_exposure(frames)
    aperture, _, sil = tt.estimate_background(frames)
    m = json.load(open(a.rig))
    rig = tt.TurntableRig(H, W, N, m["per_turn_refined"], 11.0, None, m["tilt_deg"])
    rig.axis_x.data.fill_(m["axis_x"])
    rig.elev.data.fill_(math.radians(m["elev_deg"]))

    solid, sil, plate, _ = solid_hull(frames, rig, sil, aperture)
    solid_blur = _blur3(solid, 2.5)
    near_hull = (F.max_pool3d(solid[None, None], 7, 1, 3)[0, 0])       # hull grown by 3 voxels
    masks = hull_masks(solid, rig, N, 6)
    P = voxel_centres()[solid.view(-1) > 0.5]
    cell = 2 * HALF / VOX
    rim = _sample(solid_blur, P) < 0.75                                # start near the surface
    P = P[rim]
    pts = P[torch.randint(len(P), (a.init_points,))] + (torch.rand(a.init_points, 3) - 0.5) * cell
    print(f"hull: {int(solid.sum())} voxels, {len(P)} near the surface", flush=True)

    light = CameraLight()
    dirs = light.dirs
    g = RelightGaussians(pts, torch.full((len(pts), 3), 0.45))
    g.log_scales.data.fill_(math.log(0.02))

    def refresh(rows=None, reset_normals=False):
        """Prior normals and visibility of the given splats (all if None)."""
        rows = slice(None) if rows is None else rows
        n = hull_normals(solid_blur, g.means.data[rows], g.normal.data[rows])
        g.prior_n[rows] = n
        if reset_normals:
            g.normal.data[rows] = n
        g.vis[rows] = visibility(solid, solid_blur, g.means.data[rows], n, dirs)

    refresh(reset_normals=True)
    frames_t = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
    ap_t = torch.from_numpy(aperture.astype(np.float32))
    bg0 = torch.from_numpy(plate.astype(np.float32)).permute(2, 0, 1).contiguous()
    outside = torch.from_numpy(~masks & aperture[None])
    sharp = torch.from_numpy(tt.sharpness_weights(frames))
    bg_global = torch.nn.Parameter(torch.zeros(1, 3, H // 10, W // 10))
    bg_frame = torch.nn.Parameter(torch.zeros(N, 3, 12, 9))            # the backdrop shadow moves

    test_ids = list(range(a.holdout // 2, N, a.holdout))
    train_ids = [i for i in range(N) if i not in set(test_ids)]
    names = g.NAMES
    lrs = dict(means=2.4e-4, log_scales=5e-3, quats=1e-3, opacity_logit=2.5e-2, albedo_logit=1.5e-2,
               spec_logit=1.5e-2, trans_logit=1e-2, normal=3e-3, resid=1e-3)
    groups = [{"params": [getattr(g, n)], "lr": lrs[n], "name": n} for n in names]
    groups += [{"params": [bg_global, bg_frame], "lr": 5e-3, "name": "bg"},
               {"params": [rig.axis_x, rig.tilt, rig.elev], "lr": 1e-4, "name": "rig"},
               {"params": [rig.log_step], "lr": 1e-5, "name": "step"},
               {"params": [light.log_l, light.log_gloss], "lr": 1e-2, "name": "light"}]
    opt = torch.optim.Adam(groups, eps=1e-15)

    def background(k):
        up = lambda x: F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)[0]
        return (bg0 + up(bg_global) + up(bg_frame[k:k + 1])).clamp(0, 1)

    def render(k, resid, spec=True, unlit=False):
        Wm, t, fx, fy, cx, cy, ctr = rig.view(rig.theta(torch.tensor(float(k))))
        m2d, conic, rad, z, _, op, valid = project(g, Wm, t, fx, fy, cx, cy, ctr)
        if unlit or a.no_light:
            lin = g.albedo()
        else:
            lin = shade(g, light.in_object_frame(Wm), dirs, ctr.detach(), light.log_gloss.exp().clamp(4, 60), spec, resid)
        img, acc, _ = raster(m2d, conic, rad, z, to_srgb(lin), op, valid, H, W, background(k))
        return img, acc, m2d, rad

    grad_acc, grad_cnt = torch.zeros(g.n), torch.zeros(g.n)
    d_from, d_until, d_every = 400, int(a.iters * 0.55), 200
    rng, order, log, t0 = np.random.default_rng(a.seed), [], [], time.time()
    for it in range(1, a.iters + 1):
        frac = it / a.iters
        resid = frac > a.resid_from and not a.no_light
        for grp in opt.param_groups:
            if grp["name"] == "means":
                grp["lr"] = lrs["means"] * 0.01 ** frac
            elif grp["name"] in ("albedo_logit", "spec_logit", "trans_logit", "normal", "light") and frac > 0.5:
                base = lrs.get(grp["name"], 1e-2)
                grp["lr"] = base * 0.1 ** (2 * (frac - 0.5)) * (0.2 if resid else 1)
        if not order:
            order = list(rng.permutation(train_ids))
        k = int(order.pop())
        img, acc, m2d, rad = render(k, resid)
        m2d.retain_grad()
        gt = frames_t[k].float() / 255
        w = ap_t * (0.4 + 1.2 * sharp[k].float())
        l1 = ((img - gt).abs() * w).sum() / (3 * w.sum())
        dssim = ((1 - ssim(img[None], gt[None])[0]) * w).sum() / (3 * w.sum())
        ok = outside[k].float()
        bg_alpha = (acc * ok).sum() / ok.sum().clamp(min=1)
        smooth, white = light.regularizer()
        s = g.log_scales
        needle = F.relu(s.max(1).values - s.median(1).values - math.log(5.0)).mean()
        nrm = (1 - (F.normalize(g.normal, dim=-1) * g.prior_n).sum(-1)).mean()
        loss = (0.8 * l1 + 0.2 * dssim + 0.3 * bg_alpha + 0.01 * needle + 0.05 * nrm + 0.02 * smooth + 0.05 * white
                + 1e-2 * (bg_global ** 2).mean() + 1e-1 * (bg_frame[k] ** 2).mean()
                + 2e-3 * torch.sigmoid(g.spec_logit).mean())
        if resid:
            loss = loss + a.resid_weight * (g.resid ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            if it <= d_until:
                vis = rad > 0
                grad_acc[vis] += m2d.grad.norm(dim=-1)[vis]
                grad_cnt[vis] += 1
        opt.step()

        with torch.no_grad():
            if d_from <= it <= d_until and it % d_every == 0:
                avg = grad_acc / grad_cnt.clamp(min=1)
                scales = torch.exp(g.log_scales).max(1).values
                op = torch.sigmoid(g.opacity_logit).squeeze(1)
                prune = (op < 0.01) | (scales > 0.12) | (_sample(near_hull, g.means.data, "nearest") < 0.5)
                hi = (avg >= 3e-4 / W) & ~prune
                room = max(a.max_gaussians - g.n, 0)
                if hi.sum() > room:
                    keep = torch.zeros_like(hi)
                    if room:
                        keep[torch.topk(avg * hi, room).indices] = True
                    hi &= keep
                big = scales > 0.025
                ci, si = (hi & ~big).nonzero().squeeze(1), (hi & big).nonzero().squeeze(1)
                std = torch.exp(g.log_scales[si]).repeat(2, 1)
                R = quat_to_rot(g.quats[si]).repeat(2, 1, 1)
                samples = (R @ (torch.randn_like(std) * std).unsqueeze(-1)).squeeze(-1) + g.means[si].repeat(2, 1)
                extra = {}
                for n in names:
                    d = getattr(g, n).data
                    two = d[si].repeat(*([2] + [1] * (d.dim() - 1)))
                    extra[n] = torch.cat([d[ci], samples if n == "means" else two - math.log(1.6) if n == "log_scales" else two])
                kept = (~prune & ~(hi & big)).nonzero().squeeze(1)
                n_new = len(extra["means"])
                for n, v in adam_reindex(opt, {n: getattr(g, n) for n in names}, kept, extra).items():
                    setattr(g, n, v)
                g.vis = torch.cat([g.vis[kept], torch.ones(n_new, len(dirs))])
                g.prior_n = torch.cat([g.prior_n[kept], g.normal.data[len(kept):]])
                g.sh_dc = torch.nn.Parameter(torch.zeros(g.n, 1, 3))
                g.sh_rest = torch.nn.Parameter(torch.zeros(g.n, 0, 3))
                refresh(None if it % 1000 == 0 else torch.arange(len(kept), g.n))
                grad_acc, grad_cnt = torch.zeros(g.n), torch.zeros(g.n)
            if it == d_until + 1:
                refresh()

        if it % a.log_every == 0 or it == 1:
            log.append(f"it {it:5d}  loss {loss.item():.4f} l1 {l1.item():.4f}  splats {g.n}  gloss {light.log_gloss.exp().item():.1f}  "
                       f"albedo {g.albedo().mean(0).detach().numpy().round(3)}  {(time.time() - t0) / it:.2f}s/it")
            print(log[-1], flush=True)

    with torch.no_grad():
        os.makedirs(os.path.join(a.out, "test"), exist_ok=True)
        score = {"full": [], "light_only": [], "unlit": []}
        on = torch.from_numpy(masks) & torch.from_numpy(aperture)
        spec_score = {k: [] for k in score}                              # inside the specimen only
        for j, k in enumerate(test_ids):
            gt = frames_t[k].float() / 255
            ims = {"full": render(k, not a.no_light)[0], "light_only": render(k, False)[0],
                   "unlit": render(k, False, unlit=True)[0]}
            for n, im in ims.items():
                e = (im - gt) ** 2
                score[n].append(float(-10 * torch.log10((e * ap_t).sum() / (3 * ap_t.sum()))))
                spec_score[n].append(float(-10 * torch.log10((e * on[k]).sum() / (3 * on[k].sum()))))
            if j % 4 == 0:
                row = torch.cat([gt, ims["full"], ims["light_only"], ims["unlit"]], 2).clamp(0, 1)
                Image.fromarray((row.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(
                    os.path.join(a.out, "test", f"frame{k + 1:04d}.png"))
        meta = dict(folder=a.folder, frames=N, size=[W, H], iters=a.iters, gaussians=g.n, reverse=a.reverse,
                    per_turn_refined=2 * math.pi / math.exp(rig.log_step.item()), elev_deg=math.degrees(rig.elev.item()),
                    tilt_deg=math.degrees(rig.tilt.item()), axis_x=rig.axis_x.item(), no_light=a.no_light,
                    gloss=light.log_gloss.exp().clamp(4, 60).item(), seconds=time.time() - t0,
                    test_psnr=float(np.mean(score["full"])),
                    test_psnr_light_only=float(np.mean(score["light_only"])),
                    test_psnr_on_specimen={n: float(np.mean(v)) for n, v in spec_score.items()},
                    resid_rms=float(g.resid.pow(2).mean().sqrt()))
        json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
        torch.save(dict(gaussians={n: getattr(g, n).data for n in names}, vis=g.vis, prior_n=g.prior_n,
                        light=light.state_dict(), rig=rig.state_dict(),
                        rig_args=dict(H=H, W=W, n_frames=N, per_turn=m["per_turn_refined"], fov_deg=11.0),
                        bg0=bg0, bg_global=bg_global.data, solid=solid, aperture=ap_t), os.path.join(a.out, "model.pt"))
        export_unlit(g, os.path.join(a.out, "splat_unlit.ply"))
        open(os.path.join(a.out, "train_log.txt"), "w").write("\n".join(log) + "\n")
        print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
