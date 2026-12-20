"""Reconstruct a turntable scan as a signed distance field and export a watertight mesh.

    python train_sdf.py ../examples/360_scan_purple_flower -out runs/purple_flower --reverse
    python render_sdf.py runs/purple_flower

Fixed camera, specimen on a stepper turntable: frame k is the specimen turned by k * step.
Poses, backdrop plate and visual hull follow gaussian_splatting/ (see turntable.py); the surface
is a dense-grid SDF rendered NeuS-style (sdf_core.py), so it runs on a CPU.
Outputs: model.pt, mesh.ply / mesh.glb (vertex colours, y up), meta.json, test/ (photo | render).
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

import sdf_core as sc
import turntable as tt


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("-out", default=None)
    p.add_argument("--reverse", action="store_true", help="frames turn the other way")
    p.add_argument("--scale", type=float, default=1.0, help="image scale used for training")
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--rays", type=int, default=3072, help="rays per step")
    p.add_argument("--samples", type=int, default=256, help="samples per ray")
    p.add_argument("--res", type=int, nargs="+", default=[96, 144, 192], help="SDF grid sizes (longest side), coarse to fine")
    p.add_argument("--per_turn", type=float, default=None)
    p.add_argument("--fov", type=float, default=11.0)
    p.add_argument("--axis_x", type=float, default=None, help="axis position as a fraction of width (default: detect)")
    p.add_argument("--tilt", type=float, default=None, help="axis tilt in degrees (default: detect)")
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--eikonal", type=float, default=0.1)
    p.add_argument("--smooth", type=float, default=0.02, help="Laplacian smoothness on the SDF near the surface")
    p.add_argument("--reg_points", type=int, default=32768, help="points per step for eikonal / smoothness")
    p.add_argument("--bg_alpha_weight", type=float, default=0.5)
    p.add_argument("--no_rig_refine", action="store_true")
    p.add_argument("--no_sharpness", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=200)
    return p.parse_args()


def grid_shape(longest, bmin, bmax):
    ext = (bmax - bmin)
    vox = ext.max() / (longest - 1)
    X, Y, Z = [int(round(e / vox)) + 1 for e in ext]
    return Z, Y, X


def grid_points(shape, bmin, bmax):
    Z, Y, X = shape
    zs, ys, xs = [torch.linspace(float(bmin[i]), float(bmax[i]), n) for i, n in zip((2, 1, 0), (Z, Y, X))]
    gz, gy, gx = torch.meshgrid(zs, ys, xs, indexing="ij")
    return torch.stack([gx, gy, gz], -1)


def hull_grid(rig, sil, aperture, shape, bmin, bmax, views):
    pts = grid_points(shape, bmin, bmax).reshape(-1, 3)
    keep = torch.zeros(len(pts), dtype=torch.bool)
    for i in range(0, len(pts), 400000):
        keep[i:i + 400000] = tt.carve(pts[i:i + 400000], rig, sil, aperture, views=views, min_frac=0.95)
    return keep.view(shape).numpy()


def sdf_from_mask(mask, vox):
    from scipy.ndimage import distance_transform_edt as edt
    samp = (float(vox[2]), float(vox[1]), float(vox[0]))
    return (edt(~mask, sampling=samp) - edt(mask, sampling=samp)).astype(np.float32)


def main():
    a = parse()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = a.out or os.path.join("runs", os.path.basename(os.path.normpath(a.folder)))
    os.makedirs(os.path.join(out, "test"), exist_ok=True)

    frames, files = tt.load_frames(a.folder, a.scale, a.reverse)
    N, H, W, _ = frames.shape
    print(f"{N} frames at {W}x{H}")
    per_turn = a.per_turn or tt.frames_per_turn(frames)
    aperture, _, sil_rough = tt.estimate_background(frames)
    plate = sc.backdrop_plate(frames, aperture, sil_rough)
    sil = sc.silhouettes(frames, plate, aperture)
    Image.fromarray((plate * 255).astype(np.uint8)).save(os.path.join(out, "background_plate.png"))
    if a.axis_x is None or a.tilt is None:
        import cv2
        f = 280 / W if W > 280 else 1.0
        small = np.stack([cv2.resize(s.astype(np.uint8), (round(W * f), round(H * f)), interpolation=cv2.INTER_AREA) for s in sil]) > 0
        ax_px, tilt = tt.estimate_axis(small, per_turn)
        ax_px /= f
    if a.axis_x is not None:
        ax_px = a.axis_x * W
    if a.tilt is not None:
        tilt = a.tilt
    rig = tt.TurntableRig(H, W, N, per_turn, a.fov, ax_px, tilt)

    test_ids = list(range(0, N, a.holdout)) if a.holdout else []
    train_ids = [k for k in range(N) if k not in set(test_ids)]

    # visual hull -> bounding box -> SDF initialisation
    sil_d = tt.dilate_silhouettes(sil, max(3, round(W / 100)))
    half_w = W / H + abs(float(rig.axis_x.detach()))
    bmin = np.array([-half_w, -1.02, -half_w], np.float32)
    bmax = -bmin
    shape0 = grid_shape(128, bmin, bmax)
    hull = hull_grid(rig, sil_d, aperture, shape0, bmin, bmax, range(0, N, 2))
    idx = np.argwhere(hull)
    gp = grid_points(shape0, bmin, bmax).numpy()
    lo = gp[tuple(idx.min(0))] - 0.06
    hi = gp[tuple(idx.max(0))] + 0.06
    bmin, bmax = np.maximum(lo, bmin).astype(np.float32), np.minimum(hi, bmax).astype(np.float32)
    print(f"visual hull: {hull.sum()} voxels, box {np.round(bmin, 3)} .. {np.round(bmax, 3)}")

    def hull_at(shape):
        h = hull_grid(rig, sil_d, aperture, shape, bmin, bmax, range(0, N, 2))
        vox = (bmax - bmin) / (np.array(shape[::-1]) - 1)
        return h, vox

    stage = 0
    shape = grid_shape(a.res[0], bmin, bmax)
    hull, vox = hull_at(shape)
    sdf0 = sdf_from_mask(hull, vox)
    model = sc.SDFGrid(sdf0, bmin, bmax)

    # outside the (dilated) hull the SDF is kept positive: no surface where silhouettes say empty
    def hull_guard(h, vox):
        from scipy.ndimage import binary_dilation
        hd = binary_dilation(h, iterations=2)
        return torch.from_numpy(~hd)[None, None], float(vox.min())
    guard, guard_v = hull_guard(hull, vox)

    frames_t = torch.from_numpy(frames)                                  # uint8 [N,H,W,3]
    plate_t = torch.from_numpy(plate)
    ap_np = aperture
    sharp = None if a.no_sharpness else torch.from_numpy(tt.sharpness_weights(frames))
    outside = torch.from_numpy(~sil_d & aperture[None])
    inside_ids = [np.flatnonzero((sil_d[k] & aperture).ravel()) for k in range(N)]
    ap_ids = np.flatnonzero(ap_np.ravel())
    gh, gw = max(4, H // 20), max(4, W // 20)
    bg_global = torch.nn.Parameter(torch.zeros(1, 3, gh, gw))
    bg_frame = torch.nn.Parameter(torch.zeros(N, 3))

    def make_opt():
        groups = [{"params": [model.sdf], "lr": 3e-3, "name": "sdf"},
                  {"params": [model.feat], "lr": 2e-2, "name": "feat"},
                  {"params": list(model.color.parameters()), "lr": 2e-3, "name": "mlp"},
                  {"params": [model.log_s], "lr": 5e-3, "name": "s"},
                  {"params": [bg_global, bg_frame], "lr": 3e-3, "name": "bg"}]
        if not a.no_rig_refine:
            groups.append({"params": list(rig.parameters()), "lr": 0.0, "name": "rig"})
        return torch.optim.Adam(groups, eps=1e-12)

    opt = make_opt()
    switch = [int(a.iters * f) for f in np.linspace(0, 0.6, len(a.res))][1:]

    def background_at(k, ys, xs):
        g = F.interpolate(bg_global, size=(H, W), mode="bilinear", align_corners=False)[0]
        return (plate_t[ys, xs] + g[:, ys, xs].T + bg_frame[k]).clamp(0, 1)

    def sample_rays(k, n):
        n_in = int(n * 0.8)
        ids = np.concatenate([rng.choice(inside_ids[k], n_in), rng.choice(ap_ids, n - n_in)])
        ys, xs = torch.from_numpy(ids // W), torch.from_numpy(ids % W)
        return ys, xs

    def spacing():
        ext = torch.from_numpy(bmax - bmin)
        return float(ext.norm()) / a.samples

    band_pts = None

    def band_points():
        sd = model.sdf.detach()[0, 0]
        idx = (sd.abs() < 4 * guard_v).nonzero().float()                # z,y,x
        v = torch.from_numpy(vox.astype(np.float32))
        return idx[:, [2, 1, 0]] * v + torch.from_numpy(bmin)

    log = []
    t0 = time.time()
    frames_per_step = 4
    order = []
    for it in range(1, a.iters + 1):
        if stage + 1 < len(a.res) and it == switch[stage]:
            stage += 1
            shape = grid_shape(a.res[stage], bmin, bmax)
            model.upsample(shape)
            hull, vox = hull_at(shape)
            guard, guard_v = hull_guard(hull, vox)
            opt = make_opt()
            band_pts = None
            print(f"  grid -> {tuple(shape)}")
        frac = it / a.iters
        for gpr in opt.param_groups:
            if gpr["name"] == "rig":
                gpr["lr"] = 2e-4 if it > 600 else 0.0
            if gpr["name"] in ("sdf", "feat", "mlp"):
                base = {"sdf": 3e-3, "feat": 2e-2, "mlp": 2e-3}[gpr["name"]]
                gpr["lr"] = base * (0.1 ** max(0.0, (frac - 0.6) / 0.4))

        rgb_l, gt_l, w_l, acc_l, out_l = [], [], [], [], []
        for _ in range(frames_per_step):
            if not order:
                order = list(rng.permutation(train_ids))
            k = int(order.pop())
            ys, xs = sample_rays(k, a.rays // frames_per_step)
            o, d = sc.camera_rays(rig, rig.theta(torch.tensor(float(k))), H, W, ys.float(), xs.float())
            rgb, acc, _, _ = model.render(o, d, a.samples, s_max=1.5 / spacing())
            rgb = rgb + (1 - acc[:, None]) * background_at(k, ys, xs)
            rgb_l.append(rgb)
            gt_l.append(frames_t[k, ys, xs].float() / 255.0)
            w_l.append(torch.ones(len(ys)) if sharp is None else 0.4 + 1.2 * sharp[k, ys, xs].float())
            acc_l.append(acc)
            out_l.append(outside[k, ys, xs].float())
        rgb, gt, w, acc, outm = map(torch.cat, (rgb_l, gt_l, w_l, acc_l, out_l))
        l1 = (((rgb - gt) ** 2 + 1e-6).sqrt().mean(1) * w).sum() / w.sum()
        bg_alpha = (acc * outm).sum() / outm.sum().clamp(min=1)

        # eikonal and smoothness at random points near the current surface
        if it == 1 or it % 50 == 0 or band_pts is None:
            band_pts = band_points()
        q = band_pts[torch.randint(len(band_pts), (a.reg_points,))]
        q = q + (torch.rand_like(q) - 0.5) * torch.from_numpy(vox.astype(np.float32))
        g, lap, _ = model.grad_at(q, with_lap=True)
        eik = ((g.norm(dim=-1) - 1) ** 2).mean()
        smooth = (lap ** 2).mean() * guard_v ** 2
        reg = 1e-2 * (bg_global ** 2).mean() + 1e-1 * (bg_frame ** 2).mean()
        sm_w = a.smooth * (1.0 - 0.8 * frac)
        loss = l1 + a.bg_alpha_weight * bg_alpha + a.eikonal * eik + sm_w * smooth + reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.sdf.data = torch.where(guard, model.sdf.data.clamp(min=guard_v), model.sdf.data)

        if it % a.log_every == 0 or it == 1:
            el = time.time() - t0
            psnr = -10 * math.log10(float(((rgb - gt) ** 2).mean()))
            msg = (f"it {it:5d}  l1 {l1.item():.4f}  psnr(batch) {psnr:5.2f}  bg_alpha {bg_alpha.item():.3f}  eik {eik.item():.3f}  "
                   f"s {model.log_s.exp().item():6.1f}  axis {float(rig.axis_x):+.4f} tilt {math.degrees(float(rig.tilt)):+.2f} "
                   f"elev {math.degrees(float(rig.elev)):+.2f} per_turn {2 * math.pi / float(rig.log_step.exp()):.2f}  {el / it:.2f}s/it")
            print(msg, flush=True)
            log.append(msg)
        if test_ids and it % 1000 == 0:
            with torch.no_grad():
                k = test_ids[len(test_ids) // 3]
                img = render_frame(model, rig, k, H, W, a.samples, None, stride=2,
                                   bg=lambda ys, xs, k=k: background_at(k, ys, xs))
                both = torch.cat([frames_t[k, ::2, ::2].float() / 255.0, img], 1)
                Image.fromarray((both.clamp(0, 1) * 255).byte().numpy()).save(os.path.join(out, f"progress_{it:05d}.jpg"))

    # held-out evaluation at half resolution
    model.eval()
    psnrs = []
    with torch.no_grad():
        grad = model.grad_grid()
        for k in test_ids:
            img = render_frame(model, rig, k, H, W, a.samples, grad, stride=2,
                               bg=lambda ys, xs, k=k: background_at(k, ys, xs))
            gt = frames_t[k, ::2, ::2].float() / 255.0
            m = torch.from_numpy(ap_np[::2, ::2])
            psnrs.append(-10 * math.log10(float(((img - gt) ** 2)[m].mean())))
            both = torch.cat([gt, img], 1)
            Image.fromarray((both.clamp(0, 1) * 255).byte().numpy()).save(os.path.join(out, "test", f"{k:04d}.jpg"), quality=92)
    if psnrs:
        print(f"held-out PSNR {np.mean(psnrs):.2f} dB over {len(psnrs)} frames")

    torch.save({"state": model.state_dict(), "rig": rig.state_dict(), "H": H, "W": W, "N": N, "per_turn": per_turn,
                "fov": a.fov, "bmin": bmin, "bmax": bmax, "bg_global": bg_global.data, "plate": plate_t,
                "samples": a.samples}, os.path.join(out, "model.pt"))
    meta = {"frames": N, "size": [W, H], "per_turn_detected": per_turn,
            "per_turn_refined": 2 * math.pi / float(rig.log_step.exp()),
            "axis_x": float(rig.axis_x), "tilt_deg": math.degrees(float(rig.tilt)), "elev_deg": math.degrees(float(rig.elev)),
            "grid": list(model.res), "heldout_psnr": float(np.mean(psnrs)) if psnrs else None,
            "minutes": (time.time() - t0) / 60, "args": vars(a), "log": log}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    import export_mesh
    export_mesh.export(model, out, elev=float(rig.elev.detach()))


def render_frame(model, rig, k=None, H=None, W=None, samples=256, grad=None, stride=1, bg=None,
                 theta=None, elev=None, dist=None, chunk=8192, normals=False):
    """Render a whole image (training camera k, or any spin theta / extra elevation / distance)."""
    ys, xs = torch.meshgrid(torch.arange(0, H, stride), torch.arange(0, W, stride), indexing="ij")
    ys, xs = ys.reshape(-1), xs.reshape(-1)
    th = rig.theta(torch.tensor(float(k))) if theta is None else torch.as_tensor(theta, dtype=torch.float32)
    el = None if elev is None else torch.as_tensor(elev, dtype=torch.float32)
    out = []
    for i in range(0, len(ys), chunk):
        y, x = ys[i:i + chunk], xs[i:i + chunk]
        o, d = sc.camera_rays(rig, th, H, W, y.float(), x.float(), elev=el, dist=dist)
        rgb, acc, depth, nrm = model.render(o, d, samples, grad=grad, jitter=False)
        if normals:
            rgb = nrm
        b = bg(y, x) if callable(bg) else (torch.as_tensor(bg, dtype=torch.float32) if bg is not None else torch.ones(3))
        out.append(rgb + (1 - acc[:, None]) * b)
    h, w = len(range(0, H, stride)), len(range(0, W, stride))
    return torch.cat(out).view(h, w, 3)


if __name__ == "__main__":
    main()
