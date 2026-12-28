"""Bend the part surfaces until they match the photographs.

Every surface is covered with flat Gaussians that lie in it and is drawn with the rasterizer, so the
difference to a photograph pushes its control points into place. Colour = paint(part, side, u, v) *
light(normal towards the camera): the lamps stand still while the specimen turns, so the turntable
itself separates paint from light."""
import json
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import scan
from .raster import rasterize, ssim
from .surfaces import patch_basis

RIM = 0.12                      # share of a sheet's width and length that borrows its paint from further in
SHEETS = ("petal", "sepal", "leaf")


def T(x):
    return torch.from_numpy(np.ascontiguousarray(x)).float()


class Rig(torch.nn.Module):
    def __init__(self, rig):
        super().__init__()
        self.base = rig
        self.W, self.H = rig["size"]
        self.D = scan.distance(rig)
        p = lambda v: torch.nn.Parameter(torch.tensor(float(v)))
        self.axis_x, self.tilt, self.elev = p(rig["axis_x"]), p(math.radians(rig["tilt_deg"])), p(math.radians(rig["elev_deg"]))
        self.log_step = p(math.log(2 * math.pi / rig["per_turn"]))

    def view(self, k):
        c, s, o, z = torch.cos, torch.sin, torch.ones(()), torch.zeros(())
        a, e, t = self.tilt, self.elev, torch.exp(self.log_step) * k
        R = (torch.stack([c(a), -s(a), z, s(a), c(a), z, z, z, o]).view(3, 3)
             @ torch.stack([o, z, z, z, c(e), -s(e), z, s(e), c(e)]).view(3, 3)
             @ torch.stack([c(t), z, s(t), z, o, z, -s(t), z, c(t)]).view(3, 3))
        return R, torch.stack([self.axis_x, z, torch.tensor(float(self.D))])

    def values(self):
        return dict(self.base, axis_x=self.axis_x.item(), tilt_deg=math.degrees(self.tilt.item()),
                    elev_deg=math.degrees(self.elev.item()), per_turn=2 * math.pi / math.exp(self.log_step.item()))


class Model(torch.nn.Module):
    def __init__(self, parts, H, spacing):
        super().__init__()
        self.names, self.info, self.H = list(parts), {}, H
        P = torch.nn.ParameterDict
        self.cp, self.tex, self.light_part, self.light = P(), P(), P(), P()
        self.cp0, self.stiff, self.tiny = {}, {}, {}
        for n, p in parts.items():
            self.info[n] = dict(kind=p["kind"], shape=p["shape"], periodic=p["periodic"], hair=p["hair"], size=p["size"],
                                flip=p.get("flip", 0))
            self.cp[n] = torch.nn.Parameter(T(p["cp"]))
            self.cp0[n] = T(p["cp"])
            if min(p["size"]) * H / 2 < 26:                 # a few pixels wide: blur mixes its colour with what is behind
                self.tiny[n] = torch.logit(T(np.array(p["colour"]))).view(1, 3, 1, 1)
            self.stiff[n] = float(np.clip((0.55 / max(p["size"])) ** 2, 1, 20)) if n != "mount" else 1.0
            self.tex[n] = torch.nn.Parameter(T(p["tex"]) if "tex" in p else torch.zeros(2, 3, 12, 16)
                                             + torch.logit(T(np.array(p["colour"]))).view(1, 3, 1, 1))
            self.light_part[n] = torch.nn.Parameter(torch.zeros(9))
            self.light[p["kind"]] = torch.nn.Parameter(torch.zeros(9))
        self.outside = {n: T(np.array(p["outside"])) for n, p in parts.items()}
        self.set_spacing(spacing)

    def set_spacing(self, px):
        """One Gaussian about every px scan pixels."""
        self.B, self.res = {}, {}
        for n in self.names:
            nu, nv = self.cp[n].shape[:2]
            i = self.info[n]
            if n == "mount":
                mu, mv = int(150 / px**0.8), int(66 / px**0.8)
            else:
                mu, mv = (int(np.clip(s * self.H / 2 / px, 7, 120)) for s in i["size"])
            per = i["periodic"]
            us = np.arange(mu) / mu if per else (np.arange(mu) + 0.5) / mu
            self.B[n] = [T(a) for a in patch_basis(nu, nv, us, (np.arange(mv) + 0.5) / mv, per)]
            self.res[n] = (mu, mv)
            if not i["flip"]:
                with torch.no_grad():
                    p, pu, pv = self.surface(n)
                    nrm = torch.cross(pu, pv, dim=-1)
                    out = self.outside[n].expand_as(p) if n == "mount" or not per else p - p.mean(0, keepdim=True)
                    i["flip"] = -1.0 if (nrm * out).sum() < 0 else 1.0
            t = self.tex[n].data
            if t.shape[-2:] != (mu, mv):
                self.tex[n] = torch.nn.Parameter(F.interpolate(t, (mu, mv), mode="bilinear", align_corners=False))

    def surface(self, n):
        bu, du, su, bv, dv = self.B[n]
        c = torch.einsum("bj,ijk->ibk", bv, self.cp[n])
        cv_ = torch.einsum("bj,ijk->ibk", dv, self.cp[n])
        return (torch.einsum("abi,ibk->abk", bu, c), torch.einsum("abi,ibk->abk", du, c),
                torch.einsum("abi,ibk->abk", bu, cv_) + torch.einsum("abi,ibk->abk", su, c))

    def paint(self, n):
        """Paint map. The rim of a sheet copies the paint a little further in: otherwise a sheet that is
        too large hides its surplus by painting it in the colour of the backdrop."""
        t = self.tex[n]
        if self.info[n]["shape"] != "blade":
            return t
        mu, mv = t.shape[-2:]
        ru, rv = round(RIM * mu), round(RIM * mv)
        return t[:, :, torch.arange(mu).clamp(ru, mu - 1 - ru)][:, :, :, torch.arange(mv).clamp(max=mv - 1 - rv)]

    def shade(self, n, d):
        l = self.light[self.info[n]["kind"]] + self.light_part[n]
        x, y, z = d.unbind(1)
        return F.softplus(l[0] + l[1] * x + l[2] * y + l[3] * z + l[4] * x * y + l[5] * x * z + l[6] * y * z
                          + l[7] * (x * x - y * y) + l[8] * (3 * z * z - 1) + 0.5413)

    def render(self, rig, k, H, W, bg, flat=None):
        """flat: name -> colour, draws every part in one plain colour (for outlines)."""
        R, t = rig.view(float(k))
        f = H / 2 * rig.D
        X, C, cov = [], [], []
        for n in self.names:
            p, pu, pv = (q.reshape(-1, 3) for q in self.surface(n))
            mu, mv = self.res[n]
            nc = F.normalize(torch.cross(pu, pv, dim=-1), dim=-1, eps=1e-9) * self.info[n]["flip"] @ R.T
            x = p @ R.T + t
            outward = (nc * x).sum(1) < 0
            if flat is None:
                tex = torch.sigmoid(self.paint(n)).flatten(2)
                C.append(torch.where(outward[None], tex[0], tex[1]).T * self.shade(n, torch.where(outward[:, None], nc, -nc))[:, None])
            else:
                C.append(T(np.array(flat[n])).expand(len(p), 3))
            a, b = pu * (0.55 / mu), pv * (0.55 / mv)
            cov.append(a[:, :, None] * a[:, None] + b[:, :, None] * b[:, None] + 1e-7 * torch.eye(3))
            X.append(x)
        X, C = torch.cat(X), torch.cat(C)
        cov = R @ torch.cat(cov) @ R.T
        z = X[:, 2]
        o = torch.zeros_like(z)
        J = torch.stack([f / z, o, -f * X[:, 0] / z**2, o, f / z, -f * X[:, 1] / z**2], 1).view(-1, 2, 3)
        c2 = J @ cov @ J.transpose(1, 2) + 0.15 * torch.eye(2)
        a, b, c = c2[:, 0, 0], c2[:, 0, 1], c2[:, 1, 1]
        det = (a * c - b * b).clamp(min=1e-9)
        mid = 0.5 * (a + c)
        rad = torch.ceil(3 * torch.sqrt(mid + torch.sqrt((mid * mid - det).clamp(min=1e-6)))).detach()
        uv = torch.stack([f * X[:, 0] / z + W / 2, f * X[:, 1] / z + H / 2], 1)
        self.uv = uv
        return rasterize(uv, torch.stack([c / det, -b / det, a / det], 1), rad, z, C, torch.full((len(X),), 0.93), H, W, bg)

    def regular(self, w_prior, w_smooth):
        r = 0.0
        for n in self.names:
            c, c0, s = self.cp[n], self.cp0[n], self.stiff[n]
            w = w_smooth * (4.0 if n == "mount" else s)
            if self.info[n]["periodic"]:
                e = c - c0
                d2u = torch.roll(e, -1, 0) - 2 * e + torch.roll(e, 1, 0)
            else:
                d2u = c[2:] - 2 * c[1:-1] + c[:-2]
            e = c - c0 if self.info[n]["shape"] in ("tube", "blob") else c      # round parts keep their round start
            d2v = e[:, 2:] - 2 * e[:, 1:-1] + e[:, :-2]
            r = r + w * (d2u**2).sum(-1).mean() + w * (d2v**2).sum(-1).mean()
            r = r + w_prior * s * ((c - c0) ** 2).sum(-1).mean() * (4 if self.info[n]["shape"] == "tube" else 1)
            t = self.tex[n]
            r = r + 2e-4 * ((t[:, :, 1:] - t[:, :, :-1]) ** 2).mean() + 2e-4 * ((t[..., 1:] - t[..., :-1]) ** 2).mean()
            r = r + 2e-3 * (self.light_part[n] ** 2).mean() + 2e-5 * ((t - t.mean((2, 3), keepdim=True)) ** 2).mean()
        for n, c in self.tiny.items():
            r = r + 4e-3 * ((self.tex[n] - c) ** 2).mean() + 0.02 * (self.light_part[n] ** 2).mean()
        for l in self.light.values():
            r = r + 1e-3 * (l[1:] ** 2).mean() + 0.05 * l[0] ** 2
        return r

    def as_parts(self, parts):
        """The parts with their fitted shape and paint, to start another fit from."""
        return {n: dict(parts[n], cp=self.cp[n].detach().numpy().copy(), tex=self.tex[n].detach().numpy().copy(),
                        flip=self.info[n]["flip"]) for n in self.names}


class Fitter:
    def __init__(self, frames, sil, lit, plate, rig, holdout=8):
        self.frames, self.sil, self.lit, self.plate = frames, sil, lit, plate
        self.N = len(frames)
        self.rig = Rig(rig)
        self.sharp = scan.sharpness(frames)
        # outlines run about 2 px wide: the core is certainly specimen
        self.core = np.stack([cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) for m in sil])
        self.train = [k for k in range(self.N) if k % holdout]
        self.test = [k for k in range(self.N) if k % holdout == 0]

    def small(self, x, d):
        return x if d == 1 else F.avg_pool2d(x[None], d)[0]

    def target(self, k, d):
        gt = self.small(T(self.frames[k]).permute(2, 0, 1) / 255, d)
        w = self.small((T(self.sharp[k].astype(np.float32)) * 0.7 + 0.3)[None] * T(self.lit)[None], d)[0]
        return gt, w, self.small(T(np.stack([self.sil[k], self.core[k]])), d)

    def run(self, model, d, steps, stage, note=""):
        """stage 0 = stiff and coarse, 1 = loosening, 2 = fine."""
        rng = np.random.default_rng(stage)
        model.set_spacing(d * 1.0)
        bg = self.small(T(self.plate).permute(2, 0, 1), d).contiguous()
        H, W = bg.shape[1:]
        lr = (2.5e-3, 1.5e-3, 5e-4)[stage]
        rig = self.rig
        opt = torch.optim.Adam([
            {"params": list(model.cp.parameters()), "lr": lr}, {"params": list(model.tex.parameters()), "lr": 0.03},
            {"params": [*model.light.parameters(), *model.light_part.parameters()], "lr": 0.01},
            {"params": [rig.axis_x, rig.tilt, rig.elev], "lr": (4e-4, 1e-4, 1e-4)[stage]},
            {"params": [rig.log_step], "lr": 1e-5}])
        lr0 = [g["lr"] for g in opt.param_groups]
        order, t0 = [], time.time()
        for it in range(steps):
            x = it / steps
            for g, l in zip(opt.param_groups, lr0):
                g["lr"] = l * 0.2**x
            order = order or list(rng.permutation(self.train))
            k = int(order.pop())
            gt, w, s = self.target(k, d)
            img, acc = model.render(rig, k, H, W, bg)
            l1 = ((img - gt).abs().mean(0) * w).sum() / w.sum()
            ls = 1 - (ssim(img[None], gt[None])[0].mean(0) * w).sum() / w.sum()
            la = (F.relu(s[1] - acc) + F.relu(acc - s[0])).mul(w > 0).mean()
            smooth = (2.0, 0.8 * 0.03 ** min(1.0, 1.5 * x), 0.02)[stage]
            loss = 0.5 * self.stray(model, k, d) + 0.8 * l1 + 0.2 * ls + (0.3 if stage == 0 else 0.1) * la + model.regular(0.02 * (1, 0.1, 0.02)[stage], smooth)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 100 == 0 or it == steps - 1:
                print(f"  fit{note} 1/{d} size, step {it:4d}/{steps}: colour error {l1.item():.4f}, outline error {la.item():.4f}, "
                      f"{time.time() - t0:.0f} s", flush=True)
        return self.score(model, d)

    def stray(self, model, k, d):
        """How far surface points lie outside the outline of the specimen, in rig units, averaged per part.
        Every point of the specimen must fall inside it, hidden or not. Without this a sheet can wander off
        and hide by painting itself in the colour of the backdrop."""
        free = cv2.distanceTransform((~self.sil[k] & self.lit).astype(np.uint8), cv2.DIST_L2, 3)
        H, W = free.shape
        far = T(np.maximum(free - 2, 0))[None, None] / (H / 2)
        uv = model.uv * d / torch.tensor([W / 2.0, H / 2.0]) - 1
        out = F.grid_sample(far, uv[None, None], align_corners=False)[0, 0, 0]
        n = 0
        total = 0.0
        for name in model.names:
            m = model.res[name][0] * model.res[name][1]
            total = total + out[n:n + m].mean()
            n += m
        return total / 4

    @torch.no_grad()
    def drop_unseen(self, model, parts):
        """Leave out parts that ended up hidden in every frame, for example sunk into the mount."""
        from .surfaces import ScanView
        fit = {"names": np.array(model.names), "rig": np.array(json.dumps(self.rig.values()))}
        for n in model.names:
            fit[f"{n}/cp"], fit[f"{n}/info"] = model.cp[n].numpy(), np.array(json.dumps(model.info[n]))
        sv, best = ScanView(fit, 120), np.zeros(len(model.names))
        for k in range(0, self.N, max(1, self.N // 16)):
            lab = sv.buffers(k)[1]
            c = np.bincount(lab[(lab >= 0) & self.lit] // 2, minlength=len(best))
            best = np.maximum(best, c)
        gone = [n for n, b in zip(model.names, best) if b < 12]
        if gone:
            print("  left out, because no frame shows them: " + ", ".join(gone))
        return {n: p for n, p in parts.items() if n not in gone}, gone

    @torch.no_grad()
    def score(self, model, d):
        """PSNR in dB on frames that were left out of the fit."""
        bg = self.small(T(self.plate).permute(2, 0, 1), d).contiguous()
        ok = self.small(T(self.lit)[None], d)[0] > 0.99
        e = []
        for k in self.test[::2]:
            gt, _, _ = self.target(k, d)
            img, _ = model.render(self.rig, k, *bg.shape[1:], bg)
            e.append(-10 * math.log10(((img.clamp(0, 1) - gt) ** 2)[:, ok].mean().item()))
        return float(np.mean(e))

    @torch.no_grad()
    def review_pictures(self, model, views, d=1):
        """For every (number, frame): photograph | model | photograph with outlined, named parts."""
        from PIL import Image, ImageDraw
        from .ask_claude import font
        bg = self.small(T(self.plate).permute(2, 0, 1), d).contiguous()
        H, W = bg.shape[1:]
        out = []
        hue = {n: cv2.cvtColor(np.uint8([[[int(180 * i * 0.381966) % 180, 255, 255]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255.0
               for i, n in enumerate(model.names)}
        for no, k in views:
            photo = self.target(k, d)[0].permute(1, 2, 0).numpy()
            img = model.render(self.rig, k, H, W, bg)[0].clamp(0, 1).permute(1, 2, 0).numpy()
            flat = model.render(self.rig, k, H, W, torch.zeros_like(bg), hue)[0].permute(1, 2, 0).numpy()
            cols = np.array([hue[n] for n in model.names] + [np.zeros(3)])
            lab = ((flat[:, :, None] - cols) ** 2).sum(-1).argmin(-1)
            to8 = lambda a: (a * 255 + 0.5).astype(np.uint8)
            named = cv2.resize(to8(photo), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
            marks = []
            for i, n in enumerate(model.names):
                m = cv2.resize((lab == i).astype(np.uint8), (named.shape[1], named.shape[0]), interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cs = [c for c in cs if len(c) > 12]
                cv2.drawContours(named, cs, -1, tuple(int(v * 255) for v in hue[n]), 2)
                if cs and max(map(cv2.contourArea, cs)) > 60:
                    marks.append((n, max(cs, key=cv2.contourArea).reshape(-1, 2).mean(0), hue[n]))
            big = lambda a: cv2.resize(to8(a), (named.shape[1], named.shape[0]), interpolation=cv2.INTER_CUBIC)
            im = Image.fromarray(np.concatenate([big(photo), big(img), named], 1))
            dr = ImageDraw.Draw(im)
            for n, (x, y), c in marks:
                x += 2 * named.shape[1]
                b = dr.textbbox((x, y), n, font=font(15), anchor="mm")
                dr.rectangle(b, fill=(0, 0, 0))
                dr.text((x, y), n, font=font(15), anchor="mm", fill=tuple(int(v * 255) for v in c))
            dr.text((8, 6), f"view {no}: photograph | model | parts", font=font(20), fill=(255, 0, 0))
            out.append(im)
        return out

    def save(self, model, path, score):
        out = {"names": np.array(model.names), "rig": np.array(json.dumps(dict(self.rig.values(), heldout_psnr=score)))}
        for n in model.names:
            out[f"{n}/cp"] = model.cp[n].detach().numpy()
            out[f"{n}/albedo"] = (torch.sigmoid(model.paint(n)).detach().numpy() * 255 + 0.5).astype(np.uint8)
            out[f"{n}/info"] = np.array(json.dumps(model.info[n]))
        np.savez_compressed(path, **out)
