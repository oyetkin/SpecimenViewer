"""Light and paint: render the middle photo's view, compare, correct, repeat.

    python calibrate.py [--rounds 4]        # writes fit/light.json and fit/paint.npz (about two minutes)

Bare paper in the sun sets the sunlight, the shadow on it sets the sky. What is then left on the petals goes into their
paint, within limits, so that a wrongly placed shadow does not become a stain. Hidden parts get the paint of the seen ones.
"""
import argparse
import json
import os

import cv2
import numpy as np

import build_scene as B
from cameras import HERE, REF, load
from petals import ON_TOP, T, inverse, patch

TU, TV = 384, 128                               # texture size along and across a petal


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--rounds", type=int, default=4)
    a = a.parse_args()
    ims, _ = load()
    photo = B.linear(ims[REF].astype(np.float32) / 255).astype(np.float32)
    s = np.load(os.path.join(HERE, "fit/shape.npz"))
    fl = np.load(os.path.join(HERE, "fit/disc.npz"))["florets"]
    light, relief = {}, B.load_relief()
    base, tint = np.array([0.82, 0.62, 0.0035], np.float32), np.array(B.TINT)
    u, v = (np.arange(TU) + 0.5) / TU, (np.arange(TV) + 0.5) / TV
    tex, where, seen = {}, {}, {}
    covered = {p: np.zeros((B.H, B.W), np.uint8) for p in T}
    for up, low in ON_TOP:
        covered[low] |= np.isfinite(inverse((s[f"{up}/left"], s[f"{up}/right"]), B.W, B.H)[..., 0]).astype(np.uint8)
    for p in T:
        px = patch((s[f"{p}/left"], s[f"{p}/right"]), u[:, None].repeat(TV, 1), v[None].repeat(TU, 0)).astype(np.float32)
        where[p] = px
        hid = cv2.remap(cv2.dilate(covered[p], np.ones((5, 5), np.uint8)), px[..., 0], px[..., 1], cv2.INTER_NEAREST) > 0
        ok = ~hid & (np.hypot(px[..., 0] - 411, px[..., 1] - 548) > 80)
        ok[:, :4] = ok[:, -4:] = False                          # the rim mixes with the paper behind it
        ok[-5:] = False
        seen[p] = ok
        tex[p] = np.tile(base, (TU, TV, 1))
    florets = np.array([B.FLORET[int(k)] for k in fl[:, 2]], np.float32)
    f0 = florets.copy()
    lit, shade = (slice(60, 180), slice(480, 740)), (slice(110, 240), slice(15, 60))
    look = lambda im, px: cv2.remap(im, px[..., 0], px[..., 1], cv2.INTER_LINEAR)
    for it in range(a.rounds + 1):
        paint = {p: B.srgb(t) for p, t in tex.items()} | {"florets": florets, "tint": tint}
        sc, fr = B.build(light, paint, relief)
        r = B.render(sc, 1.0, 40)
        e = np.abs(B.srgb(r) - ims[REF] / 255.0)
        ye = np.isfinite(np.nanmax([inverse((s[f"{p}/left"], s[f"{p}/right"]), B.W, B.H)[..., 0] for p in T], 0)) if it == 0 else ye
        m = lambda im, w: np.median(im[w].reshape(-1, 3), 0)
        print(f"round {it}: mean error {e.mean():.3f}, petals {e[ye].mean():.3f}; paper lit {m(r, lit).round(3)} photo {m(photo, lit).round(3)}; shade {m(r, shade).round(3)} photo {m(photo, shade).round(3)}", flush=True)
        if it == a.rounds:
            break
        lt = dict(B.LIGHT, **light)
        sun = np.array(lt["sun_color"]) * lt["sun"] * np.clip((m(photo, lit) - m(photo, shade)) / (m(r, lit) - m(r, shade)), 0.3, 3)
        sky = np.array(lt["sky_color"]) * lt["sky"] * np.clip(m(photo, shade) / m(r, shade), 0.3, 3)
        light = dict(sun=float(sun.max()), sun_color=[float(x) for x in sun / sun.max()], sky=float(sky.max()), sky_color=[float(x) for x in sky / sky.max()])
        if it == 0:
            continue                                            # paint only once the light is right
        rs, ps = cv2.GaussianBlur(r, (0, 0), 0.8), cv2.GaussianBlur(photo, (0, 0), 0.5)
        for p in T:
            # only lighter or darker: the photo's red is burnt out, so its hue cannot be trusted spot by spot
            q = np.log((look(ps, where[p])[..., 1:2] + 0.004) / (look(rs, where[p])[..., 1:2] + 0.004))
            q = np.clip(q, -0.7, 0.7) * 0.8
            t = np.log(np.maximum(tex[p], 1e-4)) + q
            ok = seen[p]
            mid = np.median(t[ok], 0)
            mid = np.log(base) + np.clip((mid - np.log(base)).mean(), -0.3, 0.3)
            t = np.log(base) + (t - np.log(base)).mean(-1, keepdims=True)
            t = mid + 0.35 * np.tanh((t - mid) / 0.35)          # at most about a third lighter or darker than the petal
            t -= np.maximum(t.max(-1, keepdims=True) - np.log(0.93), 0)    # keep the hue where the paint gets very light
            w = ok.astype(np.float32)
            blur = lambda x: cv2.GaussianBlur(x, (0, 0), sigmaX=2.0, sigmaY=40)
            fill = blur(t.astype(np.float32) * w[..., None]) / (blur(w)[..., None] + 1e-3)
            conf = np.clip(blur(w) * 3, 0, 1)[..., None]
            fill = fill * conf + mid * (1 - conf)
            soft = cv2.GaussianBlur(w, (0, 0), 1.5)[..., None] * w[..., None]
            tex[p] = np.exp(t * soft + fill * (1 - soft)).clip(0.001, 0.95).astype(np.float32)
        # one hue for all petals: from their sunlit parts, and for the light passing through from the shaded ones
        g = photo[..., 1]
        for part, lo, hi in (("lit", 0.35, 0.62), ("shade", 0.08, 0.2)):
            w = ye & (g > lo) & (g < hi) & (r[..., 1] > lo) & (r[..., 1] < hi)
            k = np.median(photo[w][:, 1] / photo[w][:, 0]) / np.median(r[w][:, 1] / r[w][:, 0])
            print(f"   {part}: green to red {np.median(photo[w][:, 1] / photo[w][:, 0]):.2f} in the photo, {np.median(r[w][:, 1] / r[w][:, 0]):.2f} in the render")
            if part == "lit":
                for p in T:
                    tex[p][..., 1] *= k**0.5
                base[1] *= k**0.5
            else:
                tint[1] = np.clip(tint[1] * k**0.6, 0.2, 1)
        for i, (x, y, k, size, _) in enumerate(fl):
            c = np.zeros((B.H, B.W), np.uint8)
            cv2.circle(c, (int(round(x)), int(round(y))), int(round(size * 0.8)), 1, -1)
            q = photo[c > 0].mean(0) / (r[c > 0].mean(0) + 0.003)
            florets[i] = np.clip(florets[i] * q**0.7, f0[i] * [0.8, 0.6, 0.3], np.minimum(f0[i] * [1.15, 1.35, 3], 0.95))
    np.savez_compressed(os.path.join(HERE, "fit/paint.npz"), florets=florets, tint=tint, **{p: (B.srgb(t) * 255).round().astype(np.uint8) for p, t in tex.items()})
    json.dump(light, open(os.path.join(HERE, "fit/light.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
