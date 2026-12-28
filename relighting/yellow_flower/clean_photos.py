"""The 288 photos with their light taken out, for the light field.

    python clean_photos.py              # after delight.py and scene.py; writes work/clean_photos/cCC_rRR.png (about three minutes)

Every photo keeps its own outline of the flower, and so the parallax and the sagging of the petals. Petals get their de-lit
colour from delight.py at the place where that photo shows them, the disc its evened-out picture, and the paper is plain.
All of it stands in the same soft light from above, which leaves form but no edge of a shadow.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from petal_textures import DISC, ON_TOP, REF, TU, TV, WORK, B, C, F, T, load, petal_points, pixels, rot
from scene import CAMERA, Rays, calm, load_scene, to_view
from relight_core import sphere_dirs

cv2.setNumThreads(0)                                          # its threads do not survive the fork below
OUT = os.path.join(WORK, "clean_photos")
PAPER = np.array([0.80, 0.795, 0.785])                          # linear
G = {}


def soft_light(dirs):
    """Brightness per direction: a bright sky all round and a wide lamp overhead, a little to the left. y points down."""
    lampdir = np.array([-0.35, -0.9, -0.26]) / np.linalg.norm([-0.35, -0.9, -0.26])
    return 0.55 + 0.75 * np.clip(dirs @ lampdir, 0, 1) ** 1.5


def softly_lit(rays, p, n, sheet, tint=(1, 0.72, 0.30), trans=0.55):
    """Light arriving at points, 1 for an open patch facing up, per colour."""
    from finish import reach
    dirs = sphere_dirs().numpy()
    v, L, c = reach(rays, p, n, np.full(len(p), sheet), dirs, 0.13, 6), soft_light(dirs), n @ dirs.T
    up = np.clip(-dirs[:, 1], 0, None) @ L
    here, there = (v * np.clip(c, 0, None)) @ L / up, (v * np.clip(-c, 0, None)) @ L / up
    if not sheet:
        return here[:, None].repeat(3, 1)
    return (1 - 0.4 * trans) * here[:, None] + trans * np.array(tint) * there[:, None]


def prepare():
    ims, _ = load()
    fr, s, relief = B.Frame(), np.load(os.path.join(B.HERE, "fit/shape.npz")), B.load_relief()
    alb, tex = np.load(os.path.join(WORK, "albedo.npz")), np.load(os.path.join(WORK, "petals.npz"))
    S = load_scene()
    rays = Rays(S)
    CAMERA[0] = np.array(fr.camera(REF))[:3, 3]
    order = [p for p in T if p not in [a for a, _ in ON_TOP]] + [a for a, _ in ON_TOP]     # lower ones first
    order = sorted(set(order), key=order.index)
    X, col, sh = {}, {}, {}
    for p in T:
        X[p], P = petal_points(fr, s, relief, p)
        u = 1 - (1 - np.linspace(0, 1, TU)) ** 1.15
        Q = to_view(calm(P, u))[::8, ::8]
        n = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1))
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        n *= np.where(n[..., 1:2] > 0, -1, 1)
        L = softly_lit(rays, Q.reshape(-1, 3), n.reshape(-1, 3), True).reshape(Q.shape).astype(np.float32)
        L = cv2.resize(cv2.GaussianBlur(L, (0, 0), 0.8), (TV, TU), interpolation=cv2.INTER_CUBIC)
        a = alb[f"{p}/albedo"]
        a = cv2.remap(a, *np.meshgrid(np.arange(TV, dtype=np.float32), np.float32(u * TU - 0.5)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        col[p], sh[p] = np.clip(a * np.clip(0.30 + 0.72 * L, 0, 1.15), 0, 0.97).astype(np.float32), tex[f"{p}/shift"]
    R, t = rot(fr.w), fr.t
    z = np.load(os.path.join(WORK, "disc.npz"))
    disc, at = z["picture"], z["at"]
    # which pixels are florets: from the model, in the middle photo
    i = REF
    q = dict(S, top=np.repeat((np.bincount(S["tri"].ravel(), np.repeat(S["kind"] == 1, 3), len(S["v"])) > 0)[:, None], 3, 1).astype(np.float32))
    mask = Rays(q).picture(S["cam_R"][i], -S["cam_R"][i] @ S["cam_c"][i], float(S["f"]), 383.5, 511.5, 768, 1024)[0][..., 0]
    mask = cv2.getRectSubPix(cv2.GaussianBlur(cv2.morphologyEx(mask.astype(np.float32), cv2.MORPH_CLOSE, np.ones((9, 9))), (0, 0), 1.0), (200, 200), tuple(map(float, DISC)))
    yy, xx = np.mgrid[:200, :200] - 99.5
    mask = mask * np.clip((84 - np.hypot(xx, yy)) / 4, 0, 1)
    # the paper with the soft shade of the flower, in the middle photo's pixels plus a margin
    m, step = 160, 16
    gy, gx = np.mgrid[-m:1024 + m + 1:step, -m:768 + m + 1:step].astype(float)
    pts = fr(np.stack([gx.ravel(), gy.ravel()], 1), np.zeros(gx.size)) + [0, 0, 0.02]
    Lp = softly_lit(rays, to_view(pts), np.tile([0, -1.0, 0], (len(pts), 1)), False).reshape(gx.shape + (3,)).astype(np.float32)
    Lp = cv2.GaussianBlur(Lp, (0, 0), 0.8)
    x, y = np.meshgrid((np.arange(768 + 2 * m, dtype=np.float32)) / step, np.arange(1024 + 2 * m, dtype=np.float32) / step)
    paper = PAPER * (0.25 + 0.75 * cv2.remap(Lp, x, y, cv2.INTER_CUBIC))
    return dict(X=X, col=col, shift=sh, R=R, t=t, order=order, disc=disc, disc_at=at, mask=mask.astype(np.float32), paper=paper.astype(np.float32), m=m, paper_n=fr.paper)


def begin(d):

    G.update(d)


def one(job):
    i, name, im = job
    H, W = B.H, B.W
    R, t = G["R"][i], G["t"][i]
    pic, got = np.zeros((H, W, 3), np.float32), np.zeros((H, W), bool)
    for p in G["order"]:                                        # lower petals first
        q = pixels(G["X"][p], R, t) + G["shift"][p][i]
        size = (TV * 3, TU * 2)
        q, c = cv2.resize(q, size, interpolation=cv2.INTER_LINEAR), cv2.resize(G["col"][p], size, interpolation=cv2.INTER_LINEAR)
        xy = np.round(q).astype(int).reshape(-1, 2)
        ok = (xy >= 0).all(1) & (xy[:, 0] < W) & (xy[:, 1] < H)
        k = xy[ok, 1] * W + xy[ok, 0]
        n = np.bincount(k, minlength=H * W).astype(np.float32)
        new = np.stack([np.bincount(k, c.reshape(-1, 3)[ok, j], H * W) for j in range(3)], 1) / np.maximum(n, 1)[:, None]
        on = n.reshape(H, W) > 0
        new = new.reshape(H, W, 3)[tuple(distance_transform_edt(~on, return_indices=True)[1])]
        a = cv2.GaussianBlur(cv2.morphologyEx(on.astype(np.float32), cv2.MORPH_CLOSE, np.ones((3, 3))), (0, 0), 0.9)[..., None]
        pic = np.where(got[..., None], pic * (1 - a) + new * a, new).astype(np.float32) if got.any() else new.astype(np.float32)
        pic, got = np.where((got | on)[..., None] | (a > 0.02), pic, 0), got | on
    # colours carried over the outline, so that the photo's own edge decides
    pic = pic[tuple(distance_transform_edt(~got, return_indices=True)[1])]
    x, y = G["disc_at"][i]
    M = np.float32([[1, 0, x - 99.5], [0, 1, y - 99.5]])
    a = cv2.warpAffine(G["mask"], M, (W, H))[..., None]
    pic = pic * (1 - a) + cv2.warpAffine(G["disc"], M, (W, H), borderMode=cv2.BORDER_REPLICATE) * a
    # the flower's outline: where the photo is yellow; loose spots (tape, glow on the paper) do not count
    rgb = im.astype(np.float32)
    al = np.clip((rgb[..., :2].max(-1) - rgb[..., 2] - 45) / 60, 0, 1)
    near = cv2.dilate(got.astype(np.uint8), np.ones((7, 7), np.uint8)) | (a[..., 0] > 0.05).astype(np.uint8)
    inner = cv2.erode(cv2.morphologyEx(got.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), np.ones((5, 5), np.uint8)).astype(np.float32)
    # around the disc the petals lie in its shadow, too dark to be told by their yellow: there the model says where they are
    yy, xx = np.mgrid[:H, :W]
    foot = cv2.morphologyEx((got | (a[..., 0] > 0.3)).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    foot = cv2.GaussianBlur((foot * (np.hypot(xx - x, yy - y) < 100)).astype(np.float32), (0, 0), 1.0)
    al = np.maximum.reduce([al * near, cv2.GaussianBlur(inner, (0, 0), 1.0), a[..., 0], foot])[..., None]
    K = np.array([[F, 0, C[0]], [0, F, C[1]], [0, 0, 1]])
    hom = K @ (R + np.outer(t, G["paper_n"])) @ np.linalg.inv(K) @ np.array([[1, 0, -G["m"]], [0, 1, -G["m"]], [0, 0, 1.0]])
    paper = cv2.warpPerspective(G["paper"], hom, (W, H), flags=cv2.INTER_LINEAR)
    out = B.srgb(pic) * al + B.srgb(paper) * (1 - al)
    Image.fromarray((out * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(os.path.join(OUT, name + ".png"), compress_level=1)


def main():
    import sys
    os.makedirs(OUT, exist_ok=True)
    d = prepare()
    ims, place = load()
    jobs = [(i, f"c{c:02d}_r{r:02d}", ims[i]) for i, (c, r) in enumerate(place)]
    if "--few" in sys.argv:
        jobs = [jobs[k] for k in (0, REF, 287)]
    m = d["m"]
    plate = (B.srgb(d["paper"]) * 255 + 0.5).clip(0, 255).astype(np.uint8)
    Image.fromarray(plate).save(os.path.join(WORK, "clean_sheet.png"))
    with ProcessPoolExecutor(4, initializer=begin, initargs=(d,)) as pool:
        list(pool.map(one, jobs, chunksize=4))


if __name__ == "__main__":
    main()
