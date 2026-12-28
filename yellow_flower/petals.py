"""The 15 petals as seen in the middle photo: outlines traced by eye, then snapped to the edge against the paper.

Each petal is a patch: u runs from the base (0) to the tip (1), v from the left edge (0) to the right edge (1),
left and right as seen when looking from the base to the tip. Edge points marked hidden lie under another petal
and are a guess. Order in ON_TOP: (upper, lower).
"""
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter

# name: (left edge base -> tip, right edge base -> tip, tip); a point with a third value 1 is hidden
T = {
 "01": ([(375,470),(362,447),(350,420),(339,390),(327,360),(319,327),(314,297),(312,262),(312.5,237)],
        [(397,462,1),(391,405,1),(386,355,1),(380,305,1),(370,279),(360,257),(347,237),(332,225)], (325,221)),
 "02": ([(399,462),(390,430),(385,392),(382,360),(377,330),(372.5,300),(371,280),(372.5,255),(377.5,234)],
        [(424,470),(430,452),(436,425),(439.5,387),(442,350),(442.5,320),(440,290),(432.5,265),(421,241),(407,226)], (395,221)),
 "03": ([(427,467),(432.5,445),(439,417),(445,385),(455,352),(465,325),(476,300),(490,277),(505,257),(517,246)],
        [(455,477),(462.5,467),(477.5,447),(492.5,425),(507.5,402),(519,380),(532.5,355),(544,327),(549.5,302),(552,280),(549,262),(540,247)], (528,243)),
 "04": ([(460,487),(475,470),(495,447),(517,422),(537,404),(560,386),(582,370),(607,356),(632,349),(650,347)],
        [(477,512,1),(510,490,1),(535,474,1),(565,459,1),(595,442,1),(620,425,1),(641,406,1),(652,391),(660,377),(661,365)], (657,352)),
 "05": ([(480,500,1),(500,475,1),(530,452,1),(565,428,1),(600,407,1),(630,396,1),(645,394,1),(660,391)],
        [(480,540),(495,537),(530,526),(565,512),(595,496),(620,477),(640,457),(660,437),(671,420),(675.5,405)], (671,395)),
 "06": ([(482,546),(520,542),(555,539.5),(587,539),(620,542),(650,549),(672,557),(687,567)],
        [(480,567),(490,576),(510,587),(535,599),(560,606),(590,611),(620,613),(650,610),(672,605),(687,597),(694,587)], (696,580)),
 "07": ([(480,587),(502,602),(530,620),(562,640),(595,666),(620,690),(640,710),(651,726),(655,740),(653,750)],
        [(457,620,1),(475,642,1),(500,667,1),(525,692,1),(545,709),(575,729),(600,744),(622,754),(640,758)], (647,756)),
 "08": ([(465,607),(485,627),(505,650),(522,672),(540,700),(550,722),(557,750),(559,775),(556,795),(547,807)],
        [(437,630),(442,650),(450,667),(462,697),(475,730),(486,757),(500,781),(522,806)], (535,812)),
 "09": ([(452,630,1),(462,655,1),(475,687,1),(490,725,1),(500,760,1),(506,790),(509,802),(508,822),(500,840)],
        [(409,630),(411,665),(415,697),(422,730),(432,762),(445,792),(457,817),(475,837)], (486,844)),
 "10": ([(397,620),(399,630),(402,662),(404,695),(404,730),(401,772),(395,810),(386,837),(372,859)],
        [(369,612),(362,630),(354,660),(345,690),(339,720),(334,750),(332,780),(334,812),(341,840),(354,859)], (363,862)),
 "11": ([(365,607),(357,622),(340,652),(320,677),(297,705),(275,732),(250,757),(225,772),(205,781)],
        [(347,597),(337,610),(315,625),(287,642),(262,662),(240,682),(220,700),(200,720),(185,745),(177,765),(177,775)], (186,784)),
 "12": ([(345,605,1),(330,625,1),(300,650,1),(270,675,1),(240,700,1),(210,726,1),(185,747),(170,752),(152,755)],
        [(336,572),(327,576),(302,595),(270,615),(235,635),(205,655),(175,682),(152,705),(140,722),(137,740)], (142,750)),
 "13": ([(327,560),(305,559),(275,562),(240,566),(200,567),(160,564),(127,557),(105,550),(85,541),(71,531)],
        [(330,529),(302,524),(270,519),(230,512),(190,506),(160,502),(130,501),(100,502),(77,506),(69,515)], (67,525)),
 "14": ([(332,520),(300,515),(262,509),(225,499),(190,486),(160,472),(135,457),(112,437),(100,422)],
        [(342,487),(322,477),(295,459),(262,440),(225,422),(190,407),(160,399),(135,396),(112,399),(100,407)], (97,415)),
 "15": ([(320,482),(300,470),(282,452),(260,426),(235,395),(215,365),(202,342),(195,322),(194,307)],
        [(365,477),(357,460),(340,430),(320,397),(300,370),(280,345),(260,322),(237,302),(222,291)], (207,290)),
}
ON_TOP = [("02", "01"), ("04", "05"), ("08", "07"), ("08", "09"), ("11", "12")]
DISC = (411, 548)                               # middle of the disc, in the same picture


def curve(pts, n=200):
    """Smooth curve through points, n samples evenly spaced along it; plus how visible each sample is."""
    p = np.array([q[:2] for q in pts], float)
    hid = np.array([q[2] if len(q) > 2 else 0 for q in pts], float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    f = np.linspace(0, s[-1], n)
    out = np.stack([PchipInterpolator(s, p[:, k])(f) for k in (0, 1)], 1)
    return out, np.interp(f, s, hid) < 0.02


def yellowness(rgb):
    """0 on paper, tape and shadow, 1 on petals (lit or shaded)."""
    a = rgb.astype(np.float32)
    s = 1 - a[..., 2] / np.maximum(a.max(-1), 1)
    return np.clip((s - 0.2) / 0.75, 0, 1)


def snap(c, vis, field, reach=5):
    """Move visible samples along the normal to the steepest fall of yellowness."""
    d = np.gradient(gaussian_filter1d(c, 3, axis=0, mode="nearest"), axis=0)
    nr = np.stack([d[:, 1], -d[:, 0]], 1)
    nr /= np.linalg.norm(nr, axis=1, keepdims=True) + 1e-9
    o = np.arange(-reach, reach + 0.01, 0.25)
    q = c[:, None] + o[None, :, None] * nr[:, None]
    g = np.abs(np.gradient(map_coordinates(field, [q[..., 1], q[..., 0]], order=1), axis=1))
    g = gaussian_filter1d(g, 1.5, axis=1) * np.exp(-0.5 * (o / 3) ** 2)
    best, strong = o[g.argmax(1)], g.max(1) > 0.035
    ok = vis & strong
    best = np.where(ok, best, 0)
    ok &= np.abs(best - median_filter(best, 41, mode="nearest")) < 1.0      # edges of shadows and the tape
    w = gaussian_filter1d(ok.astype(float), 4, mode="nearest") + 1e-6
    mv = gaussian_filter1d(np.where(ok, best, 0), 4, mode="nearest") / w * np.clip(w * 2, 0, 1)
    return c + mv[:, None] * nr


def outlines(ref):
    """name -> (left [200, 2], right [200, 2]) in pixels, both from base to tip."""
    y = cv2.GaussianBlur(yellowness(ref), (0, 0), 0.8)
    out = {}
    for n, (l, r, tip) in T.items():
        m = len(l) + len(r) + 1
        ring, vis = curve(list(l) + [tip] + list(r)[::-1], 600)
        ring = snap(ring, vis, y)
        k = np.hypot(*(ring - tip).T).argmin()
        res = []
        for side in (ring[:k + 1], ring[k:][::-1]):
            s = np.r_[0, np.cumsum(np.hypot(*np.diff(side, axis=0).T))]
            f = np.linspace(0, s[-1], 200)
            res.append(np.stack([np.interp(f, s, side[:, j]) for j in (0, 1)], 1))
        out[n] = tuple(res)
    return out


def patch(lr, u, v):
    """Pixel position of patch coordinates. Near the tip the edges bend round, so rows are bowed there."""
    l, r = lr
    k = np.asarray(u) * 199
    L = np.stack([np.interp(k, np.arange(200), l[:, j]) for j in (0, 1)], -1)
    R = np.stack([np.interp(k, np.arange(200), r[:, j]) for j in (0, 1)], -1)
    return L + (R - L) * np.asarray(v)[..., None]


def inverse(lr, W, H, nu=400, nv=120):
    """Per pixel (u, v) of a petal, nan outside: by drawing the patch as small quads."""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    p = patch(lr, u, v)
    from scipy.interpolate import LinearNDInterpolator
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(np.concatenate([lr[0], lr[1][::-1]]) * 16).astype(np.int32)], 1, shift=4)
    ys, xs = np.nonzero(mask)
    q = LinearNDInterpolator(p[::4, ::4].reshape(-1, 2), np.stack([u, v], -1)[::4, ::4].reshape(-1, 2))(np.stack([xs, ys], 1))
    m = np.full((H, W, 2), np.nan)
    m[ys, xs] = q
    return m


if __name__ == "__main__":
    import os
    from PIL import Image
    from cameras import HERE, load, REF
    ims, _ = load()
    big = cv2.resize(ims[REF], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for i, (n, (l, r)) in enumerate(outlines(ims[REF]).items()):
        for c, col in ((l, (255, 0, 0)), (r, (0, 60, 255))):
            cv2.polylines(big, [np.round((c * 2 + 0.5) * 16).astype(np.int32)], False, col, 1, cv2.LINE_AA, 4)
        x, y = (l[110] + r[110]).astype(int)
        cv2.putText(big, n, (x - 14, y), 0, 0.8, (0, 0, 0), 2)
    Image.fromarray(big[380:1760, 100:1420]).save("/tmp/outlines.png")
