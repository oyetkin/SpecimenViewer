// VR: the specimen stands 1.2 m ahead, in the same place whether it is a pair of pictures or the live flower.
import { state, S, STEP, L, gpu, NAMES, SPLAT, SUNLIT, SUN_SPLAT, sortSunSplats, isField, drawField, drawLayer, canLight, nextLight, hasSun, setSun, photoSun, hasPaper, showPaper, prepareSun, LIGHTS, pace, has, seeThrough, canSeeThrough, turnBy, tiltTo, show, plan, wanted, tick, uploadSome, loaded, column, rowOf, stepCount,
  spec, drawGrid, turnTo, readyPictures, liveMatrix, sortSplats, lensDistance, resume, mark, ground } from "./app.js";
import { M4 } from "./gpu.js";
import { Guide, sunIcon, sunCanvas, hintCanvas } from "./guide.js";

const V = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s], dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  norm: a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l); }, of: p => [p.x, p.y, p.z],
  rot: (q, v) => { const u = [q.x, q.y, q.z], s = q.w; return V.add(V.add(V.mul(u, 2 * V.dot(u, v)), V.mul(v, s * s - V.dot(u, u))), V.mul(V.cross(u, v), 2 * s)); },
};
const links = () => window.SPECIMEN_LINKS || [];                            // every page that has VR: ../views.js
const MIN = 0.3, MAX = 4, SPAN = 355;    // SPAN: degrees that half a metre of hand travel turns, as in the other viewers
let xr = null;

// ---- pictures in stereo: each eye gets a photograph, a few degrees apart. On the high rings turning the table mostly
// spins the picture in its own plane: the eyes sit further apart there, and each picture is rolled back upright.
const ringElev = () => (S.ringElev + S.layers[state.layer].vAngles[rowOf(state.layer, viewElev())]) * Math.PI / 180;
const widen = () => 1 / Math.max(0.05, Math.cos(ringElev()));
const viewElev = () => Math.max(0, Math.min(90, state.elev + xr.headElev));
const eyeGap = () => Math.min(Math.max(xr.depth, 24), xr.depth * widen());
/** The yellow flower lies on its sheet in the room: each eye gets the photo taken nearest to its own direction. The scan
 *  covers about three degrees, as much as the eyes are apart, so directions count by `reach` (the Depth buttons). */
function gridPictures(eyes, M) {
  const at = eyes.map(e => { const p = M4.apply(M4.rigidInverse(M), e); return [-Math.atan2(p[0], -p[2]) * 180 / Math.PI, Math.atan2(-p[1], Math.hypot(p[0], p[2])) * 180 / Math.PI]; });
  const mid = [(S.hAngles[0] + S.hAngles.at(-1)) / 2, S.layers[state.layer].vAngles[8]];
  const h = at.map(a => column(mid[0] + (a[0] - mid[0]) * xr.reach)), v = at.reduce((s, a) => s + a[1] / at.length, 0);
  if (xr.swap) h.reverse();
  return readyPictures(state.layer, h, rowOf(state.layer, mid[1] + (v - mid[1]) * xr.reach));
}
function eyePictures() {
  // The left eye sits further along the scan than the right one ("swapped" compared with the order of the pictures).
  const gap = eyeGap(), mid = state.angle + xr.headAngle, way = xr.swap ? 1 : -1;
  const cols = [mid + way * gap / 2, mid - way * gap / 2].map(column);
  return readyPictures(state.layer, cols, rowOf(state.layer, viewElev()));
}
function eyeRoll(col, row) {
  if (S.layers[state.layer].vframes === 1) return 0;
  let d = col * STEP - state.angle;
  d -= 360 * Math.round(d / 360);
  return -d * Math.PI / 180 * Math.sin((S.ringElev + S.layers[state.layer].vAngles[row]) * Math.PI / 180);
}

// ---- buttons
const live = () => wanted().live;
const panel = () => [
  { t: "Live 3D", act: () => show(wanted().layer, true), on: live, dim: () => !has(wanted().layer, true) },
  { t: "Pictures", act: () => show(wanted().layer, false), on: () => !live(), dim: () => !has(wanted().layer, false) },
  { t: "◀ Layer", act: () => nextLayer(-1) },
  { t: "Layer ▶", act: () => nextLayer(1) },
  { t: "Swap eyes", act: () => { xr.swap = !xr.swap; }, on: () => xr.swap && !live(), dim: live },
  { t: () => ["Head: off", "Head: on", "Head: rev"][xr.head], act: () => { xr.head = (xr.head + 1) % 3; }, on: () => xr.head > 0, dim: () => live() || spec.grid },
  { t: "Depth −", act: () => { xr.depth = Math.max(STEP, xr.depth - STEP); xr.reach = Math.max(0.2, xr.reach - 0.1); }, dim: live },
  { t: "Depth +", act: () => { xr.depth = Math.min(40, xr.depth + STEP); xr.reach = Math.min(1.5, xr.reach + 0.1); }, dim: live },
  { t: "Size −", act: () => size(xr.scale / 1.25) },
  { t: "Size +", act: () => size(xr.scale * 1.25) },
  { t: "Reset size", act: () => size(1) },
  { t: "Spin", act: () => { xr.spin = !xr.spin; }, on: () => xr.spin, dim: () => isField(wanted().layer) },
  { t: "Lower", act: () => { tiltTo(state.elev - 5); plan(); } },
  { t: "Higher", act: () => { tiltTo(state.elev + 5); plan(); } },
  { t: "Recenter", act: () => { xr.place = null; xr.sunAt = null; xr.now = true; } },
  { t: "Exit VR", act: () => xr.session.end() },
  ...(spec.grid ? [{ t: "Sun in hand", icon: sunIcon, act: () => sunInHand(), on: () => xr.torch && hasSun() }, { t: "Paper", act: () => showPaper(!state.paper), on: () => state.paper && hasPaper(), dim: () => !hasPaper() }] : []),
  { t: "Transparent", act: () => seeThrough(!state.through), on: () => state.through && canSeeThrough(), dim: () => !canSeeThrough() },
  { t: "Help", act: () => { xr.help = !xr.help; }, on: () => xr.help },
];
/** The sun goes along with the hand that pinches or pulls the trigger. From a layer without a sun, go to one that has it. */
function sunInHand() {
  if (hasSun()) xr.torch = !xr.torch; else { show(SUNLIT, true); xr.torch = true; }
}
function photoLight() { xr.sunAt = null; photoSun(); }
const open = v => { if (v) location.href = v.url; };
/** What else the layer on show can do: under the layer names, in places that stay empty for the others. */
const extras = () => [
  canSeeThrough() && { t: "Transparent", act: () => seeThrough(!state.through), on: () => state.through },
  canLight() && { t: LIGHTS[state.light].t, act: () => nextLight() },
  hasSun() && { t: "Sun in hand", icon: sunIcon, act: sunInHand, on: () => xr.torch }, hasSun() && { t: "Photo sun", act: photoLight },
  hasPaper() && { t: "Paper", act: () => showPaper(!state.paper), on: () => state.paper },
].filter(Boolean);
const slot = i => ({ get icon() { return (extras()[i] || {}).icon; }, t: () => (extras()[i] || { t: "" }).t, gone: () => !extras()[i], act: () => extras()[i].act(), on: () => { const e = extras()[i]; return !!(e && e.on && e.on()); } });
/** Layers open live wherever they can; the pictures are a button away. */
const side = () => NAMES.map((t, i) => ({ t, icon: spec.grid && i >= SUNLIT ? sunIcon : null, act: () => show(i, true), on: () => wanted().layer === i }))
  .concat(spec.grid ? [slot(0), slot(1), slot(2)] : [slot(0)]);
const SIDE_ROW = spec => spec.grid ? 0.068 : 0.105, SIDE_WIDE = 0.4;      // metres
const pages = () => links().map(v => ({ t: v.label, act: () => { if (!v.stay) open(v); }, on: () => v.here }));
const nextLayer = d => show((wanted().layer + d + NAMES.length) % NAMES.length, true);
const size = f => { xr.scale = Math.max(MIN, Math.min(MAX, f)); };

/** A board of buttons: canvas, texture and the hit test. */
class Board {
  constructor(items, cols, cw, ch, font = 40) {
    Object.assign(this, { items, cols, font, rows: Math.ceil(items.length / cols), key: null, tex: null });
    this.canvas = Object.assign(document.createElement("canvas"), { width: cols * cw, height: this.rows * ch });
  }
  at(hit) {
    if (!hit) return -1;
    const x = hit.x * this.cols, y = hit.y * this.rows, c = Math.floor(x), r = Math.floor(y), i = r * this.cols + c;
    return x - c < 0.04 || x - c > 0.96 || y - r < 0.08 || y - r > 0.92 || i >= this.items.length || (this.items[i].gone && this.items[i].gone()) ? -1 : i;
  }
  refresh() {
    const label = b => typeof b.t === "function" ? b.t() : b.t;
    const key = this.items.map(b => `${label(b)}|${!!(b.on && b.on())}|${!!(b.dim && b.dim())}|${xr.hover === b}`).join();
    if (key === this.key) return;
    this.key = key;
    const g = this.canvas.getContext("2d"), w = this.canvas.width / this.cols, h = this.canvas.height / this.rows;
    g.fillStyle = "#1b1b1f"; g.fillRect(0, 0, this.canvas.width, this.canvas.height);
    g.font = `600 ${this.font}px system-ui, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle";
    this.items.forEach((b, i) => {
      if (b.gone && b.gone()) return;
      const x = i % this.cols * w, y = Math.floor(i / this.cols) * h, dim = b.dim && b.dim(), on = b.on && b.on();
      g.fillStyle = dim ? "#26262a" : on ? "#b8322b" : xr.hover === b ? "#3d6fe0" : "#3a3a42";
      g.beginPath(); g.roundRect(x + w * 0.04, y + h * 0.08, w * 0.92, h * 0.84, 18); g.fill();
      g.fillStyle = dim ? "#777" : "#fff";
      if (b.icon) { b.icon(g, x + w * 0.04 + h * 0.4, y + h / 2, h * 0.3); g.fillText(label(b), x + w / 2 + h * 0.34, y + h / 2, w * 0.86 - h * 0.76); }
      else g.fillText(label(b), x + w / 2, y + h / 2, w * 0.86);
    });
    this.tex = gpu.canvasTexture(this.canvas, this.tex);
  }
}
function press(b) {
  const now = performance.now();
  if (!b || (b.dim && b.dim()) || now - xr.pressed < 350) return;
  xr.pressed = now; b.act();
}

// ---- places in the room
function settle(pose) {                  // in front of the head, facing it
  const head = V.of(pose.transform.position), up = [0, 1, 0];
  let f = V.rot(pose.transform.orientation, [0, 0, -1]); f = V.norm([f[0], 0, f[2]]);
  const r = V.norm(V.cross(f, up)), lean = 35 * Math.PI / 180;
  xr.place = { r, up, f, photo: V.add(head, V.mul(f, 1.2)), panel: V.add(V.add(head, V.mul(f, 0.42)), [0, -0.38, 0]),
    pv: V.norm(V.add(V.mul(up, Math.cos(lean)), V.mul(f, Math.sin(lean)))) };
}
function quads() {
  const { r, up, photo, pv } = xr.place, panel = V.sub(xr.place.panel, V.mul(pv, 0.024)), h = 0.8 * xr.scale, w = h * S.width / S.height, ph = 0.2375;
  const q = xr.q = {
    panel: { c: panel, u: r, v: pv, w: 0.3, h: ph, board: xr.panel },
    handle: { c: V.add(panel, V.mul(pv, ph / 2 + 0.02)), u: r, v: pv, w: 0.18, h: 0.028, tex: xr.grey },
    pages: { c: V.sub(panel, V.mul(r, 0.15 + 0.015 + 0.055)), u: r, v: pv, w: 0.11, h: ph, board: xr.pages },
    label: { c: V.add(photo, [0, -h / 2 - 0.06 - (state.live ? 0.13 * xr.scale : 0), 0]), u: r, v: up, w: 0.8, h: 0.06, tex: xr.labelTex },
    side: { c: V.add(photo, V.mul(r, w * spec.wide / 2 + 0.03 + SIDE_WIDE / 2)), u: r, v: up, w: SIDE_WIDE, h: SIDE_ROW(spec) * xr.side.items.length, board: xr.side },
  };
  if (xr.help) q.guide = { c: V.sub(photo, V.mul(r, w * spec.wide / 2 + 0.03 + 0.27)), u: r, v: up, w: 0.54, h: 0.54 * xr.guide.canvas.height / xr.guide.canvas.width, board: xr.guide };
  const boards = [q.panel, q.pages, q.side, ...(q.guide ? [q.guide] : [])];
  for (const b of boards) b.tex = b.board.tex;
  return [q.handle, q.label, ...boards];
}
function hitQuad(q, o, d) {              // ray against a quad -> { x, y in 0..1, t, p }
  const n = V.cross(q.u, q.v), den = V.dot(d, n);
  if (Math.abs(den) < 1e-6) return null;
  const t = V.dot(V.sub(q.c, o), n) / den, p = V.add(o, V.mul(d, t)), r = V.sub(p, q.c);
  const x = V.dot(r, q.u) / q.w + 0.5, y = 0.5 - V.dot(r, q.v) / q.h;
  return t >= 0 && x >= 0 && x <= 1 && y >= 0 && y <= 1 ? { x, y, t, p } : null;
}
/** Scan camera frame -> room: the plane through the turntable axis is the picture's plane. */
function roomMatrix() {
  const { r, up, f, photo } = xr.place, s = 0.4 * xr.scale, D = lensDistance(), at = V.sub(photo, V.mul(f, D * s));
  return new Float32Array([...V.mul(r, s), 0, ...V.mul(up, -s), 0, ...V.mul(f, s), 0, ...at, 1]);
}
function caption() {
  const part = loaded(), Y = S.layers[state.layer], a = spec.grid ? ((state.angle + 540) % 360) - 180 : ((state.angle % 360) + 360) % 360;
  const what = state.live ? `${NAMES[state.layer]}, live   ${a.toFixed(0)}°   ${state.elev.toFixed(0)}° up`
    : spec.grid ? `${NAMES[state.layer]}   nearest of ${S.hAngles.length} × ${Y.vframes}   depth ${xr.reach.toFixed(1)}`
    : `${NAMES[state.layer]}   ${a.toFixed(0)}°   ${Y.vAngles[rowOf(state.layer, viewElev())]}° up   depth ${xr.depth.toFixed(0)}°`;
  const t = `${what}   ${xr.fps} fps   ✥ move` + (part < 0.999 && !state.live ? `   ${Math.floor(part * 100)}%` : "");
  if (t === xr.caption) return;
  xr.caption = t;
  const c = xr.labelCanvas, g = c.getContext("2d");
  g.fillStyle = "#222"; g.fillRect(0, 0, c.width, c.height);
  g.fillStyle = "#eee"; g.font = "38px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(t, c.width / 2, c.height / 2, c.width * 0.96);
  xr.labelTex = gpu.canvasTexture(c, xr.labelTex);
}

// ---- the sun, to be picked up
const holder = () => [...xr.drags].find(([, d]) => d.sun);                   // [the hand that carries it, ...]
/** Where the sun hangs while no hand carries it: where it was let go, else beside the flower, never in front of it, on the side its light comes from. */
function sunPlace() {
  if (xr.sunAt) return xr.sunAt;
  const { r, up, f, photo } = xr.place, [x, y, z] = state.sun, l = Math.hypot(x, y), o = l > 0.1 ? [x / l * 0.35, y / l * 0.35, z * 0.1] : [0, -0.35, z * 0.1];
  return V.add(photo, V.add(V.add(V.mul(r, o[0]), V.mul(up, -o[1])), V.mul(f, o[2])));
}
/** Hands: only the right one takes the sun, the left one turns the flower. Controllers: either. */
const mayHold = src => !src.hand || src.handedness === "right";
/** Does this hand reach for the sun, by pointing at it or by touching it? */
function atSun(src, frame) {
  if (!mayHold(src) || !hasSun(state.layer) || !state.sun || xr.torch || holder()) return false;
  const at = sunPlace(), rp = frame.getPose(src.targetRaySpace, xr.space), gp = frame.getPose(src.gripSpace || src.targetRaySpace, xr.space);
  if (gp && Math.hypot(...V.sub(V.of(gp.transform.position), at)) < 0.12) return true;
  if (!rp) return false;
  const to = V.sub(at, V.of(rp.transform.position)), d = V.rot(rp.transform.orientation, [0, 0, -1]), t = V.dot(to, d);
  return t > 0 && Math.hypot(...V.sub(to, V.mul(d, t))) < 0.055;
}
/** The sun and what to do with it, written where it is needed: beside the sun, or beside each free hand that may take it once "Sun in hand" is on. */
function sunQuads(frame) {
  if (!hasSun(state.layer) || !state.sun) return [];
  const { r, up } = xr.place, list = [], held = holder();
  const icon = (c, size, lit) => list.push({ c, u: r, v: up, w: size, h: size, tex: lit ? xr.sunTex : xr.dimSunTex });
  const text = (c, src, what, w = 0.24) => { const t = `${src && src.hand ? "Right hand: pinch" : "Pull the trigger"} ${what}`, tex = hint(t); list.push({ c, u: r, v: up, w, h: w * 96 / 640, tex }); };
  if (held) icon(xr.sunAt || sunPlace(), 0.1, true);
  else if (!xr.torch) {
    const at = sunPlace(), reach = [...xr.session.inputSources].find(s => atSun(s, frame));
    icon(at, reach ? 0.12 : 0.09, true); text(V.sub(at, V.mul(up, 0.085)), reach || { hand: xr.device === "hands" }, "to take the sun", 0.3);
  }
  if (xr.torch) for (const src of xr.session.inputSources) {
    if (!mayHold(src)) continue;
    const p = (!held || held[0] !== src) && frame.getPose(src.gripSpace || src.targetRaySpace, xr.space);
    if (!p) continue;
    const c = V.add(V.of(p.transform.position), V.mul(up, 0.11));
    if (!held) icon(c, 0.06, false);
    if (!held) text(V.add(c, V.mul(up, 0.05)), src, "to activate the sun", 0.17);
  }
  return list;
}
function hint(t) {
  if (!xr.hints.has(t)) xr.hints.set(t, gpu.canvasTexture(hintCanvas(t)));
  return xr.hints.get(t);
}

// ---- hands and controllers
const joint = (frame, hand, name) => { const j = hand.get(name), p = j && frame.getJointPose(j, xr.space); return p ? V.of(p.transform.position) : null; };
const buttonsUnder = (o, d) => {         // the nearest thing a ray meets
  let best = null;
  for (const [name, q] of Object.entries(xr.q)) { const hit = hitQuad(q, o, d); if (hit && (!best || hit.t < best.hit.t)) best = { name, q, hit }; }
  if (best && best.q.board) best.button = best.q.board.items[best.q.board.at(best.hit)] || null;
  return best;
};
function input(frame, dt) {
  xr.hover = null; xr.dots = []; xr.cursors = [];
  const sources = [...xr.session.inputSources], hands = sources.some(s => s.hand), pads = sources.some(s => !s.hand && s.gamepad);
  if (hands !== pads) xr.device = hands ? "hands" : "controllers";            // (both at once, or neither: as it was)
  for (const src of sources) {
    const rp = frame.getPose(src.targetRaySpace, xr.space);
    if (rp) {
      const b = buttonsUnder(V.of(rp.transform.position), V.rot(rp.transform.orientation, [0, 0, -1]));
      if (b) { xr.cursors.push(V.sub(b.hit.p, V.mul(V.rot(rp.transform.orientation, [0, 0, -1]), 0.003))); if (b.button) xr.hover = b.button; }
    }
    if (src.hand) {
      for (const j of src.hand.values()) { const p = frame.getJointPose(j, xr.space); if (p) xr.dots.push(V.of(p.transform.position)); }
      const tip = joint(frame, src.hand, "index-finger-tip"), was = xr.pokes.get(src.handedness) ?? 1;   // a fingertip through the panel
      if (tip) {
        const n = V.cross(xr.q.panel.u, xr.q.panel.v), s = V.dot(V.sub(tip, xr.q.panel.c), n);
        let b = null;
        for (const q of [xr.q.panel, xr.q.pages]) { const hit = hitQuad(q, tip, V.mul(n, -1)) || hitQuad(q, tip, n); b = b || (hit && q.board.items[q.board.at(hit)]); }
        if (b && s < 0.05) xr.hover = b;
        if (b && was > 0.008 && s <= 0.008 && s > -0.05) press(b);
        xr.pokes.set(src.handedness, s);
      }
    } else if (src.gamepad) {
      const gp = src.gamepad, [x, y] = gp.axes.length >= 4 ? [gp.axes[2], gp.axes[3]] : [gp.axes[0] || 0, gp.axes[1] || 0];
      if (Math.abs(x) > 0.15) turnBy(x * dt * 90 * pace());
      if (Math.abs(y) > 0.15) { xr.tilted = true; tiltTo(state.elev - y * dt * 40 * Math.min(1, 2 * pace())); }
      const click = (i, fn) => { const k = src.handedness + i, now = !!(gp.buttons[i] && gp.buttons[i].pressed); if (now && !xr.down.get(k)) fn(); xr.down.set(k, now); };
      click(3, () => show(wanted().layer, !wanted().live));                  // stick pressed: live 3D or pictures
      click(4, () => nextLayer(1));                                          // A, X
      click(5, () => { if (!live()) xr.swap = !xr.swap; });                  // B, Y
    }
  }
  const place = src => { const p = frame.getPose(src.gripSpace || src.targetRaySpace, xr.space); return p && V.of(p.transform.position); };
  for (const [src, m] of xr.moves) { const p = place(src); if (p) xr.place[m.what] = V.add(p, m.offset); }
  const held = [...xr.drags].map(([src, d]) => [d, place(src)]).filter(x => x[1]);
  const sun = held.find(([d]) => d.sun);
  if (sun) {                             // the sun shines from where the hand is, from three times as far off to every side
    held.splice(held.indexOf(sun), 1);
    const o = V.sub(sun[1], xr.place.photo), { r, up, f } = xr.place;
    xr.sunAt = V.add(sun[1], V.mul(up, 0.07));
    if (hasSun(state.layer)) setSun([V.dot(o, r) * 3, -V.dot(o, up) * 3, V.dot(o, f)]);
  }
  if (held.length >= 2) {                // both hands: pull apart to enlarge
    const gap = Math.hypot(...V.sub(held[0][1], held[1][1]));
    if (!xr.pull) xr.pull = { gap: Math.max(0.05, gap), scale: xr.scale };
    if (Math.abs(gap - xr.pull.gap) > 0.03) size(xr.pull.scale * gap / xr.pull.gap);
  } else {
    xr.pull = null;
    if (held.length === 1) {             // one hand: turn and tilt
      const [d, p] = held[0];
      if (!d.start) Object.assign(d, { start: p, angle: state.angle, elev: state.elev });
      const m = V.sub(p, d.start);
      turnTo(d.angle + V.dot(m, xr.place.r) / 0.5 * SPAN * pace());
      if (Math.abs(m[1]) > 0.01) tiltTo(d.elev - m[1] / 0.5 * 95 * Math.min(1, 2 * pace()));
    }
  }
  if (xr.spin && !held.length && !isField(state.layer)) turnBy(30 * dt);
}
function selectStart(e) {
  if (!xr.q) return;
  const src = e.inputSource, rp = e.frame.getPose(src.targetRaySpace, xr.space);
  if (atSun(src, e.frame)) { grab(src, true); return; }
  if (rp) {
    const b = buttonsUnder(V.of(rp.transform.position), V.rot(rp.transform.orientation, [0, 0, -1]));
    if (b) {
      const what = { handle: "panel", label: "photo" }[b.name], gp = e.frame.getPose(src.gripSpace || src.targetRaySpace, xr.space);
      if (what && gp) xr.moves.set(src, { what, offset: V.sub(xr.place[what], V.of(gp.transform.position)) });
      else press(b.button);
      return;
    }
  }
  grab(src, mayHold(src) && xr.torch && hasSun(state.layer) && !holder());    // one hand has the sun, the other one turns the flower
}
function grab(src, sun = false) { if (!xr.drags.has(src) && !xr.moves.has(src)) { xr.drags.set(src, { sun }); xr.pull = null; } }
function release(e) {
  xr.moves.delete(e.inputSource);
  if (!xr.drags.delete(e.inputSource)) return;
  for (const d of xr.drags.values()) d.start = null;                         // the other hand goes on from here
  plan();
}

// ---- one frame
function vrFrame(now, frame) {
  const s = frame.session;
  s.requestAnimationFrame(vrFrame);
  const dt = tick(now), pose = frame.getViewerPose(xr.space), gl = gpu.gl, out = s.renderState.baseLayer;
  if (now - xr.second > 1000) { xr.fps = Math.round(xr.count * 1000 / (now - xr.second)); xr.second = now; xr.count = 0; }
  xr.count++;
  uploadSome(2);
  if (state.live) prepareSun();
  gl.bindFramebuffer(gl.FRAMEBUFFER, out.framebuffer);
  gl.enable(gl.DEPTH_TEST); gl.clearColor(...ground()); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (!pose) return;
  if (!xr.place) { if (++xr.wait < 30 && !xr.now) return; settle(pose); }    // the first head positions can be off
  quads();
  input(frame, dt);
  if (!xr.place) return;                 // Recenter was pressed
  // Pictures follow the head: sideways to the next photographs, up and down to the next ring. The live flower needs
  // none of this, it simply stands there.
  xr.headAngle = xr.headElev = 0;
  if (!state.live && xr.head && !spec.grid) {
    const { r, up, f, photo } = xr.place, d = V.sub(V.of(pose.transform.position), photo), off = Math.max(0.2, -V.dot(d, f));
    if (S.layers[state.layer].vframes > 1) xr.headElev = Math.atan2(V.dot(d, up), off) * 180 / Math.PI;
    const a = Math.atan2(V.dot(d, r), off) * 180 / Math.PI * widen() * (xr.head === 2 ? -1 : 1);
    xr.headAngle = Math.max(-24 * STEP, Math.min(24 * STEP, a));
  }
  state.headElev = xr.headElev;
  if (!state.live && rowOf(state.layer, viewElev()) !== xr.row) { xr.row = rowOf(state.layer, viewElev()); plan(); }
  for (const b of [xr.panel, xr.side, xr.pages]) b.refresh();
  if (xr.help) xr.guide.refresh(xr, gpu);
  caption();
  const list = quads(), { r, up } = xr.place;
  for (const c of xr.dots) list.push({ c, u: r, v: up, w: 0.007, h: 0.007, tex: xr.blue });
  for (const c of xr.cursors) list.push({ c, u: r, v: up, w: 0.012, h: 0.012, tex: xr.white });
  list.push(...sunQuads(frame));
  gpu.setQuads(list);
  const room = roomMatrix(), here = gpu.live ? M4.mul(room, liveMatrix(state.layer)) : null, M = state.live ? here : null;
  if (M && state.layer === SPLAT) sortSplats(M4.mul(pose.transform.inverse.matrix, M));
  if (M && state.layer === SUN_SPLAT) sortSunSplats(M4.mul(pose.transform.inverse.matrix, M));
  const pics = state.live || (spec.grid && !here) ? null : !spec.grid ? eyePictures()
    : gridPictures(pose.views.map(v => V.of(v.transform.position)), here);
  pose.views.forEach((view, i) => {
    const vp = out.getViewport(view), eye = view.eye === "right" ? 1 : view.eye === "left" ? 0 : Math.min(i, 1);
    const Vm = view.transform.inverse.matrix, VP = M4.mul(view.projectionMatrix, Vm);
    gl.viewport(vp.x, vp.y, vp.width, vp.height);
    gpu.drawQuads(VP);
    if (M && isField(state.layer)) xr.field = drawField(VP, M4.mul(Vm, M), M);
    else if (M) drawLayer(view.projectionMatrix, Vm, M, [vp.width, vp.height], room, { from: 1.2 / (0.4 * xr.scale), cut: spec.cut });
    else if (pics && spec.grid) drawGrid(pics, Math.min(i, pics.cols.length - 1), VP, here);
    else if (pics) gpu.drawPicture(pics.store, pics.cols[eye], M4.mul(VP, room), lensDistance(), eyeRoll(pics.cols[eye], pics.row));
  });
  xr.pics = pics; xr.frames++;
}

async function enter(button, scale) {
  if (xr) { xr.session.end(); return; }
  const session = await navigator.xr.requestSession("immersive-vr", { optionalFeatures: ["local-floor", "hand-tracking"] }), gl = gpu.gl;
  await gl.makeXRCompatible();
  xr = window.app.xr = { session, space: null, place: null, q: null, wait: 0, now: false, scale: 1, spin: false, hover: null, pressed: 0,
    swap: !spec.grid, torch: false, sunAt: null, device: "controllers", help: true, hints: new Map(), head: 2, depth: 3 * STEP, reach: 0.6, headAngle: 0, headElev: 0,         // eyes swapped (the yellow flower: not), head tracking reversed: as the other viewers start
    drags: new Map(), moves: new Map(), pokes: new Map(), down: new Map(), pull: null, dots: [], cursors: [], fps: 0, second: 0, count: 0, frames: 0,
    panel: new Board(panel(), 4, 250, 118), side: new Board(side(), 1, 640, Math.round(640 * SIDE_ROW(spec) / SIDE_WIDE), 60), pages: new Board(pages(), 1, 330, 119),
    guide: new Guide(spec.grid), sunTex: gpu.canvasTexture(sunCanvas(true)), dimSunTex: gpu.canvasTexture(sunCanvas(false)),
    labelCanvas: Object.assign(document.createElement("canvas"), { width: 1280, height: 96 }), labelTex: null, caption: "",
    grey: gpu.colourTexture([110, 110, 120]), blue: gpu.colourTexture([90, 220, 255]), white: gpu.colourTexture([255, 255, 255]) };
  const layer = new XRWebGLLayer(session, gl, { antialias: true, framebufferScaleFactor: scale });
  if ("fixedFoveation" in layer) layer.fixedFoveation = 0.3;
  session.updateRenderState({ baseLayer: layer, depthNear: 0.05, depthFar: 30 });
  xr.space = await session.requestReferenceSpace("local-floor").catch(() => session.requestReferenceSpace("local"));
  if (session.updateTargetFrameRate && session.supportedFrameRates) {
    const rates = [...session.supportedFrameRates].filter(r => r <= 90);
    if (rates.length) session.updateTargetFrameRate(Math.max(...rates)).catch(() => {});
  }
  session.addEventListener("selectstart", selectStart); session.addEventListener("selectend", release);
  session.addEventListener("squeezestart", e => grab(e.inputSource)); session.addEventListener("squeezeend", release);
  session.addEventListener("end", () => { xr = window.app.xr = null; button.textContent = "Enter VR"; state.paper = paper; resume(); mark(); });
  button.textContent = "Exit VR";
  const paper = state.paper;
  state.xr = xr; if (!wanted().live) show(wanted().layer, true);     // live in the headset, wherever there is a live form
  state.paper = false;   // a flower in the room; the sheet is a button away
  tiltTo(state.elev);                     // the page lets the flower turn right over, the headset does not
  session.requestAnimationFrame(vrFrame);
}
export async function startVR(button, scale) {
  if (!navigator.xr || !await navigator.xr.isSessionSupported("immersive-vr").catch(() => false)) return;
  const go = () => enter(button, scale).catch(e => { console.error(e); alert("Could not start VR: " + e.message); });
  button.parentElement.hidden = false; button.onclick = go;
  navigator.xr.addEventListener("sessiongranted", go);
}
