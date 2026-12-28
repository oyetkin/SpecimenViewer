// The purple flower: the scan as photographs, the model in three layers, each as pictures (every scan step, on 19 heights)
// and as a live 3D object, and the Gaussian splat trained on the photographs, live only.
// The yellow flower (?flower=yellow): photographed from 17 x 17 places straight above, so its pictures lie on the paper and
// each view gets the one taken nearest to it; the model live in three layers; and the light field: the same photographs looked up
// through the depth found in them, so that they too can be seen live from places in between and a little beyond.
// Its "clean" layers show the same flower with the light and the shadows of the photographs taken out (relighting/yellow_flower/):
// the model in soft light, a Gaussian splat that is lit here by a lamp that stands in the room, and the light field of the clean photographs.
// Its "sunlit" layers have a sun that can be moved, and the shadows it casts (sun.js).
import { Gpu, M4, specimenMatrix } from "./gpu.js";
import { SunFlower } from "./sun.js";
import { startVR } from "./vr.js";

const $ = id => document.getElementById(id);
const canvas = $("view"), query = new URLSearchParams(location.search);
/** What differs between the flowers. pics, live: which layers come in that form. low, high: how far it tilts live in VR.
 *  wide: how far the panel moves aside. cut: a live model ends this far below its middle in VR. */
const FLOWERS = {
  purple: { title: "Purple flower", data: "data/", pics: [1, 1, 1, 1, 0], live: [0, 1, 1, 1, 1], angle: 178, elev: 20, low: -15, high: 90, wide: 1, cut: 1 },
  yellow: { title: "Yellow flower", data: "yellow/", pics: [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0], live: [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], angle: 0, elev: 0, low: -90, high: 90, wide: 1.45, cut: 99, grid: true },
};
const flowerName = query.get("flower") === "yellow" ? "yellow" : "purple";
export const spec = FLOWERS[flowerName];
export const NAMES = ["Real scan", "Blender render", "Wireframe", "Point cloud", ...(spec.grid ? ["Light field", "Clean model", "Clean splat", "Clean light field", "Sunlit model", "Sunlit splat", "Sunlit light field"] : ["Gaussian splat"])];
export const SCAN = 0, SPLAT = spec.grid ? 6 : 4, FIELD = spec.grid ? 4 : -1, CLEAN = spec.grid ? 5 : -1, CLEAN_FIELD = spec.grid ? 7 : -1, SUNLIT = spec.grid ? 8 : -1, SUN_SPLAT = SUNLIT + 1, SUN_FIELD = spec.grid ? 10 : -1;
export const isField = layer => spec.grid && (layer === FIELD || layer === CLEAN_FIELD || layer === SUN_FIELD);
/** Light on the clean splat: lamps in the room, [azimuth (0 = from the viewer, 90 = from the right), height, strength, sharpness], light from all sides, depth of shadows. */
export const LIGHTS = [
  { t: "Soft light", lamps: [[-40, 50, 1.5, 6]], fill: 0.5, shadows: 0.6 }, { t: "Lamp left", lamps: [[-80, 25, 3, 30]], fill: 0.2, shadows: 1 },
  { t: "Lamp right", lamps: [[80, 25, 3, 30]], fill: 0.2, shadows: 1 }, { t: "Lamp behind", lamps: [[175, 20, 4, 30]], fill: 0.2, shadows: 1 }, { t: "No light" }];
/** The scan is photographs only, the splat and the light field are live only; the yellow flower's lines and points are live only too. */
export const has = (layer, live) => !!(live ? spec.live : spec.pics)[layer];

// ---- what is on show. angle: the scan's turntable angle in degrees; elev: degrees above the scan camera.
export const state = { layer: 1, live: true, angle: 178, elev: 0, zoom: 1, through: true, light: 0, sun: null, paper: true, dirty: true, xr: null, headElev: 0 };   // headElev: added by the head's height in VR
const LOW = spec.low, HIGH = spec.high;  // how far the live flower tilts in VR; on the page it turns right over. The pictures have 0 to 90
const SPLAT_HIGH = 15;                   // the same for the splat, which falls apart further from the height of its photographs
const FIELD_REACH = 25;                  // the light field, either way: beyond, too much shows that no photograph saw
let prefer = true;                       // live or pictures, as last chosen: kept while visiting a layer that has one form only
let glide = null;                        // { layer, live, elev, angle }: on the way to a view that the wanted pictures have
export let S = null, STEP = 1, gpu = null, L = null;
const mod = (a, n) => ((a % n) + n) % n;
export const changed = () => { state.dirty = true; };

export function turnBy(deg) { turnTo(state.angle + deg); }
export function turnTo(a) { state.angle = sideways(state.layer, state.live, mod(a, 360)); changed(); }
/** The nearest angle that can be shown: the yellow flower's pictures cover only a few degrees. */
function sideways(layer, live, a) {
  if (live && isField(layer)) return mod(reach(signed(a)), 360);
  if (live || !spec.grid || !S) return a;
  return mod(Math.max(S.hAngles[0], Math.min(S.hAngles.at(-1), signed(a))), 360);
}
const signed = a => mod(a + 180, 360) - 180, reach = a => Math.max(-FIELD_REACH, Math.min(FIELD_REACH, a));
/** The light field turns slowly: its whole range is a sixth of what one drag turns the others. */
export const pace = () => state.live && isField(state.layer) ? 0.15 : 1;
/** The nearest tilt that a layer can show. */
function within(layer, live, e) {
  if (live && isField(layer)) return reach(signed(e));
  if (live && !state.xr) return mod(e + 180, 360) - 180;
  if (live) return Math.max(LOW, Math.min(layer === SPLAT && !spec.grid ? SPLAT_HIGH : HIGH, e));
  if (spec.grid) return S ? Math.max(S.layers[layer].vAngles[0], Math.min(S.layers[layer].vAngles.at(-1), e)) : e;
  return S && S.layers[layer].vframes === 1 ? 0 : Math.max(0, Math.min(HIGH, e));
}
export function tiltTo(e) {
  glide = null;
  state.elev = within(state.layer, state.live, e);
  changed();
}
/** Show a layer, as pictures or live if that is asked for. If it lacks the current height, go there first, then switch. */
export function show(layer, live = prefer) {
  if (has(layer, live)) prefer = live; else live = !live;
  const goal = within(layer, live, state.elev), angle = sideways(layer, live, state.angle);
  glide = Math.abs(goal - state.elev) > 0.5 || Math.abs(signed(angle - state.angle)) > 0.5 ? { layer, live, elev: goal, angle } : null;
  if (!glide) Object.assign(state, { layer, live, elev: goal, angle });
  mark(); changed(); plan();
}
function stepGlide(dt) {
  if (!glide) return;
  if (glide.angle !== undefined && !spec.grid) glide.angle = state.angle;   // (pictures all the way round: only the height matters)
  const d = glide.elev - state.elev, a = signed(glide.angle - state.angle), most = 120 * dt;
  state.elev += Math.max(-most, Math.min(most, d)); state.angle = mod(state.angle + Math.max(-most, Math.min(most, a)), 360);
  if (Math.abs(d) <= most && Math.abs(a) <= most) { const g = glide; glide = null; Object.assign(state, g); mark(); plan(); }
  changed();
}
export const wanted = () => glide || state;
/** Seeing through the surfaces: only for lines and points, and only live, since the pictures are finished drawings. */
export const lined = layer => layer === 2 || layer === 3;
export const canSeeThrough = () => lined(wanted().layer) && wanted().live;
export function seeThrough(on) { state.through = on; mark(); changed(); }
/** The next light on the clean splat, or light number i. */
export const canLight = () => spec.grid && wanted().layer === SPLAT;
export function nextLight(i = state.light + 1) { state.light = (i + LIGHTS.length) % LIGHTS.length; mark(); changed(); }

/** The sun of the sunlit layers: a direction in the room (x right, y down, z away), so the flower turns under it. */
export const hasSun = (l = wanted().layer) => spec.grid && l >= SUNLIT;
export function setSun(v) { const l = Math.hypot(...v); if (l > 1e-6) { state.sun = v.map(x => x / l); mark(); changed(); } }
export const photoSun = () => { if (sunny) setSun(sunny.home); };
/** The sheet can be left out of whatever is drawn live; in the photographs it is part of the picture, and two clean layers have none. */
export const hasPaper = () => spec.grid && wanted().live && !lined(wanted().layer) && wanted().layer !== SPLAT && wanted().layer !== CLEAN;
export function showPaper(on) { state.paper = on; mark(); changed(); }
let sunny = null;
/** The shadows, before anything else of a frame is drawn. */
export function prepareSun() {
  if (!sunny || !hasSun(state.layer)) return;
  sunny.prepare(state.sun, liveMatrix(state.layer), state.paper || state.layer === SUN_FIELD);
  if (state.layer === SUN_FIELD) sunny.prepareField(S.places[8][8].to);
}

// ---- pictures: columns are scan steps, rows are heights
export const stepCount = () => S.hAngles.length;
export function column(angle) {          // the photograph nearest to an angle (the scan stops a few steps short of a turn)
  if (spec.grid) return nearest(S.hAngles, signed(angle));
  const n = stepCount(), turn = 360 / STEP;
  let c = Math.round(mod(angle, 360) / STEP);
  if (c >= n) c = turn - c < c - (n - 1) ? 0 : n - 1;
  return c;
}
const nearest = (v, x) => v.reduce((b, a, i) => Math.abs(a - x) < Math.abs(v[b] - x) ? i : b, 0);
export const rowOf = (layer, elev) => nearest(S.layers[layer].vAngles, elev);

// Every ring is one job: fetch the file, unpack it in a worker, put its pictures on the graphics chip. All rings are
// loaded at launch, nearest first, and stay there; only where the memory budget is smaller do far rings make room.
const UA = navigator.userAgent, HEADSET = /OculusBrowser|Quest/i.test(UA);
const PHONE = !HEADSET && (/Android|iPhone|iPad|Mobile/i.test(UA) || (/Mac/.test(navigator.platform) && navigator.maxTouchPoints > 1));
const CRASHES = (() => {                 // how often this tab has died with the page open: each time, half the memory
  try {
    const s = sessionStorage, open = "multimodal-open", count = "multimodal-crashes";
    const n = (+s.getItem(count) || 0) + (s.getItem(open) ? 1 : 0), set = on => on ? s.setItem(open, "1") : s.removeItem(open);
    s.setItem(count, n); set(true);
    addEventListener("pagehide", () => set(false)); addEventListener("pageshow", () => set(true));
    document.addEventListener("visibilitychange", () => set(!document.hidden || !!state.xr));
    return Math.min(n, 3);
  } catch (e) { return 0; }
})();
const BUDGET = (+query.get("mb") || (HEADSET ? 1500 : PHONE ? 160 : (navigator.deviceMemory || 4) >= 8 ? 2600 : 1000)) * 1e6 / 2 ** CRASHES;
const WORKERS = PHONE ? 2 : 4, DOWNLOADS = PHONE ? 1 : 3;
const rings = [], workers = [], uploads = [];
let settled = false;

function setupRings() {
  S.layers.forEach((Y, l) => {
    if (!Y.rows.length) return;          // live only
    const block = Y.kind === "ktx2", fmt = block ? gpu.blockFormat(Y.block, S.width, S.height) : null;
    if (!block) Y.paletteTex = gpu.paletteTexture(Y.palette);
    Y.rows.forEach((url, r) => rings.push({ l, r, url, fmt, Y, id: rings.length, state: "idle", tries: 0, store: null, got: 0,
      guess: block ? fmt.bytes * Y.hframes : Y.tileBytes }));
  });
  for (let i = 0; i < WORKERS; i++) {
    const w = new Worker("pictures.js");
    w.load = 0;
    w.onmessage = e => fromWorker(w, e.data);
    workers.push(w);
  }
}
function cost(q) {                       // smaller = loaded earlier, dropped later
  const w = wanted(), d = Math.abs(q.r - rowOf(q.l, state.elev + state.headElev));
  if (q.l === w.layer || (w.layer === FIELD && q.l === SCAN) || (w.layer === SUN_FIELD && q.l === CLEAN_FIELD)) return d <= 2 ? d : 10 + d;
  return d === 0 ? 0.5 + q.l / 10 : 100 + d + q.l / 10;
}
export function plan() {
  if (!S || (PHONE && wanted().live && !isField(wanted().layer))) return;
  const order = rings.map(q => [cost(q), q]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
  let room = BUDGET;
  const keep = new Set();
  for (const q of order) { room -= q.state === "ready" ? q.store.bytes : q.guess; if (room < 0 && keep.size) break; keep.add(q); }
  let waiting = 0, busy = rings.filter(q => q.state === "fetching" || q.state === "unpacking").length;
  for (const q of order) if (keep.has(q)) {
    if (q.state === "idle" && q.tries < 4) { if (busy < DOWNLOADS + 1) { busy++; load(q); } else waiting++; }
  }
  for (const q of order) if (!keep.has(q)) drop(q);
  settled = !waiting && !busy;
}
function drop(q) {
  if (q.state === "idle" || q.state === "fetching") return;
  if (q.worker) { q.worker.postMessage({ id: q.id, stop: true }); }
  if (q.store) gpu.dropStore(q.store);
  q.run++;
  Object.assign(q, { store: null, got: 0, state: "idle" });
}
async function load(q) {
  q.state = "fetching"; q.run = (q.run || 0) + 1;
  const run = q.run;
  try {
    const res = await fetch(q.url);
    if (!res.ok) throw new Error(`${q.url}: ${res.status}`);
    const bytes = await res.arrayBuffer();
    if (q.run !== run) return;
    const { Y } = q, w = workers.reduce((a, b) => b.load < a.load ? b : a);
    w.load++; q.worker = w; q.state = "unpacking";
    q.store = q.fmt ? gpu.blockStore(q.fmt, S.width, S.height, Y.hframes) : gpu.tileStore(Y.paletteTex, S.width, S.height, Y.hframes);
    w.postMessage({ id: q.id, kind: Y.kind, bytes, count: Y.hframes, from: column(state.angle), credit: 24, layer: q.l,
      format: q.fmt && q.fmt.id, sizes: Y.sizes && Y.sizes[q.r], palette: Y.palette, width: S.width, height: S.height }, [bytes]);
  } catch (e) {
    console.warn(e); q.tries++;
    setTimeout(() => { q.state = "idle"; plan(); }, 1500 * q.tries);
  }
}
function fromWorker(w, d) {
  const q = rings[d.id];
  if (d.out) { uploads.push({ q, i: d.i, out: d.out, store: q.store, w }); return; }
  w.load--; q.worker = null;
  if (d.error) { console.warn(q.url, d.error); q.tries++; }
  if (q.state === "unpacking") q.state = d.error ? "idle" : "ready";
  plan();
}
/** Puts waiting pictures on the graphics chip for at most ms milliseconds, so that no frame is held up. */
export function uploadSome(ms) {
  const end = performance.now() + ms;
  let n = 0;
  while (uploads.length && (n === 0 || performance.now() < end)) {
    const { q, i, out, store, w } = uploads.shift();
    if (store && store === q.store) { gpu.putPicture(store, i, out); q.got++; n++; }
    w.postMessage({ id: q.id, credit: 1 });
  }
  if (n) changed();
}
export function loaded() {               // share of the pictures that are ready, 0..1
  if (!rings.length) return 0;
  let have = 0, all = 0;
  for (const q of rings) { have += q.got; all += q.Y.hframes; }
  return have / all;
}
export const stats = () => ({ loaded: loaded(), settled, bytes: gpu.bytes, waiting: uploads.length,
  rings: rings.map(q => [q.l, q.r, q.state, q.got, q.store ? q.store.bytes : 0]) });

/** The ready pictures nearest to the wanted columns: all in one ring, shifted together. Never blends. */
export function readyPictures(layer, cols, row) {
  const n = stepCount(), Y = S.layers[layer], base = rings.findIndex(q => q.l === layer);
  for (let j = 0; j < 2 * Y.vframes; j++) {
    const dr = j % 2 ? -(j + 1) / 2 : j / 2;
    const q = row + dr >= 0 && row + dr < Y.vframes && rings[base + row + dr];
    if (!q || !q.store) continue;
    if (spec.grid) {                     // no turning on past the ends here: each view takes the nearest one that is ready
      const at = cols.map(c => { let b = -1; for (let k = 0; k < n; k++) if (q.store.have[k] && (b < 0 || Math.abs(k - c) < Math.abs(b - c))) b = k; return b; });
      if (at[0] >= 0) return { store: q.store, cols: at, row: row + dr };
      continue;
    }
    for (let k = 0; k <= 48; k++) {
      const s = k % 2 ? (k + 1) / 2 : -k / 2, at = cols.map(c => mod(c + s, n));
      if (at.every(c => q.store.have[c])) return { store: q.store, cols: at, row: row + dr };
    }
  }
  return null;
}

// ---- where the live flower stands: photograph i has the turntable at (255 - i) steps
export function spinOf(what) {
  if (spec.grid) return -state.angle;
  const last = (stepCount() - 1) * STEP;
  if (what !== SPLAT || spec.grid) return last - state.angle;
  return last - state.angle + (stepCount() - 1) / 2 * (360 / L.splat_rig.per_turn_refined - STEP);   // the splat found its own step
}
export const liveMatrix = what => specimenMatrix(what === SPLAT && !spec.grid ? L.splat_rig : L.rig, spinOf(what), state.elev);
/** The yellow flower's picture on the paper, for a lens and eye VP and the flower's place M. */
export function drawGrid(pic, eye, VP, M) {
  const place = S.places[pic.row][pic.cols[eye]];
  gpu.drawSheet(pic.store, pic.cols[eye], M4.mul(VP, M), place, S.plane);
}
/** The light field for an eye: the ready photograph taken nearest to its direction, looked up through the flower's depth. */
export function drawField(VP, VM, M) {
  const sun = state.layer === SUN_FIELD, own = sun || state.layer === CLEAN_FIELD, from = own ? CLEAN_FIELD : SCAN;
  if (!gpu.fields[own ? 1 : 0] || (sun && !sunny)) return;
  const p = M4.apply(M4.rigidInverse(VM), [0, 0, 0]), h = -Math.atan2(p[0], -p[2]) * 180 / Math.PI, v = Math.atan2(-p[1], Math.hypot(p[0], p[2])) * 180 / Math.PI;
  let best = 1e9, at = null;
  for (const q of rings) if (q.l === from && q.store) S.places[q.r].forEach((o, c) => {
    const d = Math.hypot(o.h - h, o.v - v);
    if (d < best && q.store.have[c]) { best = d; at = { store: q.store, row: q.r, col: c }; }
  });
  if (!at) return;
  if (sun) sunny.drawField(gpu.fields[1], at.store, at.col, M4.mul(VP, M), S.places[at.row][at.col].to, state.paper);
  else gpu.drawField(own ? 1 : 0, at.store, at.col, at.row * stepCount() + at.col, M4.mul(VP, M), S.places[at.row][at.col].to, state.paper);
  return at;
}
/** A live layer for one eye, but for the light fields. */
export function drawLayer(P, V, M, view, room, more) {
  const l = state.layer, clean = spec.grid && l >= CLEAN;
  if (hasSun(l)) { if (sunny) l === SUNLIT ? sunny.draw(P, V, M, state.paper) : sunny.drawSplats(P, V, M, view, state.paper); return; }
  gpu.drawLive(l === CLEAN ? 1 : l === SPLAT ? 4 : l, P, V, M, spinOf(l), view, room, lensDistance(), { ...more, set: clean ? "clean" : "live", through: state.through, paper: state.paper });
}
export const lensDistance = () => 1 / Math.tan(L.rig.fov_deg * Math.PI / 360);

let sunSorter = null, sunSorting = false, sunFor = null;
/** The same for the sunlit splats: only their order, their light is worked out as they are drawn. */
export function sortSunSplats(VM) {
  if (!sunSorter || sunSorting) return;
  const inv = M4.rigidInverse(VM), eye = M4.apply(inv, [0, 0, 0]), f = M4.apply(inv, [0, 0, -1]).map((v, i) => v - eye[i]), l = Math.hypot(...f), forward = f.map(v => v / l);
  if (sunFor && forward.every((v, i) => Math.abs(v - sunFor[i]) < 0.008)) return;
  sunSorting = true; sunFor = forward; sunSorter.postMessage({ forward });
}
let sorter = null, sorting = false, lastSort = null;
/** Keeps the splats in depth order for an eye position given in the splat's own frame. */
export function sortSplats(VM, M) {
  if (!sorter || sorting) return;
  const inv = M4.rigidInverse(VM), eye = M4.apply(inv, [0, 0, 0]), f = M4.apply(inv, [0, 0, -1]).map((v, i) => v - eye[i]);
  const l = Math.hypot(...f), forward = f.map(v => v / l), dir = eye.map((v, i) => v / Math.hypot(...eye));
  const same = lastSort && forward.every((v, i) => Math.abs(v - lastSort.forward[i]) < 0.008) && dir.every((v, i) => Math.abs(v - lastSort.dir[i]) < 0.008);
  if (spec.grid) {                       // lit here: the flower turns under a lamp that stands still in the room
    const w = specimenMatrix(L.rig, spinOf(SPLAT), state.elev), turned = [0, 1, 2, 4, 5, 6, 8, 9, 10].map(i => w[i]);
    if (same && lastSort.light === state.light && turned.every((v, i) => Math.abs(v - lastSort.turned[i]) < 0.015)) return;
    sorting = true; lastSort = { forward, dir, light: state.light, turned };
    sorter.postMessage({ eye, forward, turned, light: LIGHTS[state.light] });
    return;
  }
  if (same) return;
  sorting = true; lastSort = { forward, dir };
  sorter.postMessage({ eye, forward });
}

// ---- the page's own view: exactly the scan camera, so pictures and live flower coincide
const FLIP = new Float32Array([1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]);     // x right, y down, z away -> WebGL's eye frame
/** Lines and points stand on black, as in their pictures. */
export const ground = () => lined(state.layer) ? [0, 0, 0, 1] : [0.09, 0.09, 0.1, 1];
const ONE = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
function draw() {
  if (state.live) prepareSun();
  const gl = gpu.gl, dpr = Math.min(3, devicePixelRatio || 1), w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h);
  gl.clearColor(...ground()); gl.enable(gl.DEPTH_TEST); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const D = L ? lensDistance() : 10.385, ph = pictureHeight() * dpr, n = spec.grid ? 0.5 : 2, f = 40;
  const P = new Float32Array([D * ph / w, 0, 0, 0, 0, D * ph / h, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0]);
  if (state.live) {
    if (!gpu.live) return;
    const M = liveMatrix(state.layer);
    if (isField(state.layer)) { drawField(M4.mul(P, FLIP), M4.mul(FLIP, M), M); return; }
    if (state.layer === SPLAT) sortSplats(M4.mul(FLIP, M));
    if (state.layer === SUN_SPLAT) sortSunSplats(M4.mul(FLIP, M));
    drawLayer(P, FLIP, M, [w, h], ONE, {});
  } else if (S) {
    const pic = readyPictures(state.layer, [column(state.angle)], rowOf(state.layer, state.elev));
    if (pic && spec.grid) {              // stand exactly where the photo was taken
      const at = S.places[pic.row][pic.cols[0]];
      drawGrid(pic, 0, M4.mul(P, FLIP), specimenMatrix(L.rig, -at.h, at.v));
    } else if (pic) gpu.drawPicture(pic.store, pic.cols[0], M4.mul(P, FLIP), D);
  }
}
const pictureHeight = () => Math.min(innerHeight, innerWidth * 4 / 3) * state.zoom;

let lastHud = "";
function hud() {
  const Y = S && S.layers[state.layer], a = spec.grid ? signed(state.angle) : mod(state.angle, 360), part = loaded();
  let t = state.live ? `${NAMES[state.layer]}, live   ${a.toFixed(1)}°   tilt ${state.elev.toFixed(0)}°`
    : spec.grid ? `${NAMES[state.layer]}   picture ${column(a) + 1} of ${stepCount()} across, ${rowOf(state.layer, state.elev) + 1} of ${Y.vframes} up`
    : `${NAMES[state.layer]}   picture ${column(a) + 1}/${stepCount()}` + (Y.vframes > 1 ? `   ${Y.vAngles[rowOf(state.layer, state.elev)]}° up` : "   one height only");
  if (S && !(PHONE && state.live && !isField(state.layer))) t += settled ? "" : `   pictures ${Math.floor(100 * part)}%`;
  if (t !== lastHud) $("hud").textContent = lastHud = t;
}
export function mark() {
  const w = wanted();
  document.querySelectorAll("#side .layer").forEach((b, i) => { b.classList.toggle("on", i === w.layer); b.setAttribute("aria-pressed", i === w.layer); });
  for (const [id, live] of [["live", true], ["pics", false]]) {
    const b = $(id), on = w.live === live;
    b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); b.disabled = !has(w.layer, live);
  }
  $("see").hidden = !lined(w.layer); $("through").disabled = !canSeeThrough(); $("through").checked = state.through;
  $("sun").hidden = !hasSun(); $("sheet").hidden = !hasPaper(); $("paper").checked = state.paper;
  if (state.sun) {                       // the dial: its middle is the viewer's side, its rim a little behind the flower
    const [x, y, z] = state.sun, far = Math.acos(Math.max(-1, Math.min(1, -z))) / DIAL, l = Math.hypot(x, y) || 1, k = Math.min(1, far) * 50;
    $("knob").setAttribute("cx", x / l * k); $("knob").setAttribute("cy", y / l * k);
  }
  $("light").hidden = !canLight(); $("light").textContent = `Light: ${LIGHTS[state.light].t.toLowerCase()}`;
}

const DIAL = 150 * Math.PI / 180;
function dial() {
  const move = e => {
    const b = $("dial").getBoundingClientRect(), x = (e.clientX - b.left) / b.width * 2 - 1, y = (e.clientY - b.top) / b.height * 2 - 1, r = Math.hypot(x, y) * 1.12, a = Math.min(1, r) * DIAL;
    setSun(r < 0.02 ? [0, 0, -1] : [x / Math.hypot(x, y) * Math.sin(a), y / Math.hypot(x, y) * Math.sin(a), -Math.cos(a)]);
  };
  $("dial").addEventListener("pointerdown", e => { $("dial").setPointerCapture(e.pointerId); move(e); });
  $("dial").addEventListener("pointermove", e => { if ($("dial").hasPointerCapture(e.pointerId)) move(e); });
  $("photosun").onclick = photoSun; $("paper").onchange = e => showPaper(e.target.checked);
}

let last = 0, hashAt = 0;
export function tick(now) {              // what goes on in VR and on the page alike
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  stepGlide(dt);
  return dt;
}
function loop(now) {
  if (state.xr) return;                  // the headset has its own loop
  requestAnimationFrame(loop);
  tick(now);
  uploadSome(6);
  if (!state.dirty) return;
  state.dirty = false;
  draw(); hud();
  if (now - hashAt > 300) { hashAt = now; history.replaceState(null, "", `${location.search}#l=${state.layer}&live=${+state.live}&a=${state.angle.toFixed(1)}&e=${state.elev.toFixed(spec.grid ? 1 : 0)}${state.through ? "" : "&t=0"}${state.light ? `&g=${state.light}` : ""}${hasSun() && state.sun ? `&s=${state.sun.map(v => v.toFixed(2))}` : ""}${spec.grid && !state.paper ? "&p=0" : ""}`); }
}
export function resume() { state.xr = null; state.headElev = 0; changed(); requestAnimationFrame(loop); }

// ---- mouse, touch, keys: a drag across the picture goes once round, as in the other viewers
const fingers = new Map();
let drag = null;
canvas.addEventListener("pointerdown", e => {
  canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, e); canvas.classList.add("dragging"); startDrag();
});
function startDrag() {
  const [a, b] = [...fingers.values()];
  drag = a && { x: a.clientX, y: a.clientY, angle: state.angle, elev: state.elev, zoom: state.zoom, gap: b && Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) };
}
canvas.addEventListener("pointermove", e => {
  if (!fingers.has(e.pointerId)) return;
  fingers.set(e.pointerId, e);
  const [a, b] = [...fingers.values()], h = pictureHeight() / state.zoom, slow = state.live ? Math.max(1, state.zoom) : 1;
  if (b && drag.gap) { zoom(drag.zoom * Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) / drag.gap); return; }
  const small = spec.grid && !state.live ? 0.02 : pace();                         // the yellow flower's pictures cover three degrees
  turnTo(drag.angle + (a.clientX - drag.x) / (h * 0.75) * 355 * small / slow);
  tiltTo(drag.elev + (a.clientY - drag.y) / h * 95 * (small < 0.1 ? 0.04 : small) / slow);
});
for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, e => { fingers.delete(e.pointerId); startDrag(); if (!fingers.size) { canvas.classList.remove("dragging"); plan(); } });
const zoom = z => { state.zoom = Math.max(0.5, Math.min(8, z)); changed(); };
canvas.addEventListener("wheel", e => { e.preventDefault(); zoom(state.zoom * Math.exp(-e.deltaY * 0.0015)); }, { passive: false });
addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.shiftKey ? 5 : 1, up = state.live ? 1 : spec.grid ? STEP : 5;
  if (e.key >= "1" && +e.key <= NAMES.length) show(+e.key - 1);
  else if (e.key === "0" && NAMES.length > 9) show(9);
  else if (e.key === "l" || e.key === "L") show(wanted().layer, !wanted().live);
  else if (e.key === "t" || e.key === "T") { if (canSeeThrough()) seeThrough(!state.through); }
  else if (e.key === "g" || e.key === "G") { if (canLight()) nextLight(); }
  else if (e.key === "ArrowRight") turnBy(STEP * k);
  else if (e.key === "ArrowLeft") turnBy(-STEP * k);
  else if (e.key === "ArrowUp") { tiltTo(state.elev + up * k); plan(); }
  else if (e.key === "ArrowDown") { tiltTo(state.elev - up * k); plan(); }
  else return;
  e.preventDefault();
});
addEventListener("resize", changed);
canvas.addEventListener("webglcontextlost", () => { try { sessionStorage.setItem("multimodal-crashes", CRASHES + 1); sessionStorage.removeItem("multimodal-open"); } catch (e) {} location.reload(); });

// ---- start
function fail(e) { console.error(e); $("msg").textContent = "Could not start: " + (e.message || e); $("msg").style.display = "block"; document.body.dataset.status = "error"; }
async function modelFiles(data) {
  const [meta, packed, picture, wall] = await Promise.all([fetch(data + "live.json").then(r => r.json()), fetch(data + "live.bin.gz").then(r => r.arrayBuffer()),
    ...(spec.grid ? ["paint"] : ["paint", "backdrop"]).map(n => fetch(`${data}${n}.webp`).then(r => r.blob()))]);
  const [paint, backdrop] = await Promise.all([picture, wall].filter(Boolean).map(b => createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" })));
  const raw = await unpacked(packed), types = { float32: Float32Array, uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, uint32: Uint32Array }, A = {};
  for (const [k, { at, type, shape }] of Object.entries(meta.arrays)) A[k] = new types[type](raw, at, shape.reduce((a, b) => a * b, 1));
  return { meta: { ...meta, arrays: A }, paint, backdrop };
}
async function loadSun() {
  const get = n => fetch(spec.data + "sun/" + n);
  const [meta, raw, petals] = await Promise.all([get("flower.json").then(r => r.json()), get("flower.bin.gz").then(r => r.arrayBuffer()).then(unpacked),
    get("petals.webp").then(r => r.blob()).then(b => createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" }))]);
  sunny = new SunFlower(gpu, meta, raw, petals);
  if (!state.sun) state.sun = meta.sun;
  mark(); changed();
  sunny.loadSplats(await get("splat.bin.gz").then(r => { if (!r.ok) throw r.status; return r.arrayBuffer(); }).then(unpacked));
  sunSorter = new Worker("order.js");
  sunSorter.onmessage = e => { sunny.sorted(e.data); sunSorting = false; changed(); };
  sunSorter.postMessage({ places: sunny.splat.places }, [sunny.splat.places.buffer]);
  changed();
}
/** The clean layers of the yellow flower come after everything else is on show. */
async function loadClean() {
  const data = spec.data + "clean/";
  const [m, raw, sheet] = await Promise.all([modelFiles(data), fetch("../experiments/gaussian_splatting/yellow_flower_relight.bin").then(r => r.arrayBuffer()).then(unpacked),
    fetch(data + "field_sheet.webp").then(r => r.blob()).then(b => createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" }))]);
  gpu.loadLive(m.meta, m.paint, null, "clean");
  gpu.loadField(1, { ...gpu.fieldMeta }, null, sheet, null);
  const H = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4, new DataView(raw).getUint32(0, true))));
  gpu.loadLitSplats(H, raw);
  sorter = new Worker("lit.js");
  sorter.onmessage = e => { gpu.sortedSplats(e.data, "clean"); sorting = false; changed(); };
  sorter.postMessage({ H, raw }, [raw]);
  changed();
}
async function loadLive() {
  const { meta, paint, backdrop } = await modelFiles(spec.data), A = meta.arrays;
  L = meta;
  gpu.loadLive(L, paint, backdrop);
  if (spec.grid) (hasSun() ? loadSun().catch(e => console.warn(e)).then(loadField).then(loadClean) : loadField().then(loadClean).then(loadSun)).catch(e => console.warn(e));
  if (!A.splat) { L.arrays = null; return; }
  sorter = new Worker("splats.js");
  sorter.onmessage = e => { gpu.sortedSplats(e.data); sorting = false; changed(); };
  const pos = A.splat_position.slice(), look = A.splat.slice();
  sorter.postMessage({ pos, look, scale: L.splat_sh }, [pos.buffer, look.buffer]);
  L.arrays = null;
}
async function loadField() {
  const get = n => fetch(spec.data + n), flat = b => createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const [meta, raw, sheet, lamps] = await Promise.all([get("field.json").then(r => r.json()), get("field.bin.gz").then(r => r.arrayBuffer()).then(unpacked),
    get("field_sheet.webp").then(r => r.blob()).then(flat), get("field_lamps.png").then(r => r.blob()).then(flat)]);
  gpu.loadField(0, meta, raw, sheet, lamps);
  changed();
}
async function unpacked(packed) {        // (some servers unpack .gz files on the way)
  const head = new Uint8Array(packed, 0, 2);
  if (head[0] !== 0x1f || head[1] !== 0x8b) return packed;
  return new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
async function start() {
  document.title = `${spec.title}: pictures and live 3D`;
  gpu = new Gpu(canvas);
  NAMES.forEach((n, i) => { const b = document.createElement("button"); b.className = "layer"; b.textContent = `${i + 1}  ${n}`; b.onclick = () => show(i); $("side").insertBefore(b, $("see")); });
  $("through").onchange = e => seeThrough(e.target.checked);
  const fold = on => { document.body.classList.toggle("folded", on); $("fold").textContent = on ? "▼" : "▲"; $("fold").setAttribute("aria-expanded", !on); $("fold").setAttribute("aria-label", on ? "Show the buttons" : "Hide the buttons"); };
  $("fold").onclick = () => fold(!document.body.classList.contains("folded"));
  $("light").onclick = () => nextLight(); dial();
  $("live").onclick = () => show(wanted().layer, true);
  $("pics").onclick = () => show(wanted().layer, false);
  const h = new URLSearchParams(location.hash.slice(1)), num = (k, lo, hi, d) => h.has(k) && isFinite(+h.get(k)) ? Math.max(lo, Math.min(hi, +h.get(k))) : d;
  if (!h.has("l") && query.has("l")) h.set("l", query.get("l"));                // ?l=8, for links between pages: in the headset, nothing after a # is passed on
  const layer = Math.round(num("l", 0, NAMES.length - 1, 1)), live = h.get("live") !== "0";
  prefer = live || !has(layer, true);    // live, unless pictures were chosen where there was a choice
  Object.assign(state, { layer, live: has(layer, live) ? live : !live, angle: num("a", -360, 360, spec.angle), elev: num("e", -180, 180, spec.elev), through: h.get("t") !== "0", light: Math.round(num("g", 0, LIGHTS.length - 1, 0)), paper: h.get("p") !== "0" });
  const sun = (h.get("s") || "").split(",").map(Number); if (sun.length === 3 && sun.every(isFinite)) setSun(sun);
  const pictures = await fetch(spec.data + "pictures.json").then(r => r.json());
  if (spec.grid) {
    pictures.layers.forEach(Y => { Y.rows = Y.rows.map(u => spec.data + u); });
    if (!h.has("a")) { const at = pictures.places[8][8]; state.angle = at.h; state.elev = at.v; }      // start where the middle photo was taken
  }
  pictures.layers.forEach(Y => { if (Y.kind === "webp") Y.tileBytes = 31e6; });
  STEP = pictures.step; S = pictures;
  tiltTo(state.elev); turnTo(state.angle);
  mark();
  await loadLive();
  setupRings(); plan();
  $("msg").style.display = "none";
  document.body.dataset.status = "ready";
  requestAnimationFrame(loop);
  startVR($("vr"), +query.get("scale") || 1).catch(fail);
}
start().catch(fail);
window.app = { state, show, setSun, get sunny() { return sunny; }, nextLight, stats, turnBy, tiltTo, draw, uploadSome, column, get gpu() { return gpu; }, changed };   // for tests
