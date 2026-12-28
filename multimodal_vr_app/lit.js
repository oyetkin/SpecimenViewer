// Worker for the clean splat: lights it with lamps that stand in the room, and sorts it for the eye.
// The sums are those of relighting/yellow_flower/finish.py: 128 directions, each with the share of its light that reaches the splat.
"use strict";
let H = null, A = {}, dirs, lit = null, litFor = "";      // lit: colours of both sides, 6 bytes a splat
const toLin = Float32Array.from({ length: 256 }, (_, i) => { const x = i / 255; return x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4; });
const enc = Uint8Array.from({ length: 4097 }, (_, i) => { const x = i / 4096; return Math.min(255, (x <= .0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - .055) * 255 + .5); });
onmessage = e => {
  const d = e.data;
  if (d.H) {
    H = d.H;
    let o = 4 + new DataView(d.raw).getUint32(0, true);
    for (const [k, type, size] of H.arrays) { A[k] = type === "uint8" ? new Uint8Array(d.raw, o, size) : new Float32Array(d.raw, o, size); o += A[k].byteLength; }
    // to the app's space: (x, -z, y)
    const turn = v => { for (let i = 0; i < v.length; i += 3) { const y = v[i + 1]; v[i + 1] = -v[i + 2]; v[i + 2] = y; } return v; };
    turn(A.pos); turn(A.normal); dirs = turn(Float32Array.from(H.dirs));
    for (let i = 0; i < A.pos.length; i++) A.pos[i] *= H.app;
    return;
  }
  const key = d.light.t + d.turned.map(v => v.toFixed(2)).join();
  if (key !== litFor) { shade(d.light, d.turned); litFor = key; }
  const out = sorted(d);
  postMessage(out, [out.order.buffer, out.colour.buffer]);
};
function shade(light, W) {
  const n = H.n, m = H.m, P = A.albedo, B = A.albedo_back;
  if (!lit) lit = new Uint8Array(6 * n);
  if (!light.lamps) { for (let i = 0; i < n; i++) for (let q = 0; q < 3; q++) { lit[6 * i + q] = P[3 * i + q]; lit[6 * i + 3 + q] = B[3 * i + q]; } return; }
  const L = new Float32Array(m).fill(light.fill), rad = Math.PI / 180;
  for (const [az, el, power, sharp] of light.lamps) {
    const x = Math.sin(az * rad) * Math.cos(el * rad), y = -Math.sin(el * rad), z = -Math.cos(az * rad) * Math.cos(el * rad), w = new Float32Array(m);
    // the same direction for the turned flower (W: columns of its rotation)
    const a = W[0] * x + W[1] * y + W[2] * z, b = W[3] * x + W[4] * y + W[5] * z, c = W[6] * x + W[7] * y + W[8] * z;
    let sum = 0;
    for (let j = 0; j < m; j++) sum += w[j] = Math.exp(sharp * (dirs[3 * j] * a + dirs[3 * j + 1] * b + dirs[3 * j + 2] * c - 1));
    for (let j = 0; j < m; j++) L[j] += w[j] / sum * m / 4 * power;
  }
  const mean = L.reduce((s, v) => s + v, 0) / m * H.bounce, sh = light.shadows, lift = 255 * (1 - sh), k = 4 / m / 255;
  for (let i = 0; i < n; i++) {
    const nx = A.normal[3 * i], ny = A.normal[3 * i + 1], nz = A.normal[3 * i + 2], t = A.trans[i] / 255, keep = 1 - .4 * t;
    let up = 0, down = 0, hidUp = 0, hidDown = 0, open = 0, under = 0;
    for (let j = 0, o = i * m; j < m; j++) {
      const c = nx * dirs[3 * j] + ny * dirs[3 * j + 1] + nz * dirs[3 * j + 2], v = A.vis[o + j] * sh + lift;
      if (c > 0) { open += c * v; up += c * v * L[j]; hidUp += c * (255 - v); } else { under -= c * v; down -= c * v * L[j]; hidDown -= c * (255 - v); }
    }
    open *= light.fill; under *= light.fill;
    put(6 * i, P, 3 * i, up * keep, down * t, hidUp, open * keep + under * t); put(6 * i + 3, B, 3 * i, down * keep, up * t, hidDown, under * keep + open * t);
  }
  // soft: light from all sides. Among petals it is warm (H.fill), which keeps their shade from going olive
  function put(at, paint, i, here, through, hid, soft) {
    const T = H.tint, F = H.fill, a = toLin[paint[i]], b = toLin[paint[i + 1]], c = toLin[paint[i + 2]];
    let R = a * (here - (1 - F[0]) * soft + T[0] * through + a * mean * hid) * k, G = b * (here - (1 - F[1]) * soft + T[1] * through + b * mean * hid) * k, Q = c * (here - (1 - F[2]) * soft + T[2] * through + c * mean * hid) * k;
    const top = Math.max(R, G, Q);
    if (top > .6) { const f = (1 - .4 * Math.exp((.6 - top) / .4)) / top; R *= f; G *= f; Q *= f; }     // bright yellow stays yellow
    lit[at] = enc[R * 4096 | 0]; lit[at + 1] = enc[G * 4096 | 0]; lit[at + 2] = enc[Q * 4096 | 0];
  }
}
function sorted({ eye: [ex, ey, ez], forward: [fx, fy, fz] }) {
  const n = H.n, pos = A.pos, N = A.normal, order = new Uint32Array(n), colour = new Uint8Array(4 * n), depth = new Float32Array(n), count = new Uint32Array(65537);
  let lo = 1e9, hi = -1e9;
  for (let i = 0; i < n; i++) { const v = depth[i] = pos[3 * i] * fx + pos[3 * i + 1] * fy + pos[3 * i + 2] * fz; if (v < lo) lo = v; if (v > hi) hi = v; }
  const k = 65535 / Math.max(1e-9, hi - lo);
  for (let i = 0; i < n; i++) count[((hi - depth[i]) * k | 0) + 1]++;                      // far first
  for (let i = 0; i < 65536; i++) count[i + 1] += count[i];
  for (let i = 0; i < n; i++) order[count[(hi - depth[i]) * k | 0]++] = i;
  for (let j = 0; j < n; j++) {
    const i = order[j], back = N[3 * i] * (ex - pos[3 * i]) + N[3 * i + 1] * (ey - pos[3 * i + 1]) + N[3 * i + 2] * (ez - pos[3 * i + 2]) < 0 ? 3 : 0;
    for (let q = 0; q < 3; q++) colour[4 * j + q] = lit[6 * i + back + q];
    colour[4 * j + 3] = A.opacity[i];
  }
  return { order, colour };
}
