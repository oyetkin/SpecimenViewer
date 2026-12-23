// Worker: depth order and view-dependent colour of the splats for the current eye position.
"use strict";
let N = 0, pos, look, scale, keys, order, colour;
onmessage = e => {
  const d = e.data;
  if (d.pos) {
    ({ pos, look, scale } = d);          // look: 56 bytes a splat, see tools/bake_model.py
    N = pos.length / 3;
    keys = new Uint16Array(N);
    return;
  }
  const [ex, ey, ez] = d.eye, [fx, fy, fz] = d.forward;
  order = new Uint32Array(N); colour = new Uint8Array(4 * N);
  let lo = 1e9, hi = -1e9;
  const depth = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const v = depth[i] = pos[3 * i] * fx + pos[3 * i + 1] * fy + pos[3 * i + 2] * fz;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const count = new Uint32Array(65537), k = 65535 / Math.max(1e-9, hi - lo);
  for (let i = 0; i < N; i++) { keys[i] = (hi - depth[i]) * k; count[keys[i] + 1]++; }       // far first
  for (let i = 0; i < 65536; i++) count[i + 1] += count[i];
  for (let i = 0; i < N; i++) order[count[keys[i]]++] = i;
  const b = new Float32Array(15), s = scale / 127;
  for (let j = 0; j < N; j++) {
    const i = order[j];
    let x = pos[3 * i] - ex, y = pos[3 * i + 1] - ey, z = pos[3 * i + 2] - ez;
    const l = 1 / Math.sqrt(x * x + y * y + z * z); x *= l; y *= l; z *= l;
    const xx = x * x, yy = y * y, zz = z * z;
    b[0] = -0.48860251 * y; b[1] = 0.48860251 * z; b[2] = -0.48860251 * x;
    b[3] = 1.09254843 * x * y; b[4] = -1.09254843 * y * z; b[5] = 0.31539157 * (2 * zz - xx - yy);
    b[6] = -1.09254843 * x * z; b[7] = 0.54627422 * (xx - yy);
    b[8] = -0.59004359 * y * (3 * xx - yy); b[9] = 2.89061144 * x * y * z; b[10] = -0.45704580 * y * (4 * zz - xx - yy);
    b[11] = 0.37317633 * z * (2 * zz - 3 * xx - 3 * yy); b[12] = -0.45704580 * x * (4 * zz - xx - yy);
    b[13] = 1.44530572 * z * (xx - yy); b[14] = -0.59004359 * x * (xx - 3 * yy);
    const at = 56 * i;
    for (let c = 0; c < 3; c++) {
      let v = 0;
      for (let q = 0, o = at + 11 + 15 * c; q < 15; q++) v += b[q] * (look[o + q] - 128);
      v = (look[at + 7 + c] / 255 * 2 - 0.5 + v * s) * 255 + 0.5;
      colour[4 * j + c] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
    colour[4 * j + 3] = look[at + 10];
  }
  postMessage({ order, colour }, [order.buffer, colour.buffer]);
};
