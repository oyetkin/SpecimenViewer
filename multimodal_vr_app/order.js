// Worker: the order of the sunlit splats along the view, farthest first.
"use strict";
let P = null;
onmessage = e => {
  if (e.data.places) { P = e.data.places; return; }
  const [x, y, z] = e.data.forward, n = P.length / 3, order = new Uint32Array(n), depth = new Float32Array(n), count = new Uint32Array(65537);
  let lo = 1e9, hi = -1e9;
  for (let i = 0; i < n; i++) { const v = depth[i] = P[3 * i] * x + P[3 * i + 1] * y + P[3 * i + 2] * z; if (v < lo) lo = v; if (v > hi) hi = v; }
  const k = 65535 / Math.max(1e-9, hi - lo);
  for (let i = 0; i < n; i++) count[((hi - depth[i]) * k | 0) + 1]++;
  for (let i = 0; i < 65536; i++) count[i + 1] += count[i];
  for (let i = 0; i < n; i++) order[count[(hi - depth[i]) * k | 0]++] = i;
  postMessage(order, [order.buffer]);
};
