// Worker: turns one ring of pictures into bytes the graphics chip reads as they are.
//   KTX2 rings (scan, render)            -> ASTC or BC7 blocks, by the Basis Universal transcoder
//   WebP rings (wireframe, point cloud)  -> 8x8 tiles of one byte a pixel (a palette entry); black tiles are left out
"use strict";
let basis = null;
const jobs = new Map();                  // ring id -> { stop, credit, wake }
const TILE = 8, ROW = 1024, STRIP = ROW * TILE;   // a strip is 128 tiles, or the tile table of one picture

function loadBasis() {
  if (!basis) {
    importScripts("lib/basis_transcoder.js");
    basis = BASIS({ locateFile: f => "lib/" + f }).then(m => { m.initializeBasis(); return m; });
  }
  return basis;
}

const tables = new Map();                // layer -> nearest palette entry for every 6-bit colour
function nearestEntry(layer, pal) {
  if (tables.has(layer)) return tables.get(layer);
  const t = new Uint8Array(1 << 18), n = pal.length / 3;
  for (let i = 0; i < t.length; i++) {
    const r = (i >> 12) * 255 / 63, g = (i >> 6 & 63) * 255 / 63, b = (i & 63) * 255 / 63;
    let best = 1e9;
    for (let k = 0; k < n; k++) {
      const x = pal[3 * k] - r, y = pal[3 * k + 1] - g, z = pal[3 * k + 2] - b, d = x * x + y * y + z * z;
      if (d < best) { best = d; t[i] = k; }
    }
  }
  tables.set(layer, t);
  return t;
}

let pen = null;
async function pixels(bytes, w, h) {
  const bmp = await createImageBitmap(new Blob([bytes], { type: "image/webp" }), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  if (!pen || pen.canvas.width !== w || pen.canvas.height !== h) pen = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
  pen.drawImage(bmp, 0, 0);
  bmp.close();
  return new Uint32Array(pen.getImageData(0, 0, w, h).data.buffer);   // 0xAABBGGRR
}

let work = null;
function tiles(px, w, h, table) {        // -> strips: the tile table (16 bits a tile, 0 = black), then the tiles
  const cols = Math.ceil(w / TILE), rows = Math.ceil(h / TILE), size = STRIP * (1 + Math.ceil(cols * rows / 128));
  if (!work || work.length < size) work = new Uint8Array(size);
  let n = 0;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const at = STRIP * (1 + (n >> 7)) + (n & 127) * TILE;
    let any = 0;
    for (let y = 0; y < TILE; y++) for (let x = 0; x < TILE; x++) {
      const X = c * TILE + x, Y = r * TILE + y;
      let e = 0;
      if (X < w && Y < h) {
        const p = px[Y * w + X];
        if (p & 0xffffff) e = table[(((p & 255) * 63 + 127) / 255 | 0) << 12 | (((p >> 8 & 255) * 63 + 127) / 255 | 0) << 6 | (((p >> 16 & 255) * 63 + 127) / 255 | 0)];
      }
      work[at + y * ROW + x] = e;
      any |= e;
    }
    const id = any ? ++n : 0, k = 2 * (r * cols + c);
    work[k] = id & 255; work[k + 1] = id >> 8;
  }
  return work.slice(0, STRIP * (1 + Math.ceil(n / 128)));
}

function* outward(n, from) {             // from, from+1, from-1, ... once round
  for (let i = 0; i < n; i++) yield (((from + (i % 2 ? (i + 1) / 2 : -i / 2)) % n) + n) % n;
}

async function run(d) {
  const job = { stop: false, credit: d.credit, wake: null };
  jobs.set(d.id, job);
  let file = null;
  try {
    let get;
    if (d.kind === "ktx2") {
      const m = await loadBasis();
      file = new m.KTX2File(new Uint8Array(d.bytes));
      if (!file.isValid() || !file.startTranscoding()) throw new Error("not a readable KTX2 file");
      const size = file.getImageTranscodedSizeInBytes(0, 0, 0, d.format);
      get = i => {
        const out = new Uint8Array(size);
        if (!file.transcodeImage(out, 0, i, 0, d.format, 0, -1, -1)) throw new Error("picture " + i);
        return out;
      };
    } else {
      const table = nearestEntry(d.layer, d.palette), starts = [];
      d.sizes.reduce((a, n, i) => (starts[i] = a, a + n), 0);
      get = async i => tiles(await pixels(new Uint8Array(d.bytes, starts[i], d.sizes[i]), d.width, d.height), d.width, d.height, table);
    }
    for (const i of outward(d.count, d.from)) {
      if (job.credit <= 0) await new Promise(ok => job.wake = ok);
      else if (d.kind === "ktx2" && i % 4 === 0) await new Promise(ok => setTimeout(ok));   // let messages in
      if (job.stop) return;
      const out = await get(i);
      job.credit--;
      postMessage({ id: d.id, i, out }, [out.buffer]);
    }
    postMessage({ id: d.id, done: true });
  } catch (e) {
    postMessage({ id: d.id, error: String(e && e.message || e) });
  } finally {
    if (file) { file.close(); file.delete(); }
    jobs.delete(d.id);
  }
}

onmessage = e => {
  const d = e.data, job = jobs.get(d.id);
  if (d.kind) { run(d); return; }
  if (!job) return;
  if (d.stop) job.stop = true;
  if (d.credit) job.credit += d.credit;
  if (job.wake) { const w = job.wake; job.wake = null; w(); }
};
