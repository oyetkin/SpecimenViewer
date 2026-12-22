// Plain image viewer for synthetic view grids (rows = camera elevation, columns = turntable angle).
// No 3D: every position shows one stored picture, like the 2018 viewer, so what you see is
// exactly what SEVA (or the camera, on row 0) produced.
//
// Drag left/right to turn, up/down to change elevation; arrow keys too. With head tracking on,
// the webcam's face position picks the row (move your head up to look from higher), so the
// picture reacts like a window. Face detection: MediaPipe Tasks (BlazeFace short range), run
// in the browser; no video leaves the machine.

export async function startViewer({ manifest, headTracking = false }) {
  const m = await (await fetch(manifest)).json();
  const base = manifest.replace(/[^/]*$/, "");
  const labels = m.labels || ["photo", "SEVA synthetic"];       // caption for row 0 and for the rest
  const R = m.rows.length, C = m.cols.length;
  const img = document.getElementById("view");
  const info = document.getElementById("info");
  const cache = [];
  let loaded = 0;
  for (let r = 0; r < R; r++) {
    cache.push([]);
    for (let c = 0; c < C; c++) {
      const im = new Image();
      im.onload = () => { loaded++; if (loaded % 25 === 0 || loaded === R * C) info.dataset.load = `${loaded}/${R * C}`; show(); };
      im.src = base + m.pattern.replace("{r}", String(r).padStart(2, "0")).replace("{c}", String(c).padStart(3, "0"));
      cache[r].push(im);
    }
  }
  let row = 0, col = 0, fcol = 0, frow = 0, headRow = null;
  // Only stored pictures are shown, never a mix of two: the view snaps to the nearest one.
  const ctx = img.getContext("2d");
  const ok = im => im.complete && im.naturalWidth;
  const wrapC = c => m.wrap === false ? Math.max(0, Math.min(C - 1, c)) : ((c % C) + C) % C;
  function show() {
    row = Math.round(Math.max(0, Math.min(R - 1, headRow ?? frow)));
    col = wrapC(Math.round(fcol));
    const im = cache[row][col];
    if (ok(im)) {
      if (img.width !== im.naturalWidth) { img.width = im.naturalWidth; img.height = im.naturalHeight; }
      ctx.drawImage(im, 0, 0, img.width, img.height);
    }
    const e = m.rows[row], a = m.cols[col];
    info.textContent = `elevation ${e >= 0 ? "+" : ""}${e.toFixed(1)}°  ·  angle ${a.toFixed(1)}°  ·  ` +
      `${row === 0 ? labels[0] : labels[1]}` + (info.dataset.load && loaded < R * C ? `  ·  loading ${info.dataset.load}` : "");
  }
  // drag
  let drag = null;
  const pxPerCol = () => Math.max(4, img.clientWidth / Math.min(C, 60));
  const pxPerRow = () => Math.max(10, img.clientHeight / (R * 1.5));
  img.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, c: fcol, r: frow }; img.setPointerCapture(e.pointerId); });
  img.addEventListener("pointermove", e => {
    if (!drag) return;
    fcol = drag.c - (e.clientX - drag.x) / pxPerCol();
    frow = Math.max(0, Math.min(R - 1, drag.r + (e.clientY - drag.y) / pxPerRow()));
    if (m.wrap === false) fcol = Math.max(0, Math.min(C - 1, fcol));
    show();
  });
  img.addEventListener("pointerup", () => { drag = null; fcol = Math.round(fcol); frow = Math.round(frow); });
  addEventListener("keydown", e => {
    if (e.key === "ArrowLeft") fcol -= 1; else if (e.key === "ArrowRight") fcol += 1;
    else if (e.key === "ArrowUp") frow = Math.min(R - 1, frow + 1); else if (e.key === "ArrowDown") frow = Math.max(0, frow - 1);
    else return;
    if (m.wrap === false) fcol = Math.max(0, Math.min(C - 1, fcol));
    show();
  });
  show();
  if (headTracking) setupHeadTracking(R, v => { headRow = v; show(); });
}

function setupHeadTracking(R, setRow) {
  const btn = document.getElementById("head");
  const status = document.getElementById("headstatus");
  const range = document.getElementById("range");
  let running = false, centre = null, smooth = null;
  btn.hidden = false;
  btn.onclick = async () => {
    if (running) { centre = null; status.textContent = "re-centred"; return; }
    status.textContent = "starting camera…";
    try {
      const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
      const files = await vision.FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
      const det = await vision.FaceDetector.createFromOptions(files, {
        baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite" },
        runningMode: "VIDEO" });
      const video = document.getElementById("cam");
      video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: 320, height: 240 } });
      await video.play();
      running = true;
      btn.textContent = "Re-centre head";
      status.textContent = "tracking: move your head up and down";
      const loop = () => {
        const res = det.detectForVideo(video, performance.now());
        const f = res.detections && res.detections[0];
        if (f) {
          const b = f.boundingBox;
          const y = (b.originY + b.height / 2) / video.videoHeight;      // 0 top .. 1 bottom
          if (centre === null) centre = y;
          // head at the calibrated spot = middle row; head up (smaller y) -> higher row; the slider sets how far the head travels for the full range
          const span = Number(range.value) / 100;
          const v = Math.max(0, Math.min(R - 1, (R - 1) / 2 + (centre - y) / span * (R - 1)));
          smooth = smooth === null ? v : smooth * 0.7 + v * 0.3;
          setRow(smooth);
        }
        requestAnimationFrame(loop);
      };
      loop();
    } catch (e) {
      status.textContent = "head tracking unavailable: " + e.message;
      console.error(e);
    }
  };
}
