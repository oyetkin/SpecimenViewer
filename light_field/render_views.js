#!/usr/bin/env node
// Render stills from a built light field viewer in headless Chromium, using the page's own
// WebGL renderer, so the stills match what the viewer shows.
//
//   node render_views.js runs/purple_flower/viewer.html out_dir "az,el[,zoom[,proxy[,mark]]]" ...
//   node render_views.js runs/purple_flower/viewer.html out_dir --grid        # angle x height grid
//   node render_views.js runs/purple_flower/viewer.html out_dir --orbit 120   # orbit frames
//
// Needs Playwright with Chromium (npm i playwright; npx playwright install chromium).
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

(async () => {
  const [html, outDir, ...rest] = process.argv.slice(2);
  if (!html || !outDir) { console.error("usage: render_views.js viewer.html out_dir (az,el[,zoom[,proxy[,mark]]] ... | --grid | --orbit N)"); process.exit(1); }
  fs.mkdirSync(outDir, { recursive: true });
  let views = [];
  if (rest[0] === "--grid") {
    for (const el of [-30, 0, 20, 40, 60]) for (const az of [0, 60, 120, 180, 240, 300]) views.push([az, el, 1, 0]);
  } else if (rest[0] === "--orbit") {
    const n = parseInt(rest[1] || "120");
    for (let i = 0; i < n; i++) {
      const t = i / n;
      views.push([360 * t, 25 + 25 * Math.sin(2 * Math.PI * t), 1, 0]);   // spin while bobbing 0..50 deg up
    }
  } else {
    views = rest.map(s => s.split(",").map(Number));
  }
  const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: 520, height: 760 }, deviceScaleFactor: 1 });
  page.on("console", m => { if (m.type() === "error") console.error("page:", m.text()); });
  page.on("pageerror", e => console.error("page error:", e.message));
  await page.goto("file://" + path.resolve(html));
  await page.waitForFunction(() => typeof window.lfRender === "function");
  let i = 0;
  for (const [az, el, zoom = 1, proxy = 0, mark = 0] of views) {
    const url = await page.evaluate(([a, e, z, p, m]) => window.lfRender(a, e, z, p, m), [az, el, zoom, proxy, mark]);
    const name = rest[0] === "--orbit" ? `orbit_${String(i).padStart(4, "0")}.png`
      : `view_az${az}_el${el}${zoom !== 1 ? "_z" + zoom : ""}${proxy ? "_proxy" + proxy : ""}${mark ? "_marked" : ""}.png`;
    fs.writeFileSync(path.join(outDir, name), Buffer.from(url.split(",")[1], "base64"));
    i++;
  }
  console.log(`rendered ${views.length} views into ${outDir}`);
  await browser.close();
})();
