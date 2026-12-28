#!/usr/bin/env node
// Stills from a planar light field viewer, drawn by the page itself in headless Chromium.
//
//   node render_planar.js runs/yellow_flower/viewer.html out_dir jobs.json
//
// jobs.json: { "name": { "az": 5, "el": 0, "ap": 0, ... }, ... } with the options of window.lfRender in the viewer; writes out_dir/name.png
// (or .jpg with "type": "image/jpeg"). "photo": "c08_r08" stands where that photo was taken, "skip": [names] keeps photos out of the lookup.
const { chromium } = require("playwright"), fs = require("fs"), path = require("path");
(async () => {
  const [html, out, list] = process.argv.slice(2);
  if (!list) { console.error("usage: render_planar.js viewer.html out_dir jobs.json"); process.exit(1); }
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: 900, height: 1200 } });
  page.on("console", m => { if (["error", "warning"].includes(m.type())) console.error("page:", m.text()); });
  page.on("pageerror", e => { console.error("page error:", e.message); process.exitCode = 1; });
  await page.goto("file://" + path.resolve(html));
  await page.waitForFunction(() => window.lfReady, null, { timeout: 60000 });
  const jobs = Object.entries(JSON.parse(fs.readFileSync(list)));
  for (const [name, o] of jobs) {
    const url = await page.evaluate(o => {
      const at = n => typeof n === "string" ? window.lfInfo.names.indexOf(n) : n;
      if (o.photo !== undefined) o.photo = at(o.photo);
      if (o.skip) o.skip = o.skip.map(at);
      return window.lfRender(o);
    }, o);
    fs.writeFileSync(path.join(out, name + (o.type === "image/jpeg" ? ".jpg" : ".png")), Buffer.from(url.split(",")[1], "base64"));
  }
  console.log(`${jobs.length} pictures in ${out}`);
  await browser.close();
})();
