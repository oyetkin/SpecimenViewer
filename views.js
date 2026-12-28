// The one list of all viewer pages. Every page loads this file and gets an "All views" menu from it, so each view leads to
// every other one; the VR pages also take their buttons in the headset from it (SPECIMEN_LINKS).
// <script src="views.js"></script>: the menu goes into #nav if the page has one, else where data-into (a selector) or
// data-at ("top right", "bottom right") says. A new page: add a line here and that tag there.
(() => {
  const root = new URL(".", document.currentScript.src).href, how = document.currentScript.dataset;
  const app = "multimodal_vr_app/", splat = "experiments/gaussian_splatting/", field = "experiments/light_field/";
  // [name, address, name on the buttons in VR]
  const GROUPS = [
    ["Live 3D, on screen and in VR", [
      ["Purple flower", app + "?flower=purple", "Purple 3D"], ["Yellow flower", app + "?flower=yellow", "Yellow 3D"],
      ["☀ Sunlit flower: move the sun", app + "?flower=yellow&l=8", "☀ Sunlit 3D"]]],
    ["Photographs, on screen and in VR", [
      ["Four layers: scan, render, wireframe, points", "four_layer/", "Four layers"], ["Purple flower scan", "360_scan_purple_flower.html", "Purple scan"],
      ["Seedling scan", "360_scan_seedling.html", "Seedling"], ["White flower scan", "360_scan_white_flower.html", "White flower"],
      ["Flower bud scan", "360_scan_flower_bud.html", "Flower bud"], ["LED scan", "360_scan_led.html", "LED"]]],
    ["Movable light, on screen", [
      ["Yellow flower, movable sun", splat + "relight_sun.html"], ["Yellow flower, movable lamp", splat + "relight.html?scan=yellow_flower_relight"],
      ["Seedling, movable lamp", splat + "relight.html?scan=seedling_relight"]]],
    ["Light fields, on screen", [
      ["Yellow flower", field + "yellow_flower.html"], ["Yellow flower, light removed", field + "yellow_flower_clean.html"],
      ["Purple flower", field + "purple_flower.html"], ["Purple flower, from renders", field + "purple_flower_render.html"]]],
    ["Gaussian splats, on screen", [
      ["Purple flower", "purple_flower"], ["Purple flower + synthetic views, +20°", "purple_flower_seva"], ["Purple flower + all synthetic views", "purple_flower_seva_all"],
      ["Purple flower, from renders", "purple_flower_render"], ["LED", "led"], ["Seedling", "seedling"], ["Seedling + synthetic views, +20/+40°", "seedling_seva"],
      ["Seedling + all synthetic views", "seedling_seva_all"], ["Seedling, light removed", "seedling_unlit"], ["Yellow flower, light removed", "yellow_flower_unlit"],
    ].map(([t, scan]) => [t, splat + "viewer.html?scan=" + scan])],
    ["Models and synthetic views, on screen", [
      ["Purple flower, Blender renders", "blender_model/wide.html"], ["Purple flower, mesh", "experiments/sdf_mesh/purple_flower.html"],
      ["Seedling, synthetic views", "synthetic_views/wide.html"], ["Seedling, head tracking by camera", "synthetic_views/vr_headtracking.html"]]],
  ];
  const page = u => u.pathname.replace(/index\.html$/, ""), at = new URL(location.href);
  /** What a page shows when its address does not say. */
  const usual = p => p.endsWith("/" + app) ? "flower=purple" : p.endsWith("/viewer.html") ? "scan=purple_flower" : p.endsWith("/relight.html") ? "scan=seedling_relight" : "";
  const wants = u => [...new URLSearchParams(u.search || usual(page(u)))].filter(([k]) => k === "flower" || k === "scan").join();
  const all = GROUPS.map(([title, views]) => [title, views.map(([label, to, vr]) => {
    const u = new URL(to, root);
    return { label, url: u.href, vr, here: page(u) === page(at) && (wants(at) || "flower,purple") === (wants(u) || "flower,purple") && !u.searchParams.has("l") };
  })]);
  window.SPECIMEN_LINKS = all.flatMap(([, v]) => v).filter(v => v.vr).map(v => ({ label: v.vr, url: v.url, here: v.here }));

  const style = document.createElement("style");
  style.textContent = `
    #nav { z-index: 900; } .views { font: 14px/1.3 system-ui, -apple-system, "Segoe UI", sans-serif; }
    .views > button { font: inherit; font-size: 13px; color: #fff; background: rgba(60,60,60,.85); border: 1px solid #888; border-radius: 6px; padding: 6px 11px; margin: 0; cursor: pointer; white-space: nowrap; }
    .views > div { position: fixed; z-index: 1000; inset: 10px auto auto 10px; width: min(360px, calc(100vw - 20px)); max-height: calc(100% - 20px); box-sizing: border-box; overflow-y: auto; background: #202024; color: #eee; border: 1px solid #666; border-radius: 10px; padding: 12px 14px; text-align: left; box-shadow: 0 8px 30px rgba(0,0,0,.5); }
    .views.right > div { inset: 10px 10px auto auto; }
    .views.fixed { position: fixed; z-index: 900; right: 10px; top: 10px; } .views.fixed.bottom { top: auto; bottom: 10px; }
    .views > div[hidden] { display: none; }
    .views h2 { font-size: 12px; font-weight: 600; color: #aaa; margin: 14px 0 4px; }
    .views .shut { float: right; font: inherit; color: #eee; background: none; border: 0; padding: 2px 6px; margin: 0; cursor: pointer; }
    .views div a, #nav .views div a { display: block; color: #cfe2ff; text-decoration: none; background: none; border: 0; border-radius: 6px; padding: 6px 8px; margin: 0; font-size: 14px; font-weight: 400; }
    .views div a:hover { background: #34343c; } .views div a[aria-current] { color: #fff; background: rgba(160,20,20,.5); }
    .views :focus-visible { outline: 2px solid #7ab8ff; outline-offset: 1px; }`;
  document.head.append(style);
  const make = (tag, props, ...inside) => { const e = Object.assign(document.createElement(tag), props); e.append(...inside); return e; };
  const button = make("button", { type: "button", textContent: "☰ All views" }), shut = make("button", { type: "button", className: "shut", textContent: "Close ✕" });
  const list = make("div", { hidden: true }, shut, ...all.flatMap(([title, views]) => [make("h2", { textContent: title }),
    ...views.map(v => { const a = make("a", { href: v.url, textContent: v.label }); if (v.here) a.setAttribute("aria-current", "page"); return a; })]));
  const box = make("div", { className: "views" }, button, list);
  const open = on => { list.hidden = !on; button.setAttribute("aria-expanded", on); if (on) (list.querySelector("[aria-current]") || shut).focus(); };
  open(false);
  button.onclick = () => open(list.hidden); shut.onclick = () => { open(false); button.focus(); };
  addEventListener("keydown", e => { if (list.hidden) return; e.stopPropagation(); if (e.key === "Escape") { open(false); button.focus(); } }, true);
  addEventListener("pointerdown", e => { if (!box.contains(e.target)) open(false); }, true);
  const nav = document.getElementById("nav");
  if (nav) nav.prepend(box);
  else {
    const into = how.into && document.querySelector(how.into);
    if (into) box.style.display = "inline-block"; else box.classList.add("fixed", "right", ...(how.at || "top right").split(" "));
    (into || document.body).prepend(box);
  }
})();
