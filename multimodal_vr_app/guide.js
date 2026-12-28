// What the VR view tells people: the board that says how to use hands or controllers and how to change between them, and the sun's icon and hints.

/** A sun with rays, r from its middle to the tips. */
export function sunIcon(g, x, y, r, colour = "#ffd54a") {
  g.save(); g.translate(x, y); g.fillStyle = g.strokeStyle = colour; g.lineWidth = r * 0.17; g.lineCap = "round";
  g.beginPath(); g.arc(0, 0, r * 0.5, 0, 7); g.fill();
  for (let i = 0; i < 8; i++) { g.rotate(Math.PI / 4); g.beginPath(); g.moveTo(r * 0.7, 0); g.lineTo(r * 0.93, 0); g.stroke(); }
  g.restore();
}
const blank = (width, height) => Object.assign(document.createElement("canvas"), { width, height });
/** The sun in the room: shining, or waiting to be lit. */
export function sunCanvas(lit) {
  const c = blank(256, 256), g = c.getContext("2d");
  if (lit) { const s = g.createRadialGradient(128, 128, 40, 128, 128, 128); s.addColorStop(0, "rgba(255,200,60,.75)"); s.addColorStop(1, "rgba(255,190,40,0)"); g.fillStyle = s; g.fillRect(0, 0, 256, 256); }
  else { g.fillStyle = "rgba(20,20,24,.8)"; g.beginPath(); g.arc(128, 128, 126, 0, 7); g.fill(); }
  sunIcon(g, 128, 128, 104, lit ? "#ffe27a" : "#d9b23c");
  return c;
}
export function hintCanvas(text) {
  const c = blank(640, 96), g = c.getContext("2d");
  g.fillStyle = "rgba(20,20,24,.88)"; g.beginPath(); g.roundRect(2, 2, 636, 92, 46); g.fill();
  g.fillStyle = "#ffe27a"; g.font = "600 40px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, 320, 50, 590);
  return c;
}

function handIcon(g, x, y, s) {
  g.save(); g.translate(x, y); g.scale(s, s); g.lineCap = "round"; g.strokeStyle = g.fillStyle = "#fff"; g.lineWidth = 0.2;
  for (const [a, b, c, d] of [[-0.33, 0.1, -0.42, -0.55], [-0.1, 0, -0.12, -0.85], [0.13, 0, 0.17, -0.78], [0.36, 0.1, 0.45, -0.5], [-0.35, 0.55, -0.8, 0.05]]) { g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); }
  g.beginPath(); g.roundRect(-0.45, 0, 0.92, 0.9, 0.3); g.fill(); g.restore();
}
function padIcon(g, x, y, s) {
  g.save(); g.translate(x, y); g.scale(s, s); g.strokeStyle = g.fillStyle = "#fff"; g.lineWidth = 0.13;
  g.beginPath(); g.ellipse(0, -0.42, 0.52, 0.42, 0, 0, 7); g.stroke();                     // the face, with stick and button
  g.beginPath(); g.arc(-0.15, -0.42, 0.15, 0, 7); g.fill(); g.beginPath(); g.arc(0.23, -0.42, 0.08, 0, 7); g.fill();
  g.beginPath(); g.roundRect(-0.2, 0.02, 0.4, 0.9, 0.18); g.fill(); g.restore();
}

const ROWS = sun => ({
  hands: [["Turn and tilt", "Pinch and move your hand"], ["Bigger, smaller", "Pinch with both hands, pull apart"], ["Press a button", "Point at it and pinch, or poke the panel"],
    ["Move the flower", "Pinch the line under it"], ...(sun ? [["Sun", "Right hand: pinch the sun and carry it. The left hand turns the flower"]] : [])],
  controllers: [["Turn and tilt", "Hold the trigger and move, or use the stick"], ["Bigger, smaller", "Hold both triggers, pull apart"], ["Press a button", "Point at it and pull the trigger"],
    ["Next layer", "A or X. Press the stick for live 3D or pictures"], ["Move the flower", "Hold the trigger on the line under it"],
    ...(sun ? [["Sun", "Pull the trigger on the sun and carry it. The other hand can turn the flower"]] : [])],
});
const SWITCH = { hands: ["To use controllers", "Just pick one up."], controllers: ["To use your hands", "Put both controllers down and hold your hands up in view."] };

/** The board left of the flower. Its two tabs show which device is in use; pressing one shows the help for that device. */
export class Guide {
  constructor(sun) {
    this.rows = ROWS(sun); this.look = null; this.seen = null; this.key = null; this.tex = null;
    this.canvas = blank(1000, 1130);
    this.items = ["hands", "controllers"].map(d => ({ act: () => { this.look = d; } }));
  }
  at(hit) { return hit && hit.y < 150 / this.canvas.height ? +(hit.x > 0.5) : -1; }
  refresh(xr, gpu) {
    if (this.seen !== xr.device) { this.seen = xr.device; this.look = null; }                // picked up or put down: show that one
    const now = xr.device, look = this.look || now, hover = this.items.indexOf(xr.hover), key = [now, look, hover].join();
    if (key === this.key) return;
    this.key = key;
    const { canvas: c } = this, g = c.getContext("2d"), W = c.width;
    const font = (size, bold) => { g.font = `${bold ? 600 : 400} ${size}px system-ui, sans-serif`; };
    const wrap = (text, x, y, most, step) => {
      let line = "";
      for (const w of text.split(" ")) { if (line && g.measureText(line + " " + w).width > most) { g.fillText(line, x, y); y += step; line = w; } else line = line ? line + " " + w : w; }
      g.fillText(line, x, y); return y + step;
    };
    g.fillStyle = "#1b1b1f"; g.fillRect(0, 0, W, c.height); g.textBaseline = "middle"; g.textAlign = "left";
    [["hands", "Hands", handIcon], ["controllers", "Controllers", padIcon]].forEach(([d, name, icon], i) => {
      const x = 20 + i * 485;
      g.fillStyle = d === look ? "#3a3a42" : hover === i ? "#3d6fe0" : "#26262a"; g.beginPath(); g.roundRect(x, 16, 475, 130, 18); g.fill();
      if (d === now) { g.strokeStyle = "#58c26a"; g.lineWidth = 6; g.stroke(); }
      icon(g, x + 66, 81, 40);
      g.fillStyle = "#fff"; font(44, true); g.fillText(name, x + 128, d === now ? 62 : 81);
      if (d === now) { g.fillStyle = "#7fe08f"; font(32, false); g.fillText("in use now", x + 128, 110); }
    });
    let y = 200;
    for (const [what, how] of this.rows[look]) {
      if (what === "Sun") sunIcon(g, 62, y, 32);
      g.fillStyle = "#aab"; font(37, true); g.fillText(what, what === "Sun" ? 108 : 34, y);
      g.fillStyle = "#fff"; font(39, false); y = wrap(how, 340, y, W - 370, 48) + 26;
    }
    const [title, text] = SWITCH[now];
    g.fillStyle = "#23422a"; g.beginPath(); g.roundRect(20, c.height - 196, W - 40, 176, 18); g.fill();
    (now === "hands" ? padIcon : handIcon)(g, 86, c.height - 108, 46);
    g.fillStyle = "#9bf0aa"; font(42, true); g.fillText(title, 164, c.height - 150);
    g.fillStyle = "#fff"; font(39, false); wrap(text, 164, c.height - 98, W - 204, 48);
    this.tex = gpu.canvasTexture(c, this.tex);
  }
}
