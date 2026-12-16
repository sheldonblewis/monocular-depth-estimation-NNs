import { ramp, scaleBar } from "./ramp.js";

const $ = (id) => document.getElementById(id), root = "data/second/";
const pack = await (await fetch(root + "second.json")).json();
const points = new Uint16Array(await (await fetch(root + "points.bin")).arrayBuffer());
const [W, H] = pack.size, columns = W / pack.tile, rows = H / pack.tile, cells = columns * rows;
const picture = $("picture").getContext("2d"), depth = $("depth").getContext("2d");
const small = new OffscreenCanvas(W, H).getContext("2d"), pixels = small.createImageData(W, H);
const [SHORT, LONG] = [4, 60];

const palette = new Uint8ClampedArray(256 * 3);
for (let c = 1; c < 256; c++) {
  const metres = pack.near * (pack.far / pack.near) ** ((c - 1) / 254);
  palette.set(ramp(Math.log(metres / SHORT) / Math.log(LONG / SHORT)), 3 * c);
}
$("ramp").getContext("2d").drawImage(scaleBar(160), 0, 0, 160, 10);

const reader = new OffscreenCanvas(W, 2 * H).getContext("2d", { willReadFrequently: true });
const load = (src) => new Promise((done, fail) => {
  const i = new Image();
  i.onload = () => done(i), i.onerror = () => fail(new Error(src)), i.src = src;
});
const ready = new Map();
/** A frame's picture and its two depth maps. Kept in memory once loaded. */
function fetchFrame(f) {
  if (!ready.has(f.frame)) ready.set(f.frame, (async () => {
    const [photo, maps] = await Promise.all([load(`${root}${f.frame}.jpg`), load(`${root}${f.frame}.webp`)]);
    reader.drawImage(maps, 0, 0);
    const rgba = reader.getImageData(0, 0, W, 2 * H).data, codes = new Uint8Array(2 * W * H);
    for (let i = 0; i < codes.length; i++) codes[i] = rgba[4 * i];
    return { photo, codes };
  })());
  return ready.get(f.frame);
}

let drive = Object.keys(pack.drives)[0], at = 0, share = 0.3, pick = "chosen", playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let shown = null;                                              // the frame on screen, with its data
const frames = () => pack.drives[drive];
const percent = (x) => `${(100 * x).toFixed(1)}%`;

function draw() {
  if (!shown) return;
  const { frame, photo, codes } = shown, rank = frame[pick], on = (i) => rank[i] >= cells * (1 - share);
  const sx = picture.canvas.width / W, sy = picture.canvas.height / H, t = pack.tile;

  for (let y = 0, i = 0; y < H; y++) {
    for (let x = 0; x < W; x++, i++) {
      const cell = Math.floor(y / t) * columns + Math.floor(x / t), c = (on(cell) && codes[W * H + i]) || codes[i];
      pixels.data[4 * i] = palette[3 * c], pixels.data[4 * i + 1] = palette[3 * c + 1], pixels.data[4 * i + 2] = palette[3 * c + 2], pixels.data[4 * i + 3] = 255;
    }
  }
  small.putImageData(pixels, 0, 0);
  depth.drawImage(small.canvas, 0, 0, depth.canvas.width, depth.canvas.height);

  picture.drawImage(photo, 0, 0, picture.canvas.width, picture.canvas.height);
  picture.fillStyle = "rgba(10,12,14,.35)", picture.fillRect(0, 0, picture.canvas.width, picture.canvas.height);
  const border = new Path2D(), inside = new Path2D();
  for (let i = 0; i < cells; i++) {
    if (!on(i)) continue;
    const c = i % columns, r = (i - c) / columns, [x0, y0, x1, y1] = [c * t * sx, r * t * sy, (c + 1) * t * sx, (r + 1) * t * sy];
    inside.rect(x0, y0, x1 - x0, y1 - y0);
    if (c === 0 || !on(i - 1)) border.moveTo(x0, y0), border.lineTo(x0, y1);
    if (c === columns - 1 || !on(i + 1)) border.moveTo(x1, y0), border.lineTo(x1, y1);
    if (r === 0 || !on(i - columns)) border.moveTo(x0, y0), border.lineTo(x1, y0);
    if (r === rows - 1 || !on(i + columns)) border.moveTo(x0, y1), border.lineTo(x1, y1);
  }
  picture.save(), picture.clip(inside), picture.drawImage(photo, 0, 0, picture.canvas.width, picture.canvas.height), picture.restore();
  for (const ctx of [picture, depth]) ctx.strokeStyle = "rgba(255,255,255,.75)", ctx.lineWidth = 1.5, ctx.stroke(border);

  const [start, count] = frame.points, wrong = new Path2D(), fixed = new Path2D(), total = [0, 0, 0];
  for (let i = start; i < start + count; i++) {
    const [x, y, bits] = points.subarray(3 * i, 3 * i + 3), one = bits & 1, two = bits >> 1;
    const now = on(Math.floor(y / t) * columns + Math.floor(x / t)) ? two : one;
    total[0] += one, total[1] += now, total[2] += two;
    const path = now ? wrong : one ? fixed : null;
    path?.rect((x + 0.5) * sx - 1.75, (y + 0.5) * sy - 1.75, 3.5, 3.5);
  }
  picture.fillStyle = "#35d6e6", picture.fill(fixed);
  picture.fillStyle = "#ff5a3c", picture.fill(wrong);
  total.forEach((n, i) => ($(`f${i}`).textContent = count ? percent(n / count) : "–"));
}

// The chart: outline error on the test set against the share of tiles.
const left = 40, right = 400, top = 12, bottom = 206, high = 0.36, low = 0.22;
const X = (s) => left + s * (right - left), Y = (e) => bottom - ((e - low) / (high - low)) * (bottom - top);
const curves = { chosen: pack.test.edges.map((e) => e[1]), random: pack.test.random.map((e) => e[1]) };
const trace = (c) => c.map((e, i) => `${i ? "L" : "M"}${X(pack.test.shares[i]).toFixed(1)} ${Y(e).toFixed(1)}`).join("");
$("chart").innerHTML = [0.24, 0.28, 0.32, 0.36].map((e) => `<path d="M${left} ${Y(e)}H${right}" stroke="#2a2e33"/><text x="${left - 6}" y="${Y(e) + 4}" text-anchor="end">${Math.round(100 * e)}%</text>`).join("")
  + [0, 0.25, 0.5, 0.75, 1].map((s) => `<text x="${X(s)}" y="${bottom + 18}" text-anchor="middle">${100 * s}%</text>`).join("")
  + `<path d="${trace(curves.random)}" fill="none" stroke="#9aa1a9" stroke-width="2"/><path d="${trace(curves.chosen)}" fill="none" stroke="#3987e5" stroke-width="2"/>
  <text class="name" x="${X(0.52)}" y="${Y(0.305)}">Random</text><text class="name" x="${X(0.56)}" y="${Y(0.241)}">Depth steps</text>
  <path id="here" stroke="#e6e8ea" stroke-dasharray="3 3"/><circle id="dot" r="5" stroke="#15171a" stroke-width="2"/>
  <rect id="field" x="${left}" y="0" width="${right - left}" height="${bottom}" fill="transparent" style="cursor:ew-resize"/>`;

function numbers() {
  const c = curves[pick], i = Math.round(share * (c.length - 1));
  $("percent").textContent = `${+(100 * share).toFixed(1)}%`;
  [c[0], c[i], c.at(-1)].forEach((e, j) => ($(`t${j}`).textContent = percent(e)));
  $("here").setAttribute("d", `M${X(share)} ${top}V${bottom}`);
  for (const [k, v] of Object.entries({ cx: X(share), cy: Y(c[i]), fill: pick === "chosen" ? "#3987e5" : "#9aa1a9" })) $("dot").setAttribute(k, v);
}

function setShare(s) {
  share = Math.round(40 * Math.min(1, Math.max(0, s))) / 40;
  $("share").value = 100 * share;
  numbers(), draw();
}

let asked = 0;
async function show(i) {
  const mine = ++asked, list = frames(), frame = list[i];
  at = i, $("seek").value = i;
  for (let k = 1; k < 6; k++) fetchFrame(list[(i + k) % list.length]);
  const data = await fetchFrame(frame);
  if (mine === asked) shown = { frame, ...data }, draw();
}

function choose(name) {
  drive = name, ready.clear();
  $("seek").max = frames().length - 1;
  return show(0);
}

function label() { $("play").textContent = playing ? "Pause" : "Play"; }
async function tick() {
  if (playing) await show((at + 1) % frames().length);
  setTimeout(tick, 1000 / pack.rate);
}

for (const name of Object.keys(pack.drives)) $("drive").add(new Option(name.slice(-4), name));
$("drive").addEventListener("change", (e) => choose(e.target.value));
$("play").addEventListener("click", () => { playing = !playing, label(); });
$("seek").addEventListener("input", (e) => { playing = false, label(), show(+e.target.value); });
$("share").addEventListener("input", (e) => setShare(e.target.value / 100));
$("pick").addEventListener("change", (e) => { pick = e.target.value, numbers(), draw(); });
const drag = (e) => { const r = $("field").getBoundingClientRect(); setShare((e.clientX - r.left) / r.width); };
$("field").addEventListener("pointerdown", (e) => { $("field").setPointerCapture(e.pointerId), drag(e); });
$("field").addEventListener("pointermove", (e) => e.buttons && drag(e));
label(), numbers();
await choose(drive);
tick();
