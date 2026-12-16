import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { roadster } from "./roadster.js";

const COLOURS = ["#5fb3f0", "#f2a54a", "#62c98d", "#e887b4", "#d9cf57", "#a99af0", "#57cbc5", "#f08468", "#b8c4cf", "#8fd05a"];
const SHORT = 30, LONG = 500;                                   // ends of the colour scale, metres
const $ = (id) => document.getElementById(id);
const image = (src) => new Promise((done, fail) => {
  const i = new Image();
  i.onload = () => done(i), i.onerror = () => fail(new Error(src)), i.src = src;
});

const flight = await (await fetch("data/flight.json")).json();
const voxels = new Int16Array(await (await fetch("data/scene.bin")).arrayBuffer());
const [depthSheet, unsureSheet] = await Promise.all([image("data/depth.webp"), image("data/unsure.webp")]);
const video = document.createElement("video");
Object.assign(video, { src: "data/clip.mp4", muted: true, loop: true, playsInline: true, preload: "auto" });
await new Promise((done) => (video.readyState >= 2 ? done() : video.addEventListener("loadeddata", done, { once: true })));

// Distances on the CPU, for the pointer.
const tile = [depthSheet.width / flight.columns, depthSheet.height / flight.rows];
const reader = new OffscreenCanvas(depthSheet.width, depthSheet.height).getContext("2d", { willReadFrequently: true });
reader.drawImage(depthSheet, 0, 0);
const codes = reader.getImageData(0, 0, depthSheet.width, depthSheet.height).data;
function distanceAt(frame, u, v) {
  const i = Math.min(Math.round(frame / flight.every), Math.ceil(flight.frames / flight.every) - 1);
  const x = (i % flight.columns) * tile[0] + Math.min(tile[0] - 1, Math.floor(u * tile[0]));
  const y = Math.floor(i / flight.columns) * tile[1] + Math.min(tile[1] - 1, Math.floor(v * tile[1]));
  const depth = flight.near * (flight.far / flight.near) ** (codes[4 * (y * depthSheet.width + x)] / 255);
  return depth * Math.hypot(1, (u - 0.5) / flight.focal, (v - 0.5) / flight.focal / flight.aspect);
}

function view(id) {
  const box = $(id), [gl, ink] = box.querySelectorAll("canvas");
  const renderer = new THREE.WebGLRenderer({ canvas: gl, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const pen = ink.getContext("2d");
  const v = { box, renderer, pen, width: 0, height: 0 };
  v.fit = () => {
    const { clientWidth: w, clientHeight: h } = box;
    if (w === v.width && h === v.height) return;
    Object.assign(v, { width: w, height: h });
    renderer.setSize(w, h, false);
    const r = Math.min(devicePixelRatio, 2);
    ink.width = w * r, ink.height = h * r;
    pen.setTransform(r, 0, 0, r, 0, 0);
  };
  return v;
}

// First person: the video, the depth map over it, and the unsure areas.
const RAMP = `vec3 ramp(float t) {                              // near is light, far is dark (magma, fitted)
  const vec3 a=vec3(-.0021,-.0007,-.0054),b=vec3(.2516,.6775,2.4940),c=vec3(8.3537,-3.5777,.3145),
    d=vec3(-27.6687,14.2647,-13.6492),e=vec3(52.1761,-27.9436,12.9442),f=vec3(-50.7685,29.0466,4.2342),g=vec3(18.6557,-11.4898,-5.6020);
  t = 1. - clamp(t, 0., 1.);
  return clamp(a+t*(b+t*(c+t*(d+t*(e+t*(f+t*g))))), 0., 1.); }`;
const first = view("first");
const plain = (t) => Object.assign(t, { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false, colorSpace: THREE.NoColorSpace });
const sheetTexture = (i) => { const t = plain(new THREE.Texture(i)); t.flipY = false; t.needsUpdate = true; return t; };
const look = new THREE.ShaderMaterial({
  uniforms: {
    film: { value: plain(new THREE.VideoTexture(video)) }, depth: { value: sheetTexture(depthSheet) }, unsure: { value: sheetTexture(unsureSheet) },
    at: { value: 0 }, blend: { value: 0.6 }, glow: { value: 0 }, sheet: { value: new THREE.Vector2(flight.columns, flight.rows) },
    last: { value: Math.ceil(flight.frames / flight.every) - 1 }, tile: { value: new THREE.Vector2(...tile) },
    span: { value: new THREE.Vector4(flight.near, flight.far, SHORT, LONG) },
  },
  vertexShader: "varying vec2 p; void main() { p = uv; gl_Position = vec4(position.xy, 0., 1.); }",
  fragmentShader: `varying vec2 p; uniform sampler2D film, depth, unsure; uniform float at, blend, glow, last;
    uniform vec2 sheet, tile; uniform vec4 span; ${RAMP}
    float one(sampler2D s, float i, vec2 q) {
      vec2 cell = vec2(mod(i, sheet.x), floor(i / sheet.x));
      return texture2D(s, (cell + clamp(q, .5 / tile, 1. - .5 / tile)) / sheet).r; }
    float both(sampler2D s, vec2 q) { float i = min(floor(at), last); return mix(one(s, i, q), one(s, min(i + 1., last), q), fract(at)); }
    void main() {
      vec2 q = vec2(p.x, 1. - p.y);
      vec3 c = texture2D(film, p).rgb;
      float metres = span.x * pow(span.y / span.x, both(depth, q));
      c = mix(c, ramp(log(metres / span.z) / log(span.w / span.z)), blend);
      float u = smoothstep(.25, .6, both(unsure, q)) * glow;
      gl_FragColor = vec4(mix(c, vec3(.35, .95, 1.), u * .75), 1.); }`,
});
const flat = new THREE.Scene(), eye = new THREE.Camera();
flat.add(Object.assign(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), look), { frustumCulled: false }));

// Third person: the rebuilt buildings, the path and the car. Path coordinates have y down and z forward.
const third = view("third");
const turn = (p) => new THREE.Vector3(p[0], -p[1], -p[2]);
const world = new THREE.Scene();
world.background = new THREE.Color("#c9cdd1");
world.fog = new THREE.Fog("#c9cdd1", 260, 700);
world.add(new THREE.HemisphereLight("#ffffff", "#7d838a", 1.7));
const sun = new THREE.DirectionalLight("#ffffff", 2.2);
sun.position.set(120, 160, 90);
world.add(sun);

const path = flight.position.map(turn), count = voxels.length / 4, size = flight.cell;
const blocks = new THREE.InstancedMesh(new THREE.BoxGeometry(size, size, size), new THREE.MeshLambertMaterial(), count);
const put = new THREE.Matrix4(), tint = new THREE.Color();
const heights = new Float32Array(count);
for (let i = 0; i < count; i++) {
  const [x, y, z, g] = voxels.subarray(4 * i, 4 * i + 4);
  put.setPosition((x + 0.5) * size, -(y + 0.5) * size, -(z + 0.5) * size);
  blocks.setMatrixAt(i, put);
  const l = 0.3 + 0.45 * g / 255;
  blocks.setColorAt(i, tint.setRGB(l, l, l * 1.02));
  heights[i] = -(y + 0.5) * size;
}
blocks.frustumCulled = false;
world.add(blocks);
const floor = [...heights].sort((a, b) => a - b)[Math.floor(count * 0.005)] - size;
const grid = new THREE.GridHelper(1600, 80, "#a3a9af", "#b3b8bd");
grid.position.y = floor;
world.add(grid);

const line = (points, colour, opacity = 1) => new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),
  new THREE.LineBasicMaterial({ color: colour, transparent: opacity < 1, opacity }));
const curve = new THREE.CatmullRomCurve3(path), fine = curve.getPoints(400);
world.add(line(fine, "#6d747b", 0.6));
const trail = new Line2(new LineGeometry().setPositions(fine.flatMap((p) => [...p])), new LineMaterial({ color: "#1d2024", linewidth: 2.5 }));
world.add(trail);
const car = roadster(5);
world.add(car);

const reach = 40, half = [0.5 / flight.focal, 0.5 / flight.focal / flight.aspect];
const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => new THREE.Vector3(x * half[0], y * half[1], -1).multiplyScalar(reach));
const o = new THREE.Vector3();
const cone = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(
  corners.flatMap((c, i) => [o, c, c, corners[(i + 1) % 4]])), new THREE.LineBasicMaterial({ color: "#4a5057", transparent: true, opacity: 0.55 }));
world.add(cone);

const marks = flight.marks.map((m, i) => {
  const at = turn(m.at), colour = COLOURS[i % COLOURS.length], name = String.fromCharCode(65 + i);
  const ray = new Line2(new LineGeometry(), new LineMaterial({ color: new THREE.Color(colour).multiplyScalar(0.8), linewidth: 3 }));
  const dot = new THREE.Mesh(new THREE.SphereGeometry(2, 16, 12), new THREE.MeshBasicMaterial({ color: colour }));
  dot.position.copy(at);
  ray.frustumCulled = false;
  world.add(ray, dot);
  const row = $("rows").insertRow();
  row.innerHTML = `<td><i style="background:${colour}"></i>${name}</td><td></td><td></td>`;
  return { ...m, at, colour, name, ray, dot, row };
});
$("factor").textContent = flight.factor.toFixed(1);

const camera = new THREE.PerspectiveCamera(42, 16 / 9, 1, 3000);
const orbit = new OrbitControls(camera, $("third"));
Object.assign(orbit, { enableDamping: true, minDistance: 25, maxDistance: 420, maxPolarAngle: 1.52 });
const heart = new THREE.Vector3();

const axes = flight.rotation.map((r) => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(
  new THREE.Vector3(r[0], -r[1], -r[2]), new THREE.Vector3(-r[3], r[4], r[5]), new THREE.Vector3(-r[6], r[7], r[8]))));

/** A mark's value at a fractional keyframe, or null when it is out of view. */
function sample(m, key, field) {
  const i = m.keys.findIndex((k, j) => k <= key && (m.keys[j + 1] ?? -1) >= key);
  if (i < 0) return m.keys.at(-1) <= key && key - m.keys.at(-1) < 1 ? m[field].at(-1) : null;
  if (m.keys[i + 1] - m.keys[i] > 2) return null;
  const t = (key - m.keys[i]) / (m.keys[i + 1] - m.keys[i]), a = m[field][i], b = m[field][i + 1];
  return Array.isArray(a) ? a.map((x, j) => x + t * (b[j] - x)) : a + t * (b - a);
}

function tag(pen, x, y, dx, dy, colour, text, w, h) {
  pen.font = "600 13px system-ui, sans-serif";
  const wide = pen.measureText(text).width + 14;
  const bx = Math.min(Math.max(4, x + dx - (dx < 0 ? wide : 0)), w - wide - 4), by = Math.min(Math.max(4, y + dy - 11), h - 26);
  pen.strokeStyle = colour, pen.lineWidth = 1.5;
  pen.beginPath(), pen.moveTo(x, y), pen.lineTo(dx < 0 ? bx + wide : bx, by + 11), pen.stroke();
  pen.fillStyle = "rgba(16,18,20,.86)", pen.fillRect(bx, by, wide, 22);
  pen.fillStyle = colour, pen.fillRect(bx, by, 3, 22);
  pen.fillStyle = "#fff", pen.textBaseline = "middle", pen.fillText(text, bx + 8, by + 11.5);
}

let pointer = null, media = 0, started = false;
const near = (u) => [u[0] < 0.5 ? -18 : 18, u[1] < 0.5 ? -20 : 20];
first.box.addEventListener("pointermove", (e) => {
  const r = first.box.getBoundingClientRect();
  pointer = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height].map((x) => Math.min(0.999, Math.max(0, x)));
});
first.box.addEventListener("pointerleave", () => (pointer = null));
$("mode").addEventListener("change", (e) => (look.uniforms.blend.value = +e.target.value));
$("unsure").addEventListener("change", (e) => (look.uniforms.glow.value = +e.target.checked));
const label = () => ($("play").textContent = video.paused ? "Play" : "Pause");
$("play").addEventListener("click", () => (video.paused ? video.play() : video.pause()));
video.addEventListener("play", label), video.addEventListener("pause", label);
$("seek").addEventListener("input", (e) => { video.currentTime = +e.target.value * (flight.frames - 1) / flight.rate; });
const ramp = $("ramp").getContext("2d");

/** The frame on screen. The browser reports its time exactly where it can. */
const exact = "requestVideoFrameCallback" in video;
if (exact) {
  const next = (_, info) => { media = info.mediaTime; video.requestVideoFrameCallback(next); };
  video.requestVideoFrameCallback(next);
}

function draw() {
  requestAnimationFrame(draw);
  first.fit(), third.fit();
  const frame = Math.min(flight.frames - 1, (exact ? media : video.currentTime) * flight.rate + 0.01);
  const key = Math.min(frame / flight.step, path.length - 1.0001), k = Math.floor(key), t = key - k;

  look.uniforms.at.value = frame / flight.every;
  first.renderer.render(flat, eye);

  car.position.copy(curve.getPoint(key / (path.length - 1)));
  car.quaternion.slerpQuaternions(axes[k], axes[k + 1], t);
  cone.position.copy(car.position), cone.quaternion.copy(car.quaternion);
  trail.geometry.instanceCount = Math.max(1, Math.round(400 * key / (path.length - 1)));
  if (!started) {
    heart.copy(car.position), orbit.target.copy(car.position).add(new THREE.Vector3(-12, 0, -42));
    camera.position.copy(car.position).add(new THREE.Vector3(78, 34, 44)), started = true;
  }
  const moved = car.position.clone().sub(heart);
  camera.position.add(moved), orbit.target.add(moved), heart.copy(car.position);
  camera.aspect = third.width / third.height, camera.updateProjectionMatrix();
  orbit.update();

  const { pen: a, width: w, height: h } = first, { pen: b, width: W, height: H } = third;
  a.clearRect(0, 0, w, h), b.clearRect(0, 0, W, H);
  const later = [];
  for (const m of marks) {
    const xy = sample(m, key, "xy"), shown = xy !== null;
    m.ray.visible = m.dot.visible = shown;
    const cells = m.row.cells;
    cells[1].textContent = shown ? `${Math.round(sample(m, key, "predicted"))} m` : "–";
    cells[2].textContent = shown ? `${Math.round(sample(m, key, "motion"))} m` : "–";
    if (!shown) continue;
    const text = `${m.name}  ${Math.round(sample(m, key, "predicted"))} m`;
    const [x, y] = [xy[0] * w, xy[1] * h];
    a.strokeStyle = m.colour, a.lineWidth = 2;
    a.beginPath(), a.arc(x, y, 6, 0, 7), a.stroke();
    tag(a, x, y, ...near(xy), m.colour, text, w, h);
    m.ray.geometry.setPositions([...car.position, ...m.at]);
    const q = m.at.clone().project(camera);
    if (q.z < 1) later.push([(q.x + 1) / 2 * W, (1 - q.y) / 2 * H, m.colour, text]);
  }
  third.renderer.render(world, camera);
  for (const [x, y, colour, text] of later) if (x > 0 && x < W && y > 0 && y < H) tag(b, x, y, x < W / 2 ? -16 : 16, -18, colour, text, W, H);
  if (pointer) {
    const [x, y] = [pointer[0] * w, pointer[1] * h];
    tag(a, x, y, ...near(pointer), "#ffffff", `${Math.round(distanceAt(frame, ...pointer))} m`, w, h);
  }
  if (document.activeElement !== $("seek") || !video.paused) $("seek").value = frame / (flight.frames - 1);
  $("clock").textContent = `${(frame / flight.rate).toFixed(1)} s`;
}

{ // The colour scale, from the same fit as the shader.
  const c = [[-.0021, -.0007, -.0054], [.2516, .6775, 2.494], [8.3537, -3.5777, .3145], [-27.6687, 14.2647, -13.6492], [52.1761, -27.9436, 12.9442], [-50.7685, 29.0466, 4.2342], [18.6557, -11.4898, -5.602]];
  for (let i = 0; i < 160; i++) {
    const s = 1 - i / 159;
    ramp.fillStyle = `rgb(${[0, 1, 2].map((j) => 255 * Math.min(1, Math.max(0, c.reduceRight((v, r) => v * s + r[j], 0))))})`;
    ramp.fillRect(i, 0, 1, 10);
  }
}
window.demo = { video, camera, orbit, car, flight };
draw();
if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(label);
label();
