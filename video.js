import * as THREE from "three";
import { loadCity } from "./city.js";
import { loadGate } from "./gate.js";
import { get } from "./get.js";
import { TURN, pose } from "./motion.js";
import { FINE, View, nearest } from "./view.js";

// Real drone video with the network's depth over it. The car flies each drone's path through a model of the same place.
const BASE = "data/sf/", TICK = 1 / 60;
const $ = (id) => document.getElementById(id), state = $("state"), seek = $("seek");
const renderer = new THREE.WebGLRenderer({ canvas: $("gl"), antialias: true, powerPreference: "high-performance" });
const flight = await (await get(`${BASE}flight.json`)).json();
const film = Object.assign(document.createElement("video"), { src: `${BASE}clip.mp4`, muted: true, loop: true, playsInline: true, preload: "auto" });
const [city, gate, maps] = await Promise.all([loadCity(renderer, `${BASE}city/`), loadGate(BASE), readMaps(), new Promise((done) => film.addEventListener("loadeddata", done, { once: true }))]);
const worlds = { city, gate }, last = flight.shots.at(-1).end - 0.02;

/** Every depth map, as rows of bytes. */
async function readMaps() {
  const [w, h] = FINE, list = [];
  for (let n = 0; n < flight.sheets; n++) {
    const image = new Image();
    image.src = `${BASE}depth${n}.webp`, await image.decode();
    const pen = new OffscreenCanvas(image.width, image.height).getContext("2d", { willReadFrequently: true });
    pen.drawImage(image, 0, 0);
    for (let k = 0; k < flight.columns * flight.rows && list.length < flight.times.length; k++) {
      const rgba = pen.getImageData((k % flight.columns) * w, Math.floor(k / flight.columns) * h, w, h).data, map = new Uint8Array(w * h);
      for (let i = 0; i < map.length; i++) map[i] = rgba[4 * i];
      list.push(map);
    }
  }
  return list;
}

// Each shot has its drone's camera at even steps of time, and a smoothed copy of that path for the car, with its nose along it.
for (const shot of flight.shots) {
  const spots = shot.position.map((p) => new THREE.Vector3(...p)), curve = new THREE.CatmullRomCurve3(spots), skip = shot.skip ?? 0, long = (spots.length - 1) * shot.apart;
  const turns = shot.rotation.map((r) => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(r[0], r[1], r[2], 0, r[3], r[4], r[5], 0, r[6], r[7], r[8], 0, 0, 0, 0, 1)));
  shot.drone = (time) => {
    const k = Math.max(0, Math.min(spots.length - 1.001, (time - shot.start + skip) / shot.apart)), i = Math.floor(k);
    return { position: curve.getPoint(k / (spots.length - 1)), turned: turns[i].clone().slerp(turns[i + 1], k - i) };
  };
  const track = Array.from({ length: Math.ceil((shot.end - shot.start) / TICK) + 1 }, (_, n) => {
    const middle = new THREE.Vector3();
    let sum = 0;
    for (let d = -0.6; d <= 0.6; d += 0.1) {
      const w = Math.exp(-((d / 0.3) ** 2));
      middle.addScaledVector(curve.getPoint(Math.max(0, Math.min(long, n * TICK + skip + d)) / long), w), sum += w;
    }
    return { position: middle.divideScalar(sum) };
  });
  const near = (n) => track[Math.max(0, Math.min(track.length - 1, n))], span = (n) => [Math.max(0, n - 18), Math.min(track.length - 1, n + 18)];
  track.forEach((s, n) => {
    const [from, to] = span(n), way = near(to).position.clone().sub(near(from).position);
    Object.assign(s, { x: s.position.x, y: s.position.y, z: s.position.z, yaw: Math.atan2(-way.x, -way.z), pitch: Math.atan2(way.y, Math.hypot(way.x, way.z)), speed: way.length() / ((to - from) * TICK) });
  });
  track.forEach((s, n) => { const [from, to] = span(n); s.rate = -Math.atan2(Math.sin(near(to).yaw - near(from).yaw), Math.cos(near(to).yaw - near(from).yaw)) / ((to - from) * TICK); });
  track.forEach((s) => { s.turn = Math.max(-1, Math.min(1, (3 * s.rate) / TURN)), s.turned = pose({ ...s, turn: s.turn * TURN }); });      // gentle turns, leaned into a little more
  shot.car = (time) => {
    if (time < shot.start) return null;
    const k = Math.min(track.length - 1.001, (time - shot.start) / TICK), i = Math.floor(k), a = track[i], b = track[i + 1], t = k - i, position = a.position.clone().lerp(b.position, t);
    return { ...a, x: position.x, y: position.y, z: position.z, position, turned: a.turned.clone().slerp(b.turned, t) };
  };
  shot.lens = { focal: shot.focal, aspect: flight.aspect };
}
const shotAt = (time) => flight.shots.find((s) => time < s.end) ?? flight.shots.at(-1);
let now = flight.shots[0];
const at = (time) => now.car(time);                             // the gas starts afresh in each shot

const view = new View(renderer, worlds[now.scene], at, now.lens, 1);
const picture = new THREE.VideoTexture(film);
picture.colorSpace = THREE.SRGBColorSpace;
const screen = {
  scene: new THREE.Scene().add(Object.assign(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial({ map: picture, depthTest: false, toneMapped: false })), { frustumCulled: false })),
  show(x, y) { picture.repeat.set(x, y), picture.offset.set((1 - x) / 2, (1 - y) / 2); },
};

// The frame on screen, and when it got there.
let shown = 0, since = performance.now(), wanted = null;
const follow = (stamp, { mediaTime }) => { shown = mediaTime, since = performance.now(), film.requestVideoFrameCallback(follow); };
film.requestVideoFrameCallback?.(follow);
const go = (time) => { if (film.seeking) wanted = time; else film.currentTime = time; };
film.addEventListener("seeked", () => { if (wanted !== null) film.currentTime = wanted, wanted = null; });
seek.addEventListener("input", () => { film.pause(), go(+seek.value * last); });
const toggle = () => (film.paused ? film.play() : film.pause());
addEventListener("keydown", (e) => { if (e.key === " ") { e.preventDefault(); if (!e.repeat) toggle(); } });
$("gl").addEventListener("click", toggle);

const frames = maps.map((fine, i) => ({ fine, time: flight.times[i], ...shotAt(flight.times[i] + 0.001).drone(flight.times[i]) }));
/** The depth map of the frame on screen. */
function frameAt(time) {
  let lo = 0, hi = frames.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (frames[mid].time <= time + 0.004) lo = mid; else hi = mid - 1; }
  return frames[lo];
}
const marks = new Map();
/** Markers hold for a moment, so that they can be read. */
function marksAt(time, shot) {
  const k = Math.floor(time / 0.4), frame = frameAt(Math.max(shot.start, k * 0.4));
  if (!marks.has(k)) marks.set(k, nearest(frame, shot.lens).map((m) => ({ ...m, from: frame.position })));
  return marks.get(k);
}

let before = 0;
function draw() {
  requestAnimationFrame(draw);
  if (!film.requestVideoFrameCallback) shown = film.currentTime, since = performance.now();
  const time = Math.min(last, shown + 0.0005), shot = shotAt(time);
  const smooth = Math.min(shot.end - 0.001, time + (film.paused ? 0 : Math.min(shot.apart, (performance.now() - since) / 1000)));
  const cut = shot !== now;
  if (cut) now = shot, view.lens = shot.lens, view.use(worlds[shot.scene]), document.body.dataset.shot = shot.scene;
  const s = shot.car(smooth), eye = shot.drone(time);
  const found = shot.metres ? marksAt(time, shot).map((m) => ({ ...m, gap: Math.max(0, m.metres - m.point.distanceTo(m.from) + m.point.distanceTo(eye.position)) })) : [];
  const ahead = Array.from({ length: 14 }, (_, i) => shot.car(Math.min(shot.end - 0.001, time + 0.3 + i * 0.14)));
  view.draw({ time: smooth, s, eye, frame: frameAt(time), found, ahead, snap: cut || Math.abs(smooth - before) > 0.5, film: screen });
  before = smooth;
  // The picture dips to black across a cut and where the video starts over.
  const edge = Math.min(...flight.shots.flatMap((q) => [Math.abs(time - q.start), Math.abs(time - q.end)]));
  document.body.style.setProperty("--lit", Math.min(1, edge / 0.3).toFixed(3));
  $("speed").textContent = Math.round(s.speed * 3.6), $("height").textContent = Math.round(s.y);
  if (document.activeElement !== seek || !film.paused) seek.value = time / last;
  seek.style.setProperty("--at", seek.value);
  const text = film.paused ? "Paused" : "";
  if (state.textContent !== text) state.textContent = text;
}
document.body.dataset.shot = now.scene;
window.demo = { film, flight, worlds, view, at, frames, frameAt, marksAt, shotAt, get time() { return shown; } };
film.play().catch(() => {});
requestAnimationFrame(draw);
