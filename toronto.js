import * as THREE from "three";
import { loadCity } from "./city.js";
import { Eye, EYE, SERVED, askNetwork, canRun, warm } from "./sense.js";
import { CLIMB, CRUISE, TURN, advance, pose, start } from "./motion.js";
import { FAR, FINE, NEAR, View, nearest } from "./view.js";

const TICK = 1 / 60, LENS = { focal: EYE.focal, aspect: EYE.width / EYE.height };
const $ = (id) => document.getElementById(id), state = $("state"), seek = $("seek");
// The site that serves the page can limit its loads. It names an address that answers 429 once the limit is reached.
const gate = document.querySelector('meta[name="gate"]')?.content;
if (gate && (await fetch(gate, { method: "POST" }).then((r) => r.status, () => 0)) === 429) {
  state.textContent = "The demo has reached its limit for this month.";
  throw new Error(state.textContent);
}
warm();
const renderer = new THREE.WebGLRenderer({ canvas: $("gl"), antialias: true, powerPreference: "high-performance" });
const city = await loadCity(renderer).catch((e) => { state.textContent = "The city did not load. Reload the page."; throw e; }), eye = new Eye(renderer, city.scene);
let exact = !(await canRun());
const blocked = (x, y, z) => city.solid(x, y, z, 2.2) || y > 420 || x < city.low[0] + 30 || x > city.high[0] - 30 || -z < city.low[1] + 30 || -z > city.high[1] - 30;

// The flight is recorded every tick. The bar moves through it.
let log = [], frames = [], now = 0, live = true, playing = !SERVED, version = 0, waiting = false;
// The flight starts high over the harbour, facing the city and the CN Tower. On the local server it starts paused and low, among the trees short of the Pier 6 building.
const [px, pz] = [city.pier[0], -city.pier[1]], away = Math.hypot(city.tower[0] - px, -city.tower[1] - pz), [BACK, ASIDE, HIGH] = SERVED ? [120, 40, 4] : [450, 0, 150];
const [dx, dz] = [(city.tower[0] - px) / away, (-city.tower[1] - pz) / away];
const [sx, sz] = [px - BACK * dx + ASIDE * dz, pz - BACK * dz - ASIDE * dx];
const first = start(sx, HIGH, sz, Math.atan2(sx - px, sz - pz)), want = { turn: 0, climb: 0 }, keys = new Set();
let body = { ...first };
const remember = () => log.push({ ...body, frame: frames.length - 1 });
remember();

const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
/** The recorded state at a time, between ticks. */
function at(time) {
  if (time < 0 || log.length === 0) return null;
  const k = Math.min(log.length - 1, time / TICK), i = Math.floor(k), a = log[i], b = log[Math.min(i + 1, log.length - 1)], t = k - i;
  return { ...a, position: new THREE.Vector3(a.x, a.y, a.z).lerp(new THREE.Vector3(b.x, b.y, b.z), t), turned: pose(a, qa).clone().slerp(pose(b, qb), t), turn: a.turn / TURN };
}
const view = new View(renderer, city, at, LENS, 0.88);             // leaves room around the screen for a turn
const eyeOf = (s) => s.position.clone().add(new THREE.Vector3(0, 0.15, -1.4).applyQuaternion(s.turned));

/** Metres from the car's nose to whatever is straight ahead, up to 6, from the simulator. It reads 0 once the car is held against it. */
function bumper(s) {
  const ahead = new THREE.Vector3(0, 0, -1).applyQuaternion(s.turned ?? pose(s)), nose = 2.1;
  for (let d = 0; d < 6; d += 0.25) if (city.solid(s.x + (nose + d) * ahead.x, s.y + (nose + d) * ahead.y, s.z + (nose + d) * ahead.z, 0)) return d < 3 && s.speed < 0.75 * CRUISE ? 0 : d;
  return 6;
}

/** Fly on from the moment on the bar. */
function resume() {
  if (live) return;
  const k = Math.round(now / TICK);
  log.length = k + 1, body = { ...log[k] }, frames.length = body.frame + 1;
  version++, live = playing = true;
}

let lead = 0.28;
async function look() {
  if (waiting || !live || (!playing && frames.length)) return;
  waiting = true;
  // The map is on screen about lead seconds after its picture is taken, so the picture faces where the car will face by then.
  const s = at(now), position = eyeOf(s), soon = { ...body }, time = now, mine = version;
  for (let t = 0; t < lead; t += TICK) advance(soon, want, TICK);
  const turned = pose(soon);
  try {
    const picture = await eye.look(position, turned), close = exact || bumper(s) < 6 ? eye.truth() : null;      // the network cannot judge a blank wall at arm's length
    const full = close ?? (await askNetwork(picture));
    if (mine === version) {
      const codes = new Uint8Array(FINE[0] * FINE[1]);
      for (let j = 0; j < FINE[1]; j++) for (let i = 0; i < FINE[0]; i++) codes[j * FINE[0] + i] = Math.max(0, Math.min(255, (255 * Math.log(Math.abs(full[Math.floor(((j + 0.5) * EYE.height) / FINE[1]) * EYE.width + Math.floor(((i + 0.5) * EYE.width) / FINE[0])]) / NEAR)) / Math.log(FAR / NEAR)));
      lead += 0.3 * (Math.min(0.8, 1.5 * (now - time)) - lead);      // a map arrives after one delay and stays for another
      frames.push({ fine: codes, position, turned, time, shown: now });
      if (frames.length === 1) log[0].frame = 0;
    }
  } catch { exact = true; }
  waiting = false;
}

const toggle = () => { playing = !playing; if (playing && !live && now >= log.length * TICK - 0.05) resume(); };
const BOUND = { w: "down", s: "up", a: "left", d: "right", arrowleft: "left", arrowright: "right", arrowup: "up", arrowdown: "down" };
addEventListener("keydown", (e) => {
  const k = BOUND[e.key.toLowerCase()];
  if (e.key === " ") { e.preventDefault(); if (!e.repeat) toggle(); }
  if (!k || e.metaKey || e.ctrlKey) return;
  e.preventDefault(), resume(), playing = true, keys.add(k);
});
addEventListener("keyup", (e) => keys.delete(BOUND[e.key.toLowerCase()]));
addEventListener("blur", () => keys.clear());

// A finger steers by how far it has moved from where it landed. A tap pauses.
const stick = { turn: 0, climb: 0 }, REACH = 70;
let finger = null;
$("gl").addEventListener("pointerdown", (e) => { if (e.pointerType !== "mouse" && !finger) finger = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: false }; });
addEventListener("pointermove", (e) => {
  if (e.pointerId !== finger?.id) return;
  const x = e.clientX - finger.x, y = e.clientY - finger.y;
  if (!finger.moved && Math.hypot(x, y) < 10) return;
  if (!finger.moved) finger.moved = true, resume(), playing = true;
  stick.turn = Math.max(-1, Math.min(1, x / REACH)), stick.climb = Math.max(-1, Math.min(1, -y / REACH));
});
const lift = (e) => { if (e.pointerId !== finger?.id) return; if (!finger.moved) toggle(); finger = null, stick.turn = stick.climb = 0; };
addEventListener("pointerup", lift), addEventListener("pointercancel", lift);
seek.addEventListener("input", () => { live = playing = false, keys.clear(), now = +seek.value * (log.length - 1) * TICK; });

function tick() {
  const on = (k) => (keys.has(k) ? 1 : 0);
  want.turn = on("right") - on("left") + stick.turn, want.climb = on("up") - on("down") + stick.climb;
  advance(body, want, TICK, blocked), now += TICK, remember();
}

/** The distances to show: the nearest surfaces, or just the way ahead when it is close. */
function ranges(frame, s) {
  const gap = bumper(s);
  return gap < 6 ? [{ point: s.position.clone().add(new THREE.Vector3(0, 0, -12).applyQuaternion(s.turned)), gap }] : nearest(frame, LENS);
}

/** Where the car goes next if it keeps turning and climbing as it does now, one place every eighth of a second. */
function ahead(s) {
  const ghost = { ...s, turn: s.turn * TURN }, plan = { turn: s.turn, climb: s.pitch / CLIMB }, places = [];
  for (let i = 1; i <= 16; i++) {
    for (let k = 0; k < 5; k++) advance(ghost, plan, 0.025);
    if (i > 2) places.push({ ...ghost });
  }
  return places;
}

let before = performance.now(), spare = 0, wasLive = true;
function draw(stamp) {
  requestAnimationFrame(draw);
  const passed = Math.min(0.1, Math.max(0, stamp - before) / 1000), end = () => (log.length - 1) * TICK;
  before = stamp;
  if (live && playing) {
    if (frames.length) for (spare += passed; spare >= TICK; spare -= TICK) tick();
    look();
  } else if (live) look();
  else if (playing) { now = Math.min(end(), now + passed); if (now >= end()) playing = false; }
  const s = at(now), frame = frames[s.frame];

  view.draw({ time: now, s, eye: { position: eyeOf(s), turned: s.turned }, frame, prior: frames[s.frame - 1], found: frame ? ranges(frame, s) : [], ahead: ahead(s), snap: live !== wasLive });
  wasLive = live, $("speed").textContent = Math.round(s.speed * 3.6), $("height").textContent = Math.round(s.y);
  const heading = (((-s.yaw * 180) / Math.PI) % 360 + 360) % 360;      // clockwise from north, which is -z
  $("heading").textContent = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(heading / 45) % 8], $("compass").style.setProperty("--north", `${-heading}deg`);

  if (live) seek.value = 1; else if (document.activeElement !== seek || playing) seek.value = now / Math.max(TICK, end());
  seek.style.setProperty("--at", seek.value);
  const text = !frames.length ? "Loading the network" : !playing ? "Paused" : exact ? "The network does not run in this browser. The depth shown is exact, not the network's." : "";
  if (state.textContent !== text) state.textContent = text;
}
window.demo = { get body() { return body; }, get log() { return log; }, get frames() { return frames; }, want, keys, city, renderer, at, view, ranges, get now() { return now; } };
requestAnimationFrame(draw);
