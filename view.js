import * as THREE from "three";
import { Gas } from "./gas.js";
import { roadster } from "./roadster.js";

// The look shared by both pages: the view lit by the depth map, the markers, and the car seen from the side.
const THIRD = 1, $ = (id) => document.getElementById(id);
const FONT = '"Geist Mono", ui-monospace, "SF Mono", monospace';
export const FINE = [256, 144];
export const NEAR = 6, FAR = 250;                                      // ends of the colour scale, metres
const SCALE = [[255, 226, 130], [255, 170, 51], [242, 72, 88], [150, 48, 172], [62, 46, 150]];      // near to far, evenly spaced
const page = () => Object.assign(new THREE.DataTexture(new Uint8Array(FINE[0] * FINE[1]), ...FINE, THREE.RedFormat), { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, unpackAlignment: 1 });
const sheet = page(), older = page();
const shot = new THREE.WebGLRenderTarget(4, 4, { samples: 4, type: THREE.HalfFloatType });
const field = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, depthBuffer: false });
const shared = { view: { value: shot.texture }, turn: { value: new THREE.Matrix3() }, lens: { value: new THREE.Vector4() }, px: { value: new THREE.Vector2() } };
const VERTEX = "varying vec2 p; void main() { p = position.xy; gl_Position = vec4(position.xy, 0., 1.); }";
const SHARED = `varying vec2 p; uniform sampler2D view; uniform mat3 turn; uniform vec4 lens; uniform vec2 px;
    float luma(vec2 uv) { return pow(dot(min(texture2D(view, uv).rgb, 1.), vec3(.25, .6, .15)), .4545); }
    vec2 placed(mat3 m, vec2 q) {                               // where a point of this view was in one of the network's pictures
      vec3 d = m * vec3(q * lens.xy, -1.); return d.z > 0. ? vec2(-1.) : vec2(.5 + .5 * d.x / -d.z / lens.z, .5 - .5 * d.y / -d.z / lens.w); }
    vec2 place(vec2 q) { return placed(turn, q); }`;
// The depth map spread over the view, at half its size. Its edges follow the picture's own edges.
// A new map takes over from the one before it gradually.
const spread = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
  depthTest: false, depthWrite: false, uniforms: { ...shared, t: { value: sheet }, was: { value: older }, turned: { value: new THREE.Matrix3() }, share: { value: 1 } }, vertexShader: VERTEX,
  fragmentShader: `${SHARED} uniform sampler2D t, was; uniform mat3 turned; uniform float share;
    float depth(vec2 q) {
      float now = texture2D(t, place(q)).r; vec2 b = placed(turned, q);
      return share >= 1. || min(min(b.x, 1. - b.x), min(b.y, 1. - b.y)) < 0. ? now : mix(texture2D(was, b).r, now, share); }
    void main() {
      vec2 uv = .5 + .5 * p; float l = luma(uv), f = 0., w = 0.;
      for (int i = 0; i < 16; i++) {
        float a = float(i) * 2.39996, d = 13. * sqrt((float(i) + .3) / 16.); vec2 o = vec2(cos(a), sin(a)) * d * px;
        float k = exp(-pow((luma(uv + o) - l) * 14., 2.)) + .002; f += k * depth(p + 2. * o); w += k; }
      gl_FragColor = vec4(f / w, 0., 0., 1.); }`,
}));
const over = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
  depthTest: false, depthWrite: false,
  uniforms: { ...shared, depth: { value: field.texture }, on: { value: 0 }, sweep: { value: 9 }, soft: { value: 0.06 } }, vertexShader: VERTEX,
  fragmentShader: `${SHARED} uniform sampler2D depth; uniform float on, sweep, soft;
    const vec3 scale[5] = vec3[5](${SCALE.map((c) => `vec3(${c.map((v) => (v / 255).toFixed(3))})`)});
    vec3 ramp(float f) { float k = clamp(f, 0., 1.) * 4.; int i = min(int(k), 3); return mix(scale[i], scale[i + 1], k - float(i)); }
    void main() {
      vec2 uv = .5 + .5 * p, q = place(p); float l = luma(uv);
      float inside = on * smoothstep(-.001, soft, min(min(q.x, 1. - q.x), min(q.y, 1. - q.y)));
      float f = texture2D(depth, uv).r;
      float ex = luma(uv + vec2(1.5 * px.x, 0.)) - luma(uv - vec2(1.5 * px.x, 0.)), ey = luma(uv + vec2(0., 1.5 * px.y)) - luma(uv - vec2(0., 1.5 * px.y));
      float edge = smoothstep(.04, .4, length(vec2(ex, ey)));
      vec3 c = ramp(f); float near = 1. - f;
      float body = .10 + 1.25 * pow(l, 1.5) + .1 * near * near;
      vec3 lit = c * body * mix(.85, 1.1, near) + vec3(.16) * l * l + c * edge * .5;
      float k = f * 12., line = 1. - smoothstep(0., 1.4, abs(fract(k - .5) - .5) / max(fwidth(k), 1e-4));
      lit += c * line * .22 * step(f, .98) * step(.02, f) * (1. - smoothstep(.25, .8, fwidth(k)));
      float ring = exp(-pow((f - sweep) * 26., 2.)); lit += (c * .7 + .12) * ring * .55;
      vec3 plain = vec3(.50, .51, .54) * pow(l, 1.6);
      vec3 outc = mix(plain, lit, inside) * (1. - .38 * smoothstep(.55, 1.5, length(p)));
      gl_FragColor = vec4(outc, 1.); }`,
}));
over.frustumCulled = spread.frustumCulled = false;
const glass = new THREE.Scene().add(over), blur = new THREE.Scene().add(spread), flat = new THREE.Camera();

/** The overlay's colour for a distance, a little lighter for lines. */
function colour(metres) {
  const f = Math.max(0, Math.min(4, (4 * Math.log(metres / NEAR)) / Math.log(FAR / NEAR))), k = Math.min(3, Math.floor(f));
  return `rgb(${SCALE[k].map((v, c) => Math.round(90 + 0.65 * (v + (f - k) * (SCALE[k + 1][c] - v)))).join()})`;
}

/** The nearest predicted surface in five directions, as { point, metres }. frame = { fine, position, turned }, lens = { focal, aspect }. */
export function nearest(frame, lens) {
  const found = [], [w, h] = FINE;
  for (let k = 0; k < 5; k++) {
    let best = null;
    for (let i = Math.floor((w * (k + 0.15)) / 5); i < (w * (k + 0.85)) / 5; i += 4) for (let j = Math.floor(h * 0.3); j < h * 0.72; j += 4) {
      const z = NEAR * (FAR / NEAR) ** (frame.fine[j * w + i] / 255), x = ((i + 0.5) / w - 0.5) / lens.focal, y = (0.5 - (j + 0.5) / h) / lens.aspect / lens.focal, metres = z * Math.hypot(1, x, y);
      if (z < 160 && (!best || metres < best.metres)) best = { metres, point: new THREE.Vector3(x * z, y * z, -z) };
    }
    if (best) best.point.applyQuaternion(frame.turned).add(frame.position), found.push(best);
  }
  return found;
}

function ink(pen, front, box, s, frame, found, ahead, w, h) {
  pen.clearRect(0, 0, w, h);
  pen.textBaseline = "middle", pen.lineCap = "butt";
  const screen = (p) => { const q = p.clone().project(front); return q.z < 1 ? [((q.x + 1) / 2) * w, ((1 - q.y) / 2) * h] : null; };
  ahead.forEach(({ x, y, z, yaw }, i) => {                      // the way ahead, as pairs of short bars
    const across = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw)), mid = new THREE.Vector3(x, y - 1.1, z);
    const a = screen(mid.clone().addScaledVector(across, -0.9)), b = screen(mid.addScaledVector(across, 0.9));
    if (!a || !b) return;
    pen.strokeStyle = `rgba(255,255,255,${0.75 * (1 - (i + 3) / 17)})`, pen.lineWidth = Math.max(1, 5 / (i + 3));
    for (const [from, to] of [[a, b], [b, a]]) pen.beginPath(), pen.moveTo(...from), pen.lineTo(from[0] + (to[0] - from[0]) * 0.32, from[1] + (to[1] - from[1]) * 0.32), pen.stroke();
  });
  for (const { point, metres, gap } of found) {
    const p = screen(point);
    if (!p || p[0] < 20 || p[0] > w - 20 || p[1] < 12 || p[1] > h - 90 || (p[0] > w - box.offsetWidth - 90 && p[1] < box.offsetHeight + 50)) continue;
    const left = gap ?? metres - point.distanceTo(frame.position) + point.distanceTo(s.position), c = colour(left), [x, y] = p, base = [w / 2 + (x - w / 2) * 0.12, h * 0.84];
    const fade = pen.createLinearGradient(...base, x, y);
    fade.addColorStop(0, "rgba(255,255,255,0)"), fade.addColorStop(1, c);
    pen.strokeStyle = fade, pen.lineWidth = 1, pen.beginPath(), pen.moveTo(...base), pen.lineTo(x, y), pen.stroke();
    pen.strokeStyle = "#fff", pen.lineWidth = 1.5, pen.beginPath();
    for (const [i, j] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) pen.moveTo(x + 9 * i, y + 4 * j), pen.lineTo(x + 9 * i, y + 9 * j), pen.lineTo(x + 4 * i, y + 9 * j);
    pen.stroke(), pen.fillStyle = c, pen.fillRect(x - 1.5, y - 1.5, 3, 3);
    const flip = x > w - 110 ? -1 : 1, number = `${Math.round(left)}`;
    pen.textAlign = flip > 0 ? "left" : "right", pen.shadowColor = "rgba(0,0,0,.9)", pen.shadowBlur = 6;
    pen.font = `500 17px ${FONT}`, pen.fillStyle = "#fff", pen.fillText(number, x + (flip > 0 ? 17 : -29), y);
    const wide = pen.measureText(number).width;
    pen.font = `400 11px ${FONT}`, pen.fillStyle = "rgba(255,255,255,.7)", pen.fillText("m", x + (flip > 0 ? 21 + wide : -17), y + 2);
    pen.shadowBlur = 0, pen.textAlign = "left";
  }
}

export class View {
  /** at(time) gives the car's state. lens = { focal, aspect } of the depth maps. room = how much of their view the screen shows. */
  constructor(renderer, city, at, lens, room) {
    Object.assign(this, { renderer, city, lens, room, flank: 1, far: 9, box: $("corner"), pen: $("ink").getContext("2d") });
    renderer.autoClear = false;
    // Only the side view shows the car and its gas.
    const pmrem = new THREE.PMREMGenerator(renderer), sky = new THREE.Scene().add(city.sky.clone());
    this.car = roadster(1, pmrem.fromScene(sky, 0, 0.1, 100).texture), this.gas = new Gas(at);
    for (const o of [this.car, this.gas.mesh]) o.traverse((c) => c.layers.set(THIRD));
    this.use(city);
    this.front = new THREE.PerspectiveCamera(50, 16 / 9, 0.5, 6000), this.side = new THREE.PerspectiveCamera(38, 16 / 10, 0.3, 6000);
    this.side.layers.enable(THIRD);
  }

  /** Put the car in a world: { scene, solid(x, y, z, margin), chase }. With chase the corner camera sits behind the car, not beside it. */
  use(world) {
    if (this.city === world && this.car.parent) return;
    this.city = world;
    world.scene.traverse((o) => { if (o.isLight) o.layers.enable(THIRD); });
    world.scene.add(this.car, this.gas.mesh);
  }

  fit(w, h) {
    const ratio = Math.min(devicePixelRatio, 1.5), canvas = $("ink"), { box, side } = this;
    if (canvas.width === Math.round(w * ratio) && canvas.height === Math.round(h * ratio)) return;
    this.renderer.setPixelRatio(ratio), this.renderer.setSize(w, h, false);
    shot.setSize(Math.round(w * ratio), Math.round(h * ratio)), field.setSize(Math.round((w * ratio) / 2), Math.round((h * ratio) / 2)), shared.px.value.set(1 / (w * ratio), 1 / (h * ratio));
    canvas.width = Math.round(w * ratio), canvas.height = Math.round(h * ratio), this.pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    const wide = Math.round(Math.max(Math.min(240, w * 0.5), Math.min(w * 0.3, 520))), tall = Math.round(wide * 0.6);
    Object.assign(box.style, { width: `${wide}px`, height: `${tall}px` });
    side.aspect = wide / tall, side.updateProjectionMatrix();
  }

  /** The corner camera stays level beside the car, on whichever side has room. */
  beside(s, snap) {
    const across = new THREE.Vector3(Math.cos(s.yaw), 0, -Math.sin(s.yaw)), room = (k) => { for (let d = 2; d < 10; d += 0.5) if (this.city.solid(s.x + k * d * across.x, s.y + 0.1 * d, s.z + k * d * across.z, 0.8)) return d - 0.5; return 10; };
    if (this.city.chase) {
      const forward = new THREE.Vector3(-Math.sin(s.yaw), 0, -Math.cos(s.yaw));
      this.side.position.copy(s.position).addScaledVector(forward, -7.5).addScaledVector(across, 4.2).add(new THREE.Vector3(0, 1.6, 0));
      return this.side.lookAt(s.position.clone().addScaledVector(forward, 2).add(new THREE.Vector3(0, 0.3, 0)));
    }
    const here = room(this.flank);
    if (here < 5 && room(-this.flank) > here + 2) this.flank = -this.flank, snap = true;
    const reach = Math.max(2.8, Math.min(9, here - 0.6));
    this.far = snap ? reach : this.far + 0.08 * (reach - this.far);
    this.side.position.copy(s.position).addScaledVector(across, this.flank * this.far).add(new THREE.Vector3(0, 0.12 * this.far, 0));
    this.side.lookAt(s.position.clone().add(new THREE.Vector3(Math.sin(s.yaw), 0.1, Math.cos(s.yaw)).multiplyScalar(1.1)));
  }

  /** s = the car, eye = { position, turned } of the camera, frame = the depth map, prior = the map before it, found = markers, ahead = the path, film = a scene to show instead of the city. */
  draw({ time, s, eye, frame, prior, found, ahead, snap, film }) {
    const { renderer, front, side, box, lens } = this, w = innerWidth, h = innerHeight, u = over.material.uniforms, v = spread.material.uniforms;
    this.fit(w, h);
    const wide = 0.5 / lens.focal, high = wide / lens.aspect, tan = this.room * Math.min(wide / (w / h), high);
    front.fov = (2 * Math.atan(tan) * 180) / Math.PI, front.aspect = w / h, front.updateProjectionMatrix();
    front.position.copy(eye.position), front.quaternion.copy(eye.turned), front.updateMatrixWorld();
    u.on.value = frame ? 1 : 0, u.soft.value = film ? 0 : 0.06;      // the depth of a video covers all of it
    if (frame) {
      if (sheet.image.data !== frame.fine) sheet.image.data = frame.fine, sheet.needsUpdate = true;
      u.turn.value.setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(frame.turned.clone().invert().multiply(eye.turned)));
      const turnOf = (f) => new THREE.Matrix4().makeRotationFromQuaternion(f.turned.clone().invert().multiply(eye.turned)), gap = prior ? frame.shown - prior.shown : 9;
      v.share.value = gap < 0.5 ? Math.min(1, (time - frame.shown) / gap) : 1;
      if (v.share.value < 1) {
        if (older.image.data !== prior.fine) older.image.data = prior.fine, older.needsUpdate = true;
        v.turned.value.setFromMatrix4(turnOf(prior));
      }
      u.sweep.value = film || gap < 0.3 ? 9 : ((time - frame.time) / 0.9) * 1.1;      // the pulse marks a new map when they come slowly
      u.lens.value.set(tan * front.aspect, tan, wide, high);
    }
    film?.show((tan * front.aspect) / wide, tan / high);
    renderer.setRenderTarget(shot), renderer.clear(), renderer.render(film?.scene ?? this.city.scene, film ? flat : front);
    renderer.setRenderTarget(field), renderer.render(blur, flat), renderer.setRenderTarget(null);
    renderer.setScissorTest(false), renderer.setViewport(0, 0, w, h), renderer.clear(), renderer.render(glass, flat);
    this.car.position.copy(s.position), this.car.quaternion.copy(s.turned), this.beside(s, snap), this.gas.update(time, side.position);
    const r = box.getBoundingClientRect(), y = h - r.bottom;
    renderer.setScissorTest(true), renderer.setScissor(r.left, y, r.width, r.height), renderer.setViewport(r.left, y, r.width, r.height);
    renderer.clear(), renderer.render(this.city.scene, side), renderer.setScissorTest(false);
    ink(this.pen, front, box, s, frame, found, ahead, w, h);
  }
}
