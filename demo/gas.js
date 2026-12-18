import * as THREE from "three";
import { NOZZLES } from "./roadster.js";

// White gas from the car's nozzles, after the footage of the real car: narrow jets that start clear, whiten and tear into
// clouds. Everything is worked out from the recorded flight, so it also runs backwards.
const RATE = 50, LIFE = 1.5, STEPS = 24, REACH = 2.6, MOST = Math.ceil(RATE * LIFE + 2) * NOZZLES.length;
const hash = (a, b) => { const x = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453; return x - Math.floor(x); };

/** Tileable cloud noise: broad lumps in red, finer ones in green. */
function noise(size = 256) {
  const lumps = (cells, seed) => (x, y) => {                    // distance to the nearest of scattered points, which gives rounded billows
    const u = (x / size) * cells, v = (y / size) * cells, i = Math.floor(u), j = Math.floor(v);
    let best = 9;
    for (let b = j - 1; b <= j + 1; b++) for (let a = i - 1; a <= i + 1; a++) {
      const k = ((a + cells) % cells) + cells * ((b + cells) % cells);
      best = Math.min(best, Math.hypot(a + hash(k, seed) - u, b + hash(k, seed + 5) - v));
    }
    return 1 - Math.min(1, best);
  };
  const a = lumps(5, 1), b = lumps(11, 2), c = lumps(23, 3), d = lumps(47, 4), data = new Uint8Array(4 * size * size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const [p, q, r, s] = [a(x, y), b(x, y), c(x, y), d(x, y)];
    data.set([255 * (0.55 * p + 0.3 * q + 0.15 * r), 255 * (0.5 * q + 0.3 * r + 0.2 * s), 0, 255], 4 * (y * size + x));
  }
  const t = new THREE.DataTexture(data, size, size);
  t.wrapS = t.wrapT = THREE.RepeatWrapping, t.minFilter = THREE.LinearMipmapLinearFilter, t.magFilter = THREE.LinearFilter, t.generateMipmaps = true, t.needsUpdate = true;
  return t;
}
const SHADE = "vec3 shade(float lit) { return mix(vec3(.50, .56, .66), vec3(1.), lit); }";

export class Gas {
  /** at(time) gives { position, turned, speed, turn } from the recording, or null before its start. */
  constructor(at) {
    this.at = at, this.mesh = new THREE.Group();
    const cloud = { value: noise() }, material = (vertexShader, fragmentShader) => new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, uniforms: { cloud }, vertexShader, fragmentShader: `${fragmentShader}` });

    const g = new THREE.InstancedBufferGeometry().copy(new THREE.PlaneGeometry(2, 2));
    this.place = new THREE.InstancedBufferAttribute(new Float32Array(4 * MOST), 4), this.look = new THREE.InstancedBufferAttribute(new Float32Array(3 * MOST), 3);
    g.setAttribute("place", this.place), g.setAttribute("look", this.look);
    this.puffs = new THREE.Mesh(g, material(`attribute vec4 place; attribute vec3 look; varying vec2 q; varying vec3 l;
      void main() { q = position.xy; l = look; vec4 v = viewMatrix * vec4(place.xyz, 1.); v.xy += position.xy * place.w; gl_Position = projectionMatrix * v; }`,
    `uniform sampler2D cloud; varying vec2 q; varying vec3 l; ${SHADE}
      float body(vec2 p) {                                      // a ball eaten away by the noise, more as it ages
        vec2 o = p * .12 + vec2(l.y * 7.3, l.y * 3.1); float n = texture2D(cloud, o).r * .62 + texture2D(cloud, o * 2.3 + l.z * .05).g * .38;
        return 1.05 - dot(p, p) - (.95 + 1.1 * l.z) * (1. - n) * .95; }
      void main() {
        float d = body(q), a = smoothstep(0., .5, d) * smoothstep(1., .72, length(q)) * l.x;
        if (a < .004) discard;
        float lit = clamp(.62 + .8 * (d - body(q + vec2(.10, .22))) + .22 * q.y, 0., 1.);
        gl_FragColor = vec4(shade(lit), a);
        #include <colorspace_fragment>
      }`));

    // Each jet is a ribbon facing the camera.
    const j = new THREE.BufferGeometry(), count = NOZZLES.length * (STEPS + 1) * 2, index = [];
    this.spine = new THREE.BufferAttribute(new Float32Array(3 * count), 3), this.along = new THREE.BufferAttribute(new Float32Array(4 * count), 4);
    j.setAttribute("position", this.spine), j.setAttribute("along", this.along);
    NOZZLES.forEach((_, n) => { for (let k = 0; k < STEPS; k++) { const i = 2 * (n * (STEPS + 1) + k); index.push(i, i + 1, i + 2, i + 1, i + 3, i + 2); } });
    j.setIndex(index);
    this.jets = new THREE.Mesh(j, material("attribute vec4 along; varying vec4 l; void main() { l = along; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.); }",
    `uniform sampler2D cloud; varying vec4 l; ${SHADE}                     // l is: across -1..1, along 0..1, strength, flowing offset
      void main() {
        float s = l.y, streak = texture2D(cloud, vec2(l.x * .10 + l.w * .013, s * .28 - l.w)).r, fine = texture2D(cloud, vec2(l.x * .22, s * .75 - l.w * 1.7)).g;
        float n = .6 * streak + .4 * fine, core = 1. - l.x * l.x;
        float a = smoothstep(0., .5, core - s * 1.25 * (1. - n)) * smoothstep(.02, .42, s) * smoothstep(1., .4, s) * l.z;
        if (a < .004) discard;
        gl_FragColor = vec4(shade(clamp(.45 + .75 * n + .2 * l.x, 0., 1.)), a);
        #include <colorspace_fragment>
      }`));
    for (const m of [this.puffs, this.jets]) m.frustumCulled = false, this.mesh.add(m);
    this.jets.renderOrder = 6, this.puffs.renderOrder = 5;
  }

  /** How far each nozzle is open, 0 to 1. The side jets fire in bursts as a turn starts or ends. */
  open(nozzle, s, earlier, time, j) {
    const flicker = 0.88 + 0.12 * Math.sin(time * 31 + j * 2.1) * Math.sin(time * 17 + j);
    if (nozzle.by === "lift") return flicker * Math.min(1, 0.72 + 0.35 * s.pitch + 0.22 * s.turn * Math.sign(-nozzle.at[0]));
    const push = (s.turn - (earlier ? earlier.turn : s.turn)) * 3.2 + 0.18 * s.turn;
    return flicker * Math.max(0, Math.min(1, nozzle.by === "right" ? push : -push));
  }

  /** Points down a jet, bent back by the air the car flies through. */
  point(out, nozzle, s, open, f) {
    const reach = REACH * (0.55 + 0.45 * open) * f;
    out.set(...nozzle.out).normalize().multiplyScalar(reach).add(this.v.set(...nozzle.at)).applyQuaternion(s.turned).add(s.position);
    return out.addScaledVector(this.v.set(0, 0, 1).applyQuaternion(s.turned), 0.034 * s.speed * f * f);
  }

  /** Set the gas for a time, seen from `eye`. */
  update(time, eye) {
    const p = new THREE.Vector3(), v = new THREE.Vector3(), tip = new THREE.Vector3(), side = new THREE.Vector3(), all = [];
    this.v = new THREE.Vector3();
    const states = new Map(), state = (t) => { const k = Math.round(t * RATE); if (!states.has(k)) states.set(k, this.at(k / RATE)); return states.get(k); };
    for (let k = Math.max(0, Math.ceil((time - LIFE) * RATE)); k <= time * RATE; k++) {
      const birth = k / RATE, age = time - birth, s = state(birth);
      if (!s) continue;
      NOZZLES.forEach((nozzle, j) => {
        const open = this.open(nozzle, s, state(birth - 0.12), birth, j);
        if (open < 0.12) return;
        const a = hash(k, j), b = hash(k, j + 17), c = hash(k, j + 31), f = 0.36 + 0.6 * a;
        this.point(p, nozzle, s, open, f), this.point(tip, nozzle, s, open, f + 0.05);
        v.copy(tip).sub(p).normalize().multiplyScalar(9 * open);              // it leaves fast and the air stops it
        v.x += 2.6 * (a - 0.5), v.y += 1.6 * (b - 0.5), v.z += 2.6 * (c - 0.5);
        p.addScaledVector(v, (1 - Math.exp(-4.5 * age)) / 4.5), p.y += 0.25 * age * age;
        const t = age / LIFE;
        all.push([p.x, p.y, p.z, 0.12 + 0.3 * f + (0.75 + 0.4 * b) * (1 - Math.exp(-3.2 * age)), Math.min(1, age * 22) * (1 - t) ** 1.3 * (0.42 + 0.48 * Math.min(1, s.speed / 22)) * open, hash(k, j + 53), t, p.distanceToSquared(eye)]);
      });
    }
    all.sort((a, b) => b[7] - a[7]);
    const n = Math.min(all.length, MOST);
    for (let i = 0; i < n; i++) { const a = all[i]; this.place.setXYZW(i, a[0], a[1], a[2], a[3]), this.look.setXYZ(i, a[4], a[5], a[6]); }
    this.puffs.geometry.instanceCount = n;

    const now = this.at(time), before = this.at(time - 0.12);
    let i = 0;
    NOZZLES.forEach((nozzle, j) => {
      const open = now ? this.open(nozzle, now, before, time, j) : 0;
      for (let k = 0; k <= STEPS; k++) {
        const f = k / STEPS;
        if (now) this.point(p, nozzle, now, open, f), this.point(tip, nozzle, now, open, f + 0.03), side.copy(tip).sub(p).cross(v.copy(eye).sub(p)).normalize().multiplyScalar(0.045 + 0.36 * f ** 0.9);
        for (const x of [-1, 1]) this.spine.setXYZ(i, p.x + x * side.x, p.y + x * side.y, p.z + x * side.z), this.along.setXYZW(i++, x, f, open < 0.12 ? 0 : 0.95 * Math.min(1, 0.4 + open), time * 2.6 + j * 0.37);
      }
    });
    for (const a of [this.place, this.look, this.spine, this.along]) a.needsUpdate = true;
  }
}
