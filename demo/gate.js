import * as THREE from "three";
import { HAZE, SUN, sky } from "./city.js";
import { get } from "./get.js";

// The Golden Gate Bridge from its published dimensions, and the Marin headland as recovered from the video.
// Axes: x west, y up from the water, z north. The north tower stands at the origin and the bridge runs to -z. Metres.
const SPAN = 1280, SIDE = 343, TOP = 227, ROAD = 75, APART = 13.7, STRUTS = [216, 184, 150, 109];
const ORANGE = new THREE.MeshLambertMaterial({ color: "#b8402b" });

function box(parts, w, h, d, x, y, z) { parts.push(new THREE.BoxGeometry(w, h, d).translate(x, y, z)); }

function tower(z, foot) {
  const parts = [];
  for (const side of [-1, 1]) {
    // Each leg steps in as it rises.
    for (const [from, to, wide, deep] of [[foot, ROAD, 8.5, 11], [ROAD, 109, 8, 10.5], [109, 150, 7.2, 9.8], [150, 184, 6.4, 9], [184, 216, 5.6, 8.2], [216, TOP, 5, 7.6]]) {
      box(parts, wide, to - from, deep, side * APART, (from + to) / 2, z);
    }
    box(parts, 2.2, 5, 2.2, side * APART, TOP + 2.5, z);
  }
  for (const [k, low] of STRUTS.entries()) box(parts, 2 * APART, [11, 13, 15, 17][k], 5, 0, low + [11, 13, 15, 17][k] / 2, z);
  box(parts, 2 * APART, 7, 5, 0, ROAD - 10, z);
  for (let y = foot + 12; y < ROAD - 16; y += 22) box(parts, 2 * APART, 3, 4, 0, y, z);
  return parts;
}

/** Height of a main cable above the water at a place along the bridge. */
function cable(z) {
  if (z <= 0 && z >= -SPAN) { const t = (z + SPAN / 2) / (SPAN / 2); return ROAD + 4 + (TOP - ROAD - 4) * t * t; }
  const out = (z > 0 ? z : -SPAN - z) / SIDE;
  return TOP - (TOP - ROAD - 2) * (1 - (1 - out) ** 2 * 0.25 - 0.75 * (1 - out));
}

function bridge() {
  const parts = [...tower(0, 6), ...tower(-SPAN, 0)], middle = (SIDE - SPAN - SIDE) / 2, long = SPAN + 2 * SIDE;
  box(parts, 27.4, 1.2, long, 0, ROAD - 0.6, middle);
  for (const side of [-1, 1]) {
    box(parts, 1, 7.6, long, side * APART, ROAD - 5, middle), box(parts, 0.3, 1.3, long, side * (APART - 1.2), ROAD + 0.65, middle);
    const line = [];
    for (let z = SIDE; z >= -SPAN - SIDE; z -= 8) line.push(new THREE.Vector3(side * APART, cable(z), z));
    parts.push(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(line), 260, 0.47, 6));
    for (let z = SIDE - 15; z > -SPAN - SIDE; z -= 15.2) {
      const high = cable(z);
      if (high > ROAD + 2 && Math.abs(z) > 8 && Math.abs(z + SPAN) > 8) box(parts, 0.22, high - ROAD, 0.22, side * APART, (high + ROAD) / 2, z);
    }
  }
  for (let z = SIDE; z > -SPAN - SIDE; z -= 15.2) box(parts, 27.4, 0.5, 0.5, 0, ROAD - 8.5, z);
  const group = new THREE.Group();
  for (const g of parts) group.add(new THREE.Mesh(g, ORANGE));
  const stone = new THREE.MeshLambertMaterial({ color: "#a9a59a" });
  group.add(new THREE.Mesh(new THREE.CylinderGeometry(26, 28, 10, 24).scale(1.25, 1, 1).translate(0, 4, -SPAN), stone));
  for (const z of [SIDE, -SPAN - SIDE]) group.add(new THREE.Mesh(new THREE.BoxGeometry(34, ROAD, 50).translate(0, ROAD / 2, z + Math.sign(z) * 20), stone));
  return group;
}

const random = (a, b) => { const x = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return x - Math.floor(x); };

/** Ground height from the points seen in the video. Away from them it follows a plain slope up from the shore. */
function ground(points) {
  const CELL = 12, cells = new Map();
  for (const p of points) {
    const key = `${Math.floor(p[0] / CELL)},${Math.floor(p[2] / CELL)}`;
    cells.has(key) ? cells.get(key).push(p) : cells.set(key, [p]);
  }
  const shore = (x) => 25 + (x > 0 ? 0.45 * x : -0.9 * x), plain = (x, z) => Math.max(0, Math.min(150, 0.95 * (z - shore(x))));
  return (x, z) => {
    let sum = 0, weight = 0, nearest = Infinity;
    const cx = Math.floor(x / CELL), cz = Math.floor(z / CELL);
    for (let i = -3; i <= 3; i++) for (let j = -3; j <= 3; j++) for (const p of cells.get(`${cx + i},${cz + j}`) ?? []) {
      const d = Math.hypot(p[0] - x, p[2] - z), w = 1 / (d * d + 9);
      sum += w * p[1], weight += w, nearest = Math.min(nearest, d);
    }
    const known = weight ? Math.max(0, Math.min(1, (34 - nearest) / 24)) : 0;
    return known * (sum / (weight || 1)) + (1 - known) * plain(x, z);
  };
}

export async function loadGate(base = "data/sf/") {
  const points = await (await get(`${base}headland.json`)).json(), height = ground(points), scene = new THREE.Scene(), dome = sky();
  scene.fog = new THREE.Fog(HAZE, 900, 9000);
  const sun = new THREE.DirectionalLight("#fff1dc", 2.6);
  sun.position.copy(SUN).multiplyScalar(1800);
  scene.add(dome, new THREE.HemisphereLight("#dbe8f5", "#8c857a", 1.9), sun, bridge());
  const sea = new THREE.Mesh(new THREE.PlaneGeometry(40000, 40000).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ color: "#2c5566" }));
  const land = new THREE.PlaneGeometry(2400, 2400, 200, 200).rotateX(-Math.PI / 2).translate(100, 0, 1000), p = land.attributes.position, tint = [], c = new THREE.Color();
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), z = p.getZ(i), h = height(x, z);
    p.setY(i, h > 0.5 ? h : -3);
    c.setHSL(0.1 + 0.06 * random(Math.round(x / 40), Math.round(z / 40)), 0.36, 0.13 + 0.05 * random(x, z)), tint.push(c.r, c.g, c.b);
  }
  land.setAttribute("color", new THREE.Float32BufferAttribute(tint, 3)), land.computeVertexNormals();
  // San Francisco's shore beyond the south end.
  const far = new THREE.Mesh(new THREE.BoxGeometry(9000, 40, 3000).translate(-2500, 20, -SPAN - SIDE - 1540), new THREE.MeshLambertMaterial({ color: "#6f7462" }));
  scene.add(sea, new THREE.Mesh(land, new THREE.MeshLambertMaterial({ vertexColors: true })), far);
  return { scene, sky: dome, chase: true, solid: (x, y, z, margin = 0) => y - margin < height(x, z) };
}
