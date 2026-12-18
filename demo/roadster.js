import * as THREE from "three";

// A low two-seat roadster, 4.1 m long, nose along -z, built from lengthwise panels with hard creases between them.
export const NOZZLES = [                                        // place, direction, and what opens it
  { at: [-0.66, -0.4, -0.82], out: [-0.07, -1, 0], by: "lift" }, { at: [0.66, -0.4, -0.82], out: [0.07, -1, 0], by: "lift" },
  { at: [-0.66, -0.4, 0.82], out: [-0.07, -1, 0.04], by: "lift" }, { at: [0.66, -0.4, 0.82], out: [0.07, -1, 0.04], by: "lift" },
  { at: [-0.92, 0.0, -1.5], out: [-1, 0.5, 0], by: "right" }, { at: [0.92, 0.0, -1.5], out: [1, 0.5, 0], by: "left" },
];
const WHEELS = [-1.28, 1.27], RADIUS = 0.325;

/** Smooth curve through [z, value] stops that does not overshoot them. */
function curve(stops) {
  const n = stops.length, slope = stops.slice(1).map(([z, v], i) => (v - stops[i][1]) / (z - stops[i][0]));
  const m = stops.map((_, i) => (i === 0 ? slope[0] : i === n - 1 ? slope[n - 2] : slope[i - 1] * slope[i] <= 0 ? 0 : (2 * slope[i - 1] * slope[i]) / (slope[i - 1] + slope[i])));
  return (z) => {
    let i = 0;
    while (i < n - 2 && z > stops[i + 1][0]) i++;
    const h = stops[i + 1][0] - stops[i][0], t = Math.min(1, Math.max(0, (z - stops[i][0]) / h)), u = 1 - t;
    return u * u * (1 + 2 * t) * stops[i][1] + t * u * u * h * m[i] + t * t * (3 - 2 * t) * stops[i + 1][1] - t * t * u * h * m[i + 1];
  };
}

/** Both sides of a panel between two edges, each an (x, y) function of z. A bow rounds it slightly. */
function panel(a, b, from, to, bow = 0) {
  const along = 72, across = 6, points = [], index = [];
  for (const side of [-1, 1]) {
    const base = points.length / 3;
    for (let i = 0; i <= along; i++) {
      const z = from + ((to - from) * i) / along, [ax, ay] = a(z), [bx, by] = b(z);
      const l = Math.hypot(bx - ax, by - ay) || 1, nx = (by - ay) / l, ny = (ax - bx) / l;
      for (let j = 0; j <= across; j++) {
        const t = j / across, k = bow * 4 * t * (1 - t);
        points.push(side * (ax + t * (bx - ax) + k * nx), ay + t * (by - ay) + k * ny, z);
        if (i < along && j < across) {
          const p = base + i * (across + 1) + j, q = p + across + 1;
          index.push(...(side > 0 ? [p, p + 1, q, p + 1, q + 1, q] : [p, q, p + 1, p + 1, q, q + 1]));
        }
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(points, 3)), g.setIndex(index), g.computeVertexNormals();
  return g;
}

export function roadster(scale = 1, reflections = null) {
  const car = new THREE.Group(), body = new THREE.Group(), A = -2.05, B = 2.05;
  body.position.y = -0.6, car.add(body), car.scale.setScalar(scale);
  const matter = (color, roughness, metalness, extra = {}) => new THREE.MeshPhysicalMaterial({ color, roughness, metalness, side: THREE.DoubleSide, envMap: reflections, ...extra });
  const paint = matter("#a9afb6", 0.38, 0, { clearcoat: 0.7, clearcoatRoughness: 0.08, envMapIntensity: 0.45 }), glass = matter("#0b0e11", 0.06, 0.2, { clearcoat: 1, clearcoatRoughness: 0.02 });
  const black = new THREE.MeshBasicMaterial({ color: "#050607" }), dark = matter("#1d2024", 0.75, 0.1, { envMapIntensity: 0.4 }), rim = matter("#8b9198", 0.3, 0.6, { envMapIntensity: 0.6 });
  const add = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); body.add(o); return o; };

  const wide = curve([[A, 0.5], [-1.85, 0.8], [-1.3, 0.97], [-0.2, 0.89], [1.25, 1.0], [1.85, 0.94], [B, 0.84]]);
  const floor = curve([[A, 0.3], [-1.7, 0.2], [1.5, 0.2], [B, 0.42]]);
  const crease = curve([[A, 0.42], [-1.75, 0.6], [-1.25, 0.735], [-0.5, 0.69], [0.2, 0.7], [1.25, 0.86], [B, 0.83]]);
  const deck = curve([[A, 0.45], [-1.7, 0.6], [-1.2, 0.715], [-0.8, 0.775], [1.2, 0.94], [B, 0.91]]);
  const sill = (z) => [0.9 * wide(z), floor(z)], waist = (z) => [wide(z), floor(z) + 0.42 * (crease(z) - floor(z))], shoulder = (z) => [0.955 * wide(z), crease(z)];
  const inner = (z) => [0.66 * wide(z), deck(z) - 0.012], centre = (y) => (z) => [0, y(z)];
  add(panel(centre(floor), sill, A, B), dark);
  add(panel(sill, waist, A, B, 0.01), paint);
  add(panel(waist, shoulder, A, B, 0.025), paint);
  add(panel(shoulder, inner, A, B, 0.02), paint);
  add(panel(inner, centre(deck), A, B), paint);
  for (const [z, m] of [[A, paint], [B, dark]]) {               // nose and tail faces
    const s = new THREE.Shape([sill, waist, shoulder, inner].map((f) => f(z)).flatMap(([x, y]) => new THREE.Vector2(x, y)).concat([inner, shoulder, waist, sill].map((f) => new THREE.Vector2(-f(z)[0], f(z)[1]))));
    add(new THREE.ShapeGeometry(s), m, 0, 0, z);
  }
  const F = -1.0, R = 1.62;                                     // the cabin: one dark glass shape from hood to tail
  const belt = curve([[F, 0.36], [-0.75, 0.64], [0.2, 0.72], [1, 0.62], [R, 0.4]]), roof = curve([[F, 0.755], [-0.15, 1.13], [0.25, 1.17], [0.8, 1.09], [R, 0.915]]);
  const foot = (z) => [belt(z), deck(z) - 0.03], rail = (z) => [0.7 * belt(z), deck(z) + 0.8 * (roof(z) - deck(z))];
  add(panel(foot, rail, F, R, 0.025), glass);
  add(panel(rail, centre(roof), F, R, 0.012), glass);

  for (const z of WHEELS) for (const side of [-1, 1]) {
    const x = side * (wide(z) - 0.135), lay = (g, m, at) => (add(g, m, at, 0.29, z).rotation.z = Math.PI / 2);
    lay(new THREE.CylinderGeometry(RADIUS + 0.045, RADIUS + 0.045, 0.2, 48), black, side * (wide(z) - 0.094));
    lay(new THREE.TorusGeometry(RADIUS - 0.05, 0.06, 12, 40).rotateX(Math.PI / 2), dark, x + side * 0.1);
    lay(new THREE.CylinderGeometry(RADIUS - 0.09, RADIUS - 0.09, 0.03, 32), rim, x + side * 0.128);
    for (let k = 0; k < 5; k++) {
      const spoke = add(new THREE.BoxGeometry(0.02, 2 * (RADIUS - 0.1), 0.035), dark, x + side * 0.145, 0.29, z);
      spoke.rotation.x = (k * Math.PI) / 5;
    }
  }
  const glow = (color) => new THREE.MeshBasicMaterial({ color });
  for (const side of [-1, 1]) {
    const lamp = add(new THREE.BoxGeometry(0.4, 0.022, 0.05), glow("#ffffff"), side * 0.66, 0.5, -1.86);
    lamp.rotation.set(0, side * -0.62, side * 0.12);
  }
  for (const side of [-1, 1]) add(new THREE.BoxGeometry(0.03, 0.07, 1.75), dark, side * 0.83, 0.23, 0);
  add(new THREE.BoxGeometry(1.56, 0.03, 0.03), glow("#ff3b30"), 0, 0.78, 2.055);
  return car;
}
