import * as THREE from "three";

// A plain grey two-seat roadster, 3.9 m long, nose along -z, built by joining cross-sections.
const ease = (stops, t) => {
  const i = Math.max(0, stops.findIndex(([x], j) => t <= (stops[j + 1]?.[0] ?? Infinity) && t >= x));
  const [a, b] = [stops[i], stops[Math.min(i + 1, stops.length - 1)]];
  const s = b[0] === a[0] ? 0 : (t - a[0]) / (b[0] - a[0]), k = s * s * (3 - 2 * s);
  return a[1] + k * (b[1] - a[1]);
};
const WHEELS = [-1.2, 1.25];

function loft(half, bottom, top, power, from, to, bulge = 0) {
  const along = 56, around = 40, points = [], index = [];
  for (let i = 0; i <= along; i++) {
    const t = i / along, z = from + (to - from) * t, w = ease(half, t), lo = ease(bottom, t), hi = ease(top, t);
    for (let j = 0; j < around; j++) {
      const a = (2 * Math.PI * j) / around, c = Math.cos(a), s = Math.sin(a);
      const x = w * Math.sign(c) * Math.abs(c) ** power;
      let y = (lo + hi) / 2 + ((hi - lo) / 2) * Math.sign(s) * Math.abs(s) ** power;
      if (s > 0) for (const at of WHEELS) y += bulge * Math.exp(-(((z - at) / 0.36) ** 2)) * (Math.abs(x) / 0.95) ** 2;
      points.push(x, y, z);
      if (i < along) {
        const p = i * around + j, q = i * around + ((j + 1) % around);
        index.push(p, q, p + around, q, q + around, p + around);
      }
    }
  }
  for (const [ring, flip] of [[0, true], [along, false]]) {
    for (let j = 1; j < around - 1; j++) {
      const r = ring * around, f = [r, r + j, r + j + 1];
      index.push(...(flip ? f.reverse() : f));
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  g.setIndex(index);
  g.computeVertexNormals();
  return g;
}

export function roadster(scale) {
  const car = new THREE.Group();
  const matter = (color, roughness, metalness = 0.1, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness, metalness, side: THREE.DoubleSide, ...extra });
  const paint = matter("#8d9399", 0.38, 0.25), glass = matter("#24292e", 0.12, 0.4), rubber = matter("#1b1d1f", 0.9), rim = matter("#b9bec3", 0.35, 0.5);
  const add = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); car.add(o); return o; };
  add(loft([[0, 0.62], [0.12, 0.88], [0.35, 0.93], [0.5, 0.9], [0.75, 0.99], [0.93, 0.95], [1, 0.8]],
    [[0, 0.3], [0.1, 0.16], [0.9, 0.18], [1, 0.36]],
    [[0, 0.44], [0.1, 0.6], [0.35, 0.8], [0.55, 0.84], [0.8, 0.9], [0.95, 0.88], [1, 0.8]], 0.5, -1.95, 1.95, 0.1), paint);
  add(loft([[0, 0.5], [0.3, 0.66], [0.6, 0.62], [1, 0.36]], [[0, 0.66], [1, 0.74]],
    [[0, 0.74], [0.25, 1.0], [0.48, 1.16], [0.7, 1.09], [1, 0.86]], 0.72, -0.78, 1.42), glass);
  for (const z of WHEELS) for (const side of [-1, 1]) {
    add(new THREE.CylinderGeometry(0.35, 0.35, 0.26, 36), rubber, side * 0.84, 0.35, z).rotation.z = Math.PI / 2;
    add(new THREE.CylinderGeometry(0.24, 0.24, 0.275, 24), rim, side * 0.84, 0.35, z).rotation.z = Math.PI / 2;
    add(new THREE.CylinderGeometry(0.07, 0.07, 0.29, 12), rubber, side * 0.84, 0.35, z).rotation.z = Math.PI / 2;
  }
  const glow = (color) => new THREE.MeshBasicMaterial({ color });
  for (const side of [-1, 1]) add(new THREE.BoxGeometry(0.34, 0.035, 0.05), glow("#ffffff"), side * 0.56, 0.56, -1.8).rotation.y = side * -0.42;
  add(new THREE.BoxGeometry(1.45, 0.04, 0.04), glow("#e2473c"), 0, 0.74, 1.95);
  const gas = new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0.35, depthWrite: false });
  for (const z of [-1.55, 1.6]) for (const side of [-1, 1]) add(new THREE.ConeGeometry(0.14, 0.8, 16, 1, true), gas, side * 0.5, -0.25, z);
  car.children.forEach((c) => c.position.y -= 0.6);
  car.scale.setScalar(scale);
  return car;
}
