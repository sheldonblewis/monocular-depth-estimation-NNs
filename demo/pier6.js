import * as THREE from "three";

// The Pier 6 building at the foot of York Street, which houses the BeaverTails, modelled by hand from photographs.
// Local axes, metres: x east along the gable wall, y up, z towards the water. The glass gable faces +z.
const HALF = 5, LONG = 6.6, EAVE = 6.55, EAVE_UP = 3.3, RIDGE = 8.3, REACH = 7.4;      // walls, roof edge, heights, roof end
const SLOPE = (RIDGE - EAVE_UP) / EAVE, WALL_UP = RIDGE - SLOPE * HALF - 0.12, DECK = 0.35;
const under = (x) => RIDGE - 0.14 - SLOPE * Math.abs(x);        // height of the roof's underside over a point of the gable

/** A canvas drawn once and tiled every `size` metres. */
function tile(size, pixels, paint) {
  const canvas = Object.assign(document.createElement("canvas"), { width: pixels, height: pixels });
  paint(canvas.getContext("2d"), pixels);
  const t = new THREE.CanvasTexture(canvas);
  t.wrapS = t.wrapT = THREE.RepeatWrapping, t.repeat.set(1 / size, 1 / size), t.colorSpace = THREE.SRGBColorSpace, t.anisotropy = 8;
  return t;
}
const noise = (pen, n, count, shade) => { for (let i = 0; i < count; i++) pen.fillStyle = `rgba(${shade},${0.03 + 0.05 * Math.random()})`, pen.fillRect(Math.random() * n, Math.random() * n, 2 + 6 * Math.random(), 1 + 30 * Math.random()); };
const boards = (colour, groove) => tile(1.2, 256, (pen, n) => {     // vertical boards 15 cm wide
  pen.fillStyle = colour, pen.fillRect(0, 0, n, n), noise(pen, n, 500, "0,0,0"), noise(pen, n, 300, "255,255,255");
  for (let x = 0; x < n; x += n / 8) pen.fillStyle = groove, pen.fillRect(x, 0, 3, n), pen.fillStyle = "rgba(255,255,255,.16)", pen.fillRect(x + 3, 0, 2, n);
});
const planks = (colour) => tile(1.4, 256, (pen, n) => {           // deck planks 14 cm wide, running along x
  pen.fillStyle = colour, pen.fillRect(0, 0, n, n), noise(pen, n, 500, "0,0,0"), noise(pen, n, 400, "255,235,200");
  for (let y = 0; y < n; y += n / 10) { pen.fillStyle = "rgba(20,12,6,.75)", pen.fillRect(0, y, n, 2); pen.fillRect(((y * 7.3) % n), y, 2, n / 10); }
});
const shingles = tile(1.6, 256, (pen, n) => {                     // courses along the roof, tabs staggered
  pen.fillStyle = "#4a4d51", pen.fillRect(0, 0, n, n);
  for (let row = 0; row < 12; row++) for (let k = 0; k < 9; k++) {
    const shade = 104 + Math.floor(36 * Math.random());
    pen.fillStyle = `rgb(${shade},${shade + 2},${shade + 5})`, pen.fillRect((row * n) / 12 + 1, ((k + (row % 2) / 2) * n) / 8 - 2, n / 12 - 2, n / 8 - 2);
  }
});

const paint = (colour, more) => new THREE.MeshLambertMaterial({ color: colour, ...more });
const RED = paint("#ffffff", { map: boards("#b3262a", "rgba(60,8,10,.8)") }), CREAM = paint("#efe6cf"), DARK = paint("#15181c"), WOOD = paint("#ffffff", { map: planks("#a9805a") });
const POST = paint("#8f4a36"), CHAIR = paint("#c8262b"), WHITE = paint("#f1efe8"), PALE = paint("#c9a273"), TIMBER = paint("#ffffff", { map: planks("#5b4a3a") });
shingles.repeat.set(Math.hypot(EAVE, RIDGE - EAVE_UP) / 1.6, (2 * REACH) / 1.6);      // a box is textured once across each face
const ROOF = paint("#ffffff", { map: shingles }), LEAF = paint("#2f5d2c"), METAL = new THREE.MeshStandardMaterial({ color: "#b9bcc0", metalness: 0.9, roughness: 0.35 });

/** A flat panel standing on y = 0 in the xy plane, textured in metres. points = outline, or a width and height. */
function panel(material, points, height) {
  const outline = height ? [[-points / 2, 0], [points / 2, 0], [points / 2, height], [-points / 2, height]] : points;
  return new THREE.Mesh(new THREE.ShapeGeometry(new THREE.Shape(outline.map((p) => new THREE.Vector2(...p)))), material);
}
const box = (material, w, h, d, x, y, z) => { const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material); m.position.set(x, y, z); return m; };
const put = (o, x, y, z, turn = 0) => { o.position.set(x, y, z), o.rotation.y = turn; return o; };

/** Words painted on a board, as a material. */
function sign(words, wide, high, font, ink = "#f4ead2", ground = "#a81f24") {
  const canvas = Object.assign(document.createElement("canvas"), { width: 512, height: Math.round((512 * high) / wide) }), pen = canvas.getContext("2d");
  pen.fillStyle = ground, pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.strokeStyle = ink, pen.lineWidth = 5, pen.strokeRect(9, 9, canvas.width - 18, canvas.height - 18);
  pen.fillStyle = ink, pen.textAlign = "center", pen.textBaseline = "middle", pen.font = font;
  pen.fillText(words, canvas.width / 2, canvas.height / 2 + 4, canvas.width - 50);
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace, t.anisotropy = 8;
  return new THREE.MeshLambertMaterial({ map: t });
}

/** The glass gable: panes behind a grid of frames, a portal around the doors, and the figure 6. */
function gable(glass) {
  const g = new THREE.Group(), pane = panel(glass, [[-HALF, 0], [HALF, 0], [HALF, under(HALF)], [0, under(0)], [-HALF, under(HALF)]]);
  g.add(pane);
  for (const x of [-4.2, -3.35, -2.5, -1.65, -0.82, 0, 0.82, 1.65, 2.5, 3.35, 4.2]) {
    const thick = Math.abs(Math.abs(x) - 1.65) < 0.01 ? 0.2 : 0.07, top = under(Math.abs(x) + thick / 2);
    g.add(box(thick > 0.1 ? CREAM : DARK, thick, top, 0.1, x, top / 2, 0.05));
  }
  for (let y = 1.05; y < under(0) - 0.3; y += 1.02) {
    const reach = Math.min(HALF, (under(0) - y) / SLOPE - 0.05);
    g.add(box(DARK, 2 * reach, 0.07, 0.1, 0, y, 0.05));
  }
  g.add(box(CREAM, 3.5, 0.24, 0.16, 0, 5.2, 0.08), box(CREAM, 2 * HALF, 0.3, 0.16, 0, 0.15, 0.08));
  for (const side of [-1, 1]) {                                  // corner posts and the frame under the roof
    g.add(box(CREAM, 0.26, under(HALF), 0.3, side * (HALF - 0.13), under(HALF) / 2, 0.02));
    const long = Math.hypot(HALF, SLOPE * HALF), beam = box(CREAM, long, 0.22, 0.16, (side * HALF) / 2, under(HALF / 2) - 0.11, 0.08);
    beam.rotation.z = -side * Math.atan(SLOPE), g.add(beam);
  }
  const figure = new THREE.CatmullRomCurve3([[0.34, 1.02], [0.1, 0.92], [-0.2, 0.62], [-0.36, 0.2], [-0.3, -0.22], [0, -0.46], [0.3, -0.24], [0.33, 0.08], [0.08, 0.3], [-0.24, 0.12]].map(([x, y]) => new THREE.Vector3(x, y, 0)));
  g.add(put(new THREE.Mesh(new THREE.TubeGeometry(figure, 60, 0.075, 8), CREAM), -0.02, 6.05, 0.2));
  return g;
}

function roof() {
  const g = new THREE.Group(), long = Math.hypot(EAVE, RIDGE - EAVE_UP), tilt = Math.atan2(RIDGE - EAVE_UP, EAVE);
  for (const side of [-1, 1]) {
    const slab = new THREE.Mesh(new THREE.BoxGeometry(long, 0.16, 2 * REACH), ROOF);
    slab.position.set((side * EAVE) / 2, (RIDGE + EAVE_UP) / 2, 0), slab.rotation.z = -side * tilt, g.add(slab);
    g.add(box(CREAM, 0.07, 0.3, 2 * REACH, side * (EAVE + 0.02), EAVE_UP - 0.1, 0), box(CREAM, EAVE - HALF + 0.1, 0.08, 2 * REACH - 0.2, side * (HALF + EAVE) / 2, EAVE_UP - 0.2, 0));
    for (const end of [-1, 1]) {                                 // red boards up each gable's edge, and the boxed end of the eave
      const board = box(paint("#a81f24"), long + 0.1, 0.36, 0.1, (side * EAVE) / 2, (RIDGE + EAVE_UP) / 2 - 0.2, end * REACH);
      board.rotation.z = -side * tilt, g.add(board);
      const cheek = panel(paint("#a81f24", { side: THREE.DoubleSide }), [[HALF, EAVE_UP - 0.2], [EAVE, EAVE_UP - 0.2], [EAVE, EAVE_UP + 0.05], [HALF, under(HALF) + 0.1]].map(([x, y]) => [side * x, y]));
      g.add(put(cheek, 0, 0, end * (REACH - 0.06)));
    }
  }
  g.add(box(ROOF, 0.36, 0.1, 2 * REACH, 0, RIDGE + 0.06, 0));
  const stack = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.3, 1.1, 16), METAL), cap = new THREE.Mesh(new THREE.ConeGeometry(0.46, 0.3, 16), METAL);
  g.add(put(stack, 1.3, under(1.3) + 0.7, -1.8), put(cap, 1.3, under(1.3) + 1.4, -1.8));
  return g;
}

/** A window with a cream frame and small panes, facing +z. */
function sash(wide, high, glass) {
  const g = new THREE.Group();
  g.add(box(CREAM, wide + 0.3, high + 0.3, 0.1, 0, 0, 0), box(glass, wide, high, 0.12, 0, 0, 0.01), box(CREAM, 0.12, high, 0.14, 0, 0, 0.01));
  for (let x = -wide / 2 + wide / 8; x < wide / 2; x += wide / 8) g.add(box(CREAM, 0.035, high, 0.14, x, 0, 0.01));
  for (const y of [-high / 6, high / 6]) g.add(box(CREAM, wide, 0.035, 0.14, 0, y, 0.01));
  return g;
}

function walls(glass) {
  const g = new THREE.Group(), long = 2 * LONG;
  for (const side of [-1, 1]) {
    g.add(put(panel(RED, long, WALL_UP), side * HALF, 0, 0, (side * Math.PI) / 2), put(box(CREAM, long, 0.3, 0.06, 0, 0.15, 0), side * (HALF + 0.03), 0.15, 0, Math.PI / 2));
    for (const end of [-1, 1]) g.add(box(CREAM, 0.24, WALL_UP, 0.24, side * HALF, WALL_UP / 2, end * LONG));
  }
  g.add(put(sash(2.7, 1.15, glass), HALF + 0.05, 3.25, 1.6, Math.PI / 2), put(sash(2.2, 1.3, glass), -HALF - 0.05, 2.2, 2.4, -Math.PI / 2), put(sash(2.2, 1.3, glass), -HALF - 0.05, 2.2, -2.4, -Math.PI / 2));
  // The back gable, in boards, with a door.
  g.add(put(panel(RED, [[-HALF, 0], [HALF, 0], [HALF, under(HALF)], [0, under(0)], [-HALF, under(HALF)]]), 0, 0, -LONG, Math.PI));
  g.add(box(CREAM, 1.3, 2.3, 0.08, -1.6, 1.15, -LONG - 0.04), box(DARK, 1.0, 2.05, 0.1, -1.6, 1.08, -LONG - 0.05), put(sash(1.6, 1.0, glass), 2, 2.4, -LONG - 0.05, Math.PI));
  // Lamps on the east wall.
  for (const z of [-0.6, 3.9]) g.add(box(DARK, 0.2, 0.26, 0.3, HALF + 0.16, 3.75, z));
  return g;
}

/** The serving counter built out from the east wall, under the eave. */
function kiosk() {
  const g = new THREE.Group(), wide = 4.2, deep = 2.3, x = HALF + deep / 2, z = -LONG + wide / 2 + 0.2, name = sign("BeaverTails", 3.4, 0.85, "italic bold 92px 'Brush Script MT', 'Snell Roundhand', cursive");
  g.add(box(RED, deep, 2.35, wide, x, 1.18, z), box(CREAM, deep + 0.1, 0.14, wide + 0.1, x, 2.42, z), box(paint("#a81f24"), deep + 0.24, 0.95, wide + 0.24, x, 2.95, z), box(CREAM, deep + 0.34, 0.1, wide + 0.34, x, 3.46, z));
  g.add(put(box(name, 3.4, 0.85, 0.05, 0, 0, 0), x + deep / 2 + 0.14, 2.95, z, Math.PI / 2), box(name, 1.9, 0.7, 0.05, x, 2.95, z + wide / 2 + 0.14));
  // The serving window, its counter and a menu board.
  g.add(put(box(CREAM, 2.5, 1.35, 0.06, 0, 0, 0), x + deep / 2 + 0.02, 1.6, z + 0.5, Math.PI / 2), put(box(DARK, 2.25, 1.12, 0.08, 0, 0, 0), x + deep / 2 + 0.03, 1.62, z + 0.5, Math.PI / 2));
  g.add(box(CREAM, 0.42, 0.07, 2.6, x + deep / 2 + 0.2, 0.98, z + 0.5), put(box(sign("MENU", 0.7, 1.0, "bold 110px Georgia, serif", "#f4ead2", "#1e3a6b"), 0.7, 1.0, 0.05, 0, 0, 0), x + deep / 2 + 0.04, 1.6, z - 1.55, Math.PI / 2));
  g.add(box(CREAM, 0.9, 2.05, 0.06, x - 0.2, 1.03, z + wide / 2 + 0.02), box(DARK, 0.7, 1.85, 0.08, x - 0.2, 1.0, z + wide / 2 + 0.03));
  // The low painted annex beyond it.
  g.add(box(paint("#b3262a"), 3.2, 2.2, 3.4, x + 0.5, 1.1, z - wide / 2 - 1.8), box(CREAM, 3.3, 0.1, 3.5, x + 0.5, 2.25, z - wide / 2 - 1.8));
  return g;
}

/** A Muskoka chair, facing +z. */
function chair(material) {
  const g = new THREE.Group(), seat = new THREE.Group(), back = new THREE.Group();
  for (let k = 0; k < 5; k++) seat.add(box(material, 0.105, 0.03, 0.52, -0.24 + 0.12 * k, 0, 0));
  seat.position.set(0, 0.34, 0.02), seat.rotation.x = -0.18, g.add(seat);
  for (let k = 0; k < 5; k++) back.add(box(material, 0.105, 0.86 - 0.07 * Math.abs(k - 2), 0.03, -0.24 + 0.12 * k, 0.4 - 0.035 * Math.abs(k - 2), 0));
  back.position.set(0, 0.24, -0.25), back.rotation.x = -0.42, g.add(back);
  for (const side of [-1, 1]) g.add(box(material, 0.13, 0.03, 0.72, side * 0.36, 0.56, 0.02), box(material, 0.035, 0.56, 0.1, side * 0.33, 0.28, 0.3), box(material, 0.035, 0.32, 0.09, side * 0.3, 0.16, -0.28));
  return g;
}

/** A square table with four plain chairs. */
function table() {
  const g = new THREE.Group();
  g.add(box(PALE, 0.85, 0.05, 0.85, 0, 0.74, 0), box(DARK, 0.08, 0.72, 0.08, 0, 0.36, 0), box(DARK, 0.5, 0.03, 0.5, 0, 0.02, 0));
  for (let k = 0; k < 4; k++) {
    const seat = new THREE.Group();
    seat.add(box(PALE, 0.42, 0.04, 0.42, 0, 0.45, 0), box(PALE, 0.42, 0.42, 0.04, 0, 0.72, -0.2));
    for (const [x, z] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) seat.add(box(PALE, 0.035, 0.45, 0.035, 0.18 * x, 0.22, 0.18 * z));
    seat.rotation.y = (k * Math.PI) / 2 + Math.PI, seat.position.set(-0.72 * Math.sin((k * Math.PI) / 2), 0, -0.72 * Math.cos((k * Math.PI) / 2)), g.add(seat);
  }
  return g;
}

function planter(size = 0.7) {
  const g = new THREE.Group(), bush = new THREE.Mesh(new THREE.IcosahedronGeometry(size * 0.55, 1), LEAF);
  bush.position.y = size * 1.05, bush.scale.y = 0.8;
  g.add(box(paint("#9a5f3c"), size, size * 0.8, size, 0, size * 0.4, 0), box(paint("#7c4a2e"), size + 0.06, 0.07, size + 0.06, 0, size * 0.8, 0), bush);
  return g;
}

/** The deck round the south and east of the building: planks, posts with lamps and rails, chairs, tables and planters. */
function deck() {
  const g = new THREE.Group(), east = 12.6, south = 10.8, west = -6.6, north = -2.2;
  const floor = (x0, x1, z0, z1) => {
    const m = panel(WOOD, [[x0, -z1], [x1, -z1], [x1, -z0], [x0, -z0]]);
    m.rotation.x = -Math.PI / 2, m.position.y = DECK, g.add(m);
    g.add(box(TIMBER, x1 - x0, DECK, z1 - z0, (x0 + x1) / 2, DECK / 2 - 0.01, (z0 + z1) / 2));
  };
  floor(west, east, LONG, south), floor(HALF, east, north, LONG);
  for (const y of [0.1, 0.24]) g.add(box(TIMBER, east - west + 0.3, 0.13, 0.3, (east + west) / 2, y, south + 0.12));
  // Posts along the east and north edges of the patio, every other one tall with a lamp on each side.
  const posts = [];
  for (let z = north; z <= south + 0.01; z += (south - north) / 8) posts.push([east, z]);
  for (let x = HALF + 2.4; x < east - 1; x += 1.7) posts.push([x, north]);
  posts.forEach(([x, z], k) => {
    const tall = k % 2 === 0, high = tall ? 2.45 : 1.25;
    g.add(box(POST, 0.3, high, 0.3, x, DECK + high / 2, z), box(POST, 0.38, 0.06, 0.38, x, DECK + high + 0.03, z));
    if (tall) for (const side of [-1, 1]) {
      const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.13, 12, 8), new THREE.MeshLambertMaterial({ color: "#f6efd9", emissive: "#6b6248" }));
      lamp.scale.set(0.8, 1.25, 0.8), lamp.position.set(x + (k < 9 ? 0 : side * 0.24), DECK + 2.02, z + (k < 9 ? side * 0.24 : 0)), g.add(lamp);
    }
  });
  for (const y of [0.55, 0.98]) g.add(box(POST, 0.07, 0.16, south - north, east, DECK + y, (south + north) / 2), box(POST, east - HALF - 2.4, 0.16, 0.07, (east + HALF + 2.4) / 2, DECK + y, north));
  // Low posts with a rope along the water, and red rails on the dock's edge.
  const rope = [];
  for (let x = west + 0.4; x < east - 0.5; x += 2.1) g.add(box(POST, 0.2, 0.85, 0.2, x, DECK + 0.42, south - 0.3)), rope.push(new THREE.Vector3(x, DECK + 0.8, south - 0.3), new THREE.Vector3(x + 1.05, DECK + 0.55, south - 0.3));
  g.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(rope.slice(0, -1)), 120, 0.03, 6), paint("#cdbf9a")));
  for (const x of [1.5, 8.5]) {
    const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 4.6, 8), CHAIR);
    rail.rotation.z = Math.PI / 2, rail.position.set(x, DECK + 0.3, south + 0.2), g.add(rail);
  }
  [[6.4, 0.25], [7.45, 0.1], [8.5, -0.05], [9.6, -0.2]].forEach(([x, turn]) => g.add(put(chair(CHAIR), x, DECK, 9.3, turn)));
  g.add(put(chair(WHITE), 10.7, DECK, 9.1, -0.45));
  for (const [x, z] of [[7.3, 0.2], [10.3, 0.4], [7.5, 3.3], [10.4, 3.6], [8.9, 6.3]]) g.add(put(table(), x, DECK, z, 0.3 * Math.sin(x * z)));
  for (const [x, z] of [[11.9, 10.1], [5.6, 10.0], [3.9, 10.0], [-5.9, 10.0], [11.9, -1.5]]) g.add(put(planter(), x, DECK, z));
  for (const x of [-4.4, -2.6]) {                                // closed umbrellas west of the doors
    const cloth = new THREE.Mesh(new THREE.ConeGeometry(0.2, 1.5, 10), CHAIR);
    cloth.position.set(x, DECK + 1.75, 8.6), g.add(cloth, box(DARK, 0.05, 2.4, 0.05, x, DECK + 1.2, 8.6));
  }
  return g;
}

/** The whole building. x, z = its centre in the city. turn = the way its glass gable faces. sky = what its glass reflects. */
export function pier6(x, z, turn, sky) {
  const glass = new THREE.MeshStandardMaterial({ color: "#6f8496", metalness: 0.9, roughness: 0.06, envMap: sky, envMapIntensity: 1.5 });
  const g = new THREE.Group();
  g.add(walls(glass), put(gable(glass), 0, 0, LONG), roof(), kiosk(), deck());
  g.traverse((o) => {                                            // a little light of its own, so the sides away from the sun still read
    if (!o.isMesh || !o.material.isMeshLambertMaterial || o.material.lit) return;
    o.material.emissive = o.material.color.clone().multiplyScalar(0.3), o.material.emissiveMap = o.material.map, o.material.lit = true;
  });
  g.userData.sunlit = true;                                      // the towers' shadow would hide it
  return put(g, x, 0, z, turn);
}
