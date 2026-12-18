import * as THREE from "three";
import { pier6 } from "./pier6.js";
import { get } from "./get.js";

// A city from building outlines with heights and a picture of the ground: central Toronto, or downtown San Francisco.
// World axes: x east, y up, z south, in metres. The origin is the centre of the area, at street level.
export const SUN = new THREE.Vector3(-0.55, 0.72, 0.5).normalize();
export const HAZE = new THREE.Color("#bfd0de");

const random = (seed) => { const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };

function readBuildings(flat, tower) {
  const list = [];
  for (let i = 0; i < flat.length;) {
    const height = flat[i], n = flat[i + 1], ring = [];
    for (let k = 0; k < n; k++) ring.push(new THREE.Vector2(flat[i + 2 + 2 * k], flat[i + 3 + 2 * k]));
    i += 2 + 2 * n;
    const near = tower && ring.some((p) => Math.hypot(p.x - tower[0], p.y - tower[1]) < 34);
    if (near && height > 25) continue;                          // the CN Tower is modelled by hand
    if (THREE.ShapeUtils.area(ring) < 0) ring.reverse();
    list.push({ height, ring });
  }
  return list;
}

/** Centre and size of a tree's crown. */
function crownOf(spots, i) {
  const size = 2.2 + 2.1 * random(i), stem = 2.2 + 1.8 * random(i + 0.5);
  return [spots[2 * i], stem + size * 0.75, -spots[2 * i + 1], size, stem];
}

/** The height of the tallest building over each square metre. Used only to keep the car out of buildings. */
function heightMap(buildings, spots, low, high, tower) {
  const crowns = new Map();                                     // tree crowns by 16 m square, listed in the squares around them too
  for (let i = 0; 2 * i < spots.length; i++) {
    const c = crownOf(spots, i);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
      const key = `${Math.floor(c[0] / 16) + a},${Math.floor(c[2] / 16) + b}`;
      crowns.has(key) ? crowns.get(key).push(c) : crowns.set(key, [c]);
    }
  }
  const width = Math.ceil(high[0] - low[0]), depth = Math.ceil(high[1] - low[1]), map = new Float32Array(width * depth);
  for (const { height, ring } of buildings) {
    const ys = ring.map((p) => p.y - low[1]);
    for (let y = Math.max(0, Math.floor(Math.min(...ys))); y <= Math.min(depth - 1, Math.max(...ys)); y++) {
      const cuts = [];
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const a = ring[i], b = ring[j], at = y + 0.5 + low[1];
        if (a.y > at !== b.y > at) cuts.push(a.x + ((at - a.y) / (b.y - a.y)) * (b.x - a.x) - low[0]);
      }
      cuts.sort((p, q) => p - q);
      for (let c = 0; c + 1 < cuts.length; c += 2) {
        for (let x = Math.max(0, Math.floor(cuts[c])); x <= Math.min(width - 1, cuts[c + 1]); x++) map[y * width + x] = Math.max(map[y * width + x], height);
      }
    }
  }
  const solid = (x, y, z, margin = 0) => {
    if (y - margin <= 0) return true;
    if (tower && Math.hypot(x - tower[0], -z - tower[1]) - margin < towerRadius(y)) return true;
    for (const [tx, ty, tz, size] of crowns.get(`${Math.floor(x / 16)},${Math.floor(z / 16)}`) ?? []) {
      if (Math.hypot(x - tx, y - ty, z - tz) < 0.95 * size + margin) return true;
    }
    const reach = Math.ceil(margin), cx = Math.floor(x - low[0]), cy = Math.floor(-z - low[1]);
    for (let j = -reach; j <= reach; j++) {
      for (let i = -reach; i <= reach; i++) {
        const u = cx + i, v = cy + j;
        if (i * i + j * j <= margin * margin + 1 && u >= 0 && v >= 0 && u < width && v < depth && map[v * width + u] > y - margin) return true;
      }
    }
    return false;
  };
  return { solid, at: (x, z) => map[Math.floor(-z - low[1]) * width + Math.floor(x - low[0])] ?? 0 };
}

const PROFILE = [[0, 17], [12, 15], [60, 11.5], [150, 8.5], [300, 6.2], [330, 6], [333, 11], [337, 17], [343, 18.5], [349, 17.5], [353, 13], [360, 10],
  [364, 5.5], [442, 4.2], [445, 7], [450, 7], [453, 3.6], [470, 2.2], [510, 1.4], [553, 0.25]];
function towerRadius(y) {
  const i = PROFILE.findIndex(([h]) => h > y);
  if (i < 0) return 0;
  if (i === 0) return PROFILE[0][1];
  const [a, b] = [PROFILE[i - 1], PROFILE[i]];
  return a[1] + ((y - a[0]) / (b[0] - a[0])) * (b[1] - a[1]);
}

function cnTower(x, z) {
  const group = new THREE.Group();
  const concrete = new THREE.MeshLambertMaterial({ color: "#b7b4ac" }), dark = new THREE.MeshLambertMaterial({ color: "#39424c" }), white = new THREE.MeshLambertMaterial({ color: "#dfe2e4" });
  const lathe = (rows, m) => group.add(new THREE.Mesh(new THREE.LatheGeometry(rows.map(([h, r]) => new THREE.Vector2(r, h)), 40), m));
  lathe([[0, 9], [330, 5.4]], concrete);
  for (let k = 0; k < 3; k++) {                                 // three tapering legs
    const leg = new THREE.Shape([[-3.4, 0], [3.4, 0], [1.6, 330], [-1.6, 330]].map((p) => new THREE.Vector2(...p)));
    const g = new THREE.ExtrudeGeometry(leg, { depth: 1, bevelEnabled: false }), p = g.attributes.position;
    for (let i = 0; i < p.count; i++) p.setZ(i, p.getZ(i) * (17 - 10.6 * Math.min(1, p.getY(i) / 330) ** 0.6));
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, concrete);
    m.rotation.y = (k * 2 * Math.PI) / 3 + 0.5;
    group.add(m);
  }
  lathe([[330, 5.5], [333, 11], [336, 16.5], [338, 17.8]], white);
  lathe([[338, 17.8], [346, 18.4]], dark);
  lathe([[346, 18.4], [348, 18.4], [350, 15], [356, 13]], white);
  lathe([[356, 12], [360, 10.5]], dark);
  lathe([[360, 10.5], [364, 5.2], [442, 4], [444, 6.6]], concrete);
  lathe([[444, 6.8], [450, 6.8]], dark);
  lathe([[450, 6.8], [453, 3.6], [470, 2.2], [510, 1.4], [553, 0.2]], white);
  group.position.set(x, 0, z);
  return group;
}

// Windows drawn in the shader. uv counts bays along the wall and storeys up it; look = style, tint seed, wall height.
const FACADE = `
  vec2 cell = floor(vBay), p = fract(vBay), soft = fwidth(vBay) * .75 + .01;
  float style = vLook.x, seed = vLook.y;
  vec2 frame = style < .5 ? vec2(.05, .09) : style < 1.5 ? vec2(.2, .24) : style < 2.5 ? vec2(.28, .27) : style < 3.5 ? vec2(.1, .16) : vec2(.08, .5);
  vec2 edge = smoothstep(frame - soft, frame + soft, p) * (1. - smoothstep(1. - frame - soft, 1. - frame + soft, p));
  float sharp = 1. - smoothstep(.35, 1.1, max(soft.x, soft.y));
  float share = (1. - 2. * frame.x) * (1. - 2. * frame.y);
  float window = mix(share, edge.x * edge.y, sharp);
  vec3 wall = style < .5 ? mix(vec3(.52, .58, .62), vec3(.70, .73, .74), seed) : style < 1.5 ? mix(vec3(.60, .57, .52), vec3(.78, .76, .72), seed)
    : style < 2.5 ? mix(vec3(.42, .24, .18), vec3(.62, .46, .36), seed) : style < 3.5 ? mix(vec3(.10, .10, .11), vec3(.26, .24, .22), seed) : vec3(.66, .65, .62);
  wall *= .93 + .07 * mix(.5, step(.5, fract(vBay.y * 4.)), sharp);
  float noise = fract(sin(dot(cell + seed * 91., vec2(12.9898, 78.233))) * 43758.5453);
  vec3 glass = style < .5 ? mix(vec3(.20, .33, .42), vec3(.26, .42, .44), seed) : style > 2.5 && style < 3.5 ? vec3(.10, .12, .14) : vec3(.16, .20, .25);
  glass *= .75 + .5 * mix(.5, noise, sharp);
  glass = mix(glass, vec3(.82, .80, .72), step(.9, noise) * sharp * (style > 2.5 ? .12 : .3));
  vec3 view = normalize(vWorld - cameraPosition), bounce = reflect(view, normalize(vFace));
  float mirror = .12 + .6 * pow(1. - abs(dot(view, normalize(vFace))), 3.);
  glass = mix(glass, mix(vec3(.42, .46, .50), vec3(.66, .80, .94), smoothstep(-.15, .35, bounce.y)), style < .5 ? mirror + .18 : mirror);
  float street = 1. - smoothstep(4.2, 4.5, vWorld.y);
  diffuseColor.rgb = mix(mix(wall, glass, window), mix(vec3(.18, .20, .22), vec3(.62, .58, .5), step(.7, noise)), street * .7);
`;

function walls(buildings, at) {
  const position = [], normal = [], bay = [], look = [], index = [];
  buildings.forEach(({ height, ring }, b) => {
    const centre = ring[0], pick = random(Math.round(centre.x / 25) * 7 + Math.round(centre.y / 25) * 13);
    const broad = Math.abs(THREE.ShapeUtils.area(ring)) > 14000 && height < 130;
    const style = broad ? 4 : height > 90 ? (pick < 0.6 ? 0 : pick < 0.82 ? 1 : 3) : height > 25 ? (pick < 0.35 ? 0 : pick < 0.8 ? 1 : 2) : pick < 0.65 ? 2 : 1;
    const wide = [1.6, 3.2, 2.6, 1.6, 6][style], floors = Math.max(1, Math.round(height / 3.7)), seed = random(Math.round(centre.x / 25) + Math.round(centre.y / 25) * 3.7);
    for (let i = 0; i < ring.length; i++) {
      const a = ring[i], c = ring[(i + 1) % ring.length], length = a.distanceTo(c);
      if (length < 0.05) continue;
      const n = [(c.y - a.y) / length, 0, (c.x - a.x) / length], bays = Math.max(1, Math.round(length / wide)), k = position.length / 3;
      // Draw only the part that shows: above whatever stands outside the wall, and not where a taller part covers it.
      let foot = height, covered = true;
      for (const t of [0.1, 0.5, 0.9]) {
        const x = a.x + t * (c.x - a.x), y = a.y + t * (c.y - a.y);
        foot = Math.min(foot, at(x + 1.2 * n[0], -(y - 1.2 * n[2]))), covered &&= at(x - n[0], -(y + n[2])) > height + 0.5;
      }
      if (covered || foot >= height - 0.05) continue;
      position.push(a.x, foot, -a.y, c.x, foot, -c.y, c.x, height, -c.y, a.x, height, -a.y);
      for (let j = 0; j < 4; j++) normal.push(...n), look.push(style, seed, height);
      const low = (floors * foot) / height;
      bay.push(0, low, bays, low, bays, floors, 0, floors);
      index.push(k, k + 1, k + 2, k, k + 2, k + 3);
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(normal, 3));
  g.setAttribute("bay", new THREE.Float32BufferAttribute(bay, 2));
  g.setAttribute("look", new THREE.Float32BufferAttribute(look, 3));
  g.setIndex(index);
  const m = new THREE.MeshLambertMaterial({ side: THREE.DoubleSide });
  m.onBeforeCompile = (s) => {
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute vec2 bay; attribute vec3 look; varying vec2 vBay; varying vec3 vLook, vWorld, vFace;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvBay = bay; vLook = look; vWorld = position; vFace = normal;");
    s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec2 vBay; varying vec3 vLook, vWorld, vFace;")
      .replace("#include <color_fragment>", `#include <color_fragment>\n{${FACADE}}`);
  };
  return new THREE.Mesh(g, m);
}

function roofs(buildings, low, high, photo) {
  const position = [], uv = [], index = [];
  for (const { height, ring } of buildings) {
    const k = position.length / 3;
    for (const p of ring) position.push(p.x, height, -p.y), uv.push((p.x - low[0]) / (high[0] - low[0]), (p.y - low[1]) / (high[1] - low[1]));
    for (const t of THREE.ShapeUtils.triangulateShape(ring, [])) index.push(...t.map((i) => i + k));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(index);
  g.computeVertexNormals();
  return new THREE.Mesh(g, new THREE.MeshLambertMaterial({ color: "#c9c9c9", map: photo, side: THREE.DoubleSide }));
}

/** The Ferry Building's clock tower, 71 m, by hand. heading = the way its front faces, radians from east towards north. */
function clockTower(x, z, heading) {
  const group = new THREE.Group(), stone = new THREE.MeshLambertMaterial({ color: "#b9b5aa" }), dark = new THREE.MeshLambertMaterial({ color: "#5f6368" });
  const block = (w, from, to, m = stone) => group.add(new THREE.Mesh(new THREE.BoxGeometry(w, to - from, w).translate(0, (from + to) / 2, 0), m));
  block(10.5, 0, 38), block(11.5, 38, 39.5), block(9.6, 39.5, 43.5, dark), block(11, 43.5, 45), block(10.2, 45, 54), block(11, 54, 55);
  for (let k = 0; k < 4; k++) {                                 // a clock on each face
    const face = new THREE.Mesh(new THREE.CircleGeometry(3.3, 40), new THREE.MeshLambertMaterial({ color: "#eeeadf" }));
    face.position.set(5.16 * Math.sin((k * Math.PI) / 2), 49.5, 5.16 * Math.cos((k * Math.PI) / 2)), face.rotation.y = (k * Math.PI) / 2;
    group.add(face);
  }
  const round = (r0, r1, from, to, m = stone) => group.add(new THREE.Mesh(new THREE.CylinderGeometry(r1, r0, to - from, 8).translate(0, (from + to) / 2, 0), m));
  round(4.3, 4.3, 55, 61, dark), round(4.8, 4.6, 61, 62), round(3.4, 3.2, 62, 65.5), round(3.3, 0.4, 65.5, 69), round(0.15, 0.1, 69, 71.4, dark);
  group.position.set(x, 0, z), group.rotation.y = heading;
  return group;
}

function trees(spots) {
  const n = spots.length / 2, crown = new THREE.IcosahedronGeometry(1, 3), p = crown.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const v = new THREE.Vector3().fromBufferAttribute(p, i), r = 0.82 + 0.3 * random(Math.round(v.x * 40) + Math.round(v.y * 40) * 1.7 + Math.round(v.z * 40) * 2.9);
    p.setXYZ(i, v.x * r, v.y * r, v.z * r);
  }
  const soft = crown.attributes.normal;                         // rounded shading with a little of the bumps
  for (let i = 0; i < p.count; i++) {
    const v = new THREE.Vector3().fromBufferAttribute(p, i).normalize();
    soft.setXYZ(i, v.x, v.y, v.z);
  }
  const crowns = new THREE.InstancedMesh(crown, new THREE.MeshLambertMaterial(), n);
  const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.16, 0.24, 1, 6).translate(0, 0.5, 0), new THREE.MeshLambertMaterial({ color: "#5d4c3c" }), n);
  const m = new THREE.Matrix4(), c = new THREE.Color(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < n; i++) {
    const [x, y, z, s, h] = crownOf(spots, i);
    crowns.setMatrixAt(i, m.compose(new THREE.Vector3(x, y, z), q.setFromAxisAngle(up, i), new THREE.Vector3(s, s * 1.1, s)));
    crowns.setColorAt(i, c.setHSL(0.26 + 0.05 * random(i * 3), 0.34, 0.2 + 0.1 * random(i * 5)));
    trunks.setMatrixAt(i, m.compose(new THREE.Vector3(x, 0, z), q, new THREE.Vector3(1, h + 1, 1)));
  }
  return [crowns, trunks];
}

export function sky() {
  const m = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false, uniforms: { sun: { value: SUN }, haze: { value: HAZE } },
    vertexShader: "varying vec3 d; void main() { d = position; gl_Position = projectionMatrix * vec4(mat3(modelViewMatrix) * position, 1.); gl_Position.z = gl_Position.w * .99999; }",
    fragmentShader: `varying vec3 d; uniform vec3 sun, haze;
      float h(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float n(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
        return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
      void main() { vec3 v = normalize(d); float up = max(v.y, 0.);
        vec3 c = mix(haze, vec3(.16, .36, .66), pow(up, .55));
        vec2 q = v.xz / (up + .12) * 1.6; float f = 0., a = .5;
        for (int i = 0; i < 5; i++) { f += a * n(q); q = q * 2.03 + 7.; a *= .5; }
        c = mix(c, vec3(1.), smoothstep(.52, .78, f) * smoothstep(.02, .25, up) * .85);
        c += vec3(1., .9, .7) * (pow(max(dot(v, sun), 0.), 900.) * 2. + pow(max(dot(v, sun), 0.), 12.) * .18);
        gl_FragColor = vec4(c, 1.);
        #include <colorspace_fragment>
      }`,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), m);
  mesh.frustumCulled = false, mesh.renderOrder = -1;
  return mesh;
}

export async function loadCity(renderer, base = "data/city/") {
  const bytes = async (f) => (await get(base + f)).arrayBuffer();
  const [info, flat, spots, photo] = await Promise.all([get(base + "city.json").then((r) => r.json()), bytes("buildings.bin").then((b) => new Float32Array(b)),
    bytes("trees.bin").then((b) => new Float32Array(b)), get(base + "ground.jpg").then(async (r) => new THREE.TextureLoader().loadAsync(URL.createObjectURL(await r.blob())))]);
  photo.colorSpace = THREE.SRGBColorSpace, photo.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const { low, high, tower, clock, bay, pier } = info, buildings = readBuildings(flat, tower), scene = new THREE.Scene();
  scene.fog = new THREE.Fog(HAZE, 500, 3200);
  const dome = sky();
  scene.add(dome, new THREE.HemisphereLight("#dbe8f5", "#8c857a", 1.9));
  const sun = new THREE.DirectionalLight("#fff1dc", 2.6);
  sun.position.copy(SUN).multiplyScalar(1800), sun.castShadow = true;
  Object.assign(sun.shadow.camera, { left: -1500, right: 1500, top: 1500, bottom: -1500, near: 200, far: 3600 });
  const fine = Math.min(renderer.capabilities.maxTextureSize, matchMedia("(pointer: coarse)").matches ? 4096 : 8192);      // phones have less memory
  sun.shadow.mapSize.set(fine, fine), sun.shadow.bias = -0.0006, sun.shadow.normalBias = 0.8;
  scene.add(sun);
  const wide = high[0] - low[0], deep = high[1] - low[1], middle = [(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2];
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(wide, deep).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ color: "#d6d6d6", map: photo }));
  ground.position.set(middle[0], 0, middle[1]);
  // Beyond the photo: more city to the north and the lake to the south.
  const land = new THREE.Mesh(new THREE.PlaneGeometry(12000, 6000).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ color: "#8e9189" }));
  land.position.set(0, -0.6, tower ? middle[1] - 3000 + deep / 2 - 250 : 0);
  const lake = new THREE.Mesh(new THREE.PlaneGeometry(12000, 6000).rotateX(-Math.PI / 2), new THREE.MeshLambertMaterial({ color: "#2f4b50" }));
  lake.position.set(0, -0.8, middle[1] + 3000 + deep / 2 - 250);
  const map = heightMap(buildings, spots, low, high, tower);
  // A building modelled by hand is left out of the plain ones, but still keeps the car out.
  const plain = pier ? buildings.filter(({ ring }) => Math.hypot(ring.reduce((a, p) => a + p.x, 0) / ring.length - pier[0], ring.reduce((a, p) => a + p.y, 0) / ring.length - pier[1]) > 4) : buildings;
  const mirror = pier && new THREE.PMREMGenerator(renderer).fromScene(new THREE.Scene().add(sky()), 0, 0.1, 100).texture;
  const solid = [walls(plain, map.at), roofs(plain, low, high, photo), ...(pier ? [pier6(pier[0], -pier[1], pier[2], mirror)] : []), ...(tower ? [cnTower(tower[0], -tower[1])] : []), ...(clock ? [clockTower(clock[0], -clock[1], clock[2])] : []), ...trees(spots)];
  if (bay) {                                                    // water beyond a straight shore: a point on it, and the way out, as for clock
    lake.geometry.translate(0, 0, -3000), lake.rotation.y = bay[2] - Math.PI / 2, lake.position.set(bay[0], 0.3, -bay[1]);
  }
  scene.add(ground, land, ...(tower || bay ? [lake] : []), ...solid);
  for (const o of solid) o.traverse((c) => { c.castShadow = true, c.receiveShadow = !o.userData.sunlit; });
  ground.receiveShadow = true;
  renderer.shadowMap.enabled = true, renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false, renderer.shadowMap.needsUpdate = true;       // nothing in the city moves
  return { scene, sky: dome, low, high, tower, pier, ...map };
}
