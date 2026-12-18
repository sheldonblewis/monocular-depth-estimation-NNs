import * as THREE from "three";
import { get } from "./get.js";

// The car's front camera: what the network sees, and the simulator's exact depth for checking it.
export const SERVED = ["localhost", "127.0.0.1"].includes(location.hostname) && !location.search.includes("browser");      // scripts/serve.py is faster
// The network in the browser shares the graphics card with the drawing, so it gets a smaller picture.
export const EYE = { ...(SERVED ? { width: 512, height: 288 } : { width: 288, height: 160 }), focal: 0.58 };     // focal length as a share of the width, as in the training data

const pass = (fragment, uniforms) => new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
  uniforms, depthTest: false, depthWrite: false, vertexShader: "varying vec2 p; void main() { p = uv; gl_Position = vec4(position.xy, 0., 1.); }",
  fragmentShader: `varying vec2 p; ${fragment}` }));

export class Eye {
  constructor(renderer, scene) {
    Object.assign(this, { renderer, scene });
    const { width: w, height: h, focal } = EYE;
    this.camera = new THREE.PerspectiveCamera((2 * Math.atan((0.5 * h) / (focal * w)) * 180) / Math.PI, w / h, 0.5, 6000);
    this.view = new THREE.WebGLRenderTarget(w, h, { samples: 4, type: THREE.HalfFloatType, depthTexture: new THREE.DepthTexture(w, h, THREE.FloatType) });
    this.colour = new THREE.WebGLRenderTarget(w, h);
    this.exact = new THREE.WebGLRenderTarget(w, h, { type: THREE.FloatType, format: THREE.RGBAFormat });
    this.flat = new THREE.Camera();
    this.toColour = new THREE.Scene().add(pass("uniform sampler2D t; void main() { gl_FragColor = sRGBTransferOETF(vec4(clamp(texture2D(t, vec2(p.x, 1. - p.y)).rgb, 0., 1.), 1.)); }", { t: { value: this.view.texture } }));
    this.toDepth = new THREE.Scene().add(pass("uniform sampler2D t; uniform vec2 c; void main() { float z = texture2D(t, vec2(p.x, 1. - p.y)).r; gl_FragColor = vec4(c.x * c.y / (c.y - z * (c.y - c.x)), 0., 0., 1.); }",
      { t: { value: this.view.depthTexture }, c: { value: new THREE.Vector2(0.5, 6000) } }));
    this.bytes = new Uint8Array(4 * w * h);
  }

  /** Draw the view from `position` and `quaternion`. Resolves to RGBA bytes, top row first.
   *  Reading at once avoids timers, which browsers slow down in background tabs. */
  async look(position, quaternion, atOnce = false) {
    const r = this.renderer, before = r.getRenderTarget();
    this.camera.position.copy(position), this.camera.quaternion.copy(quaternion);
    r.setRenderTarget(this.view), r.clear(), r.render(this.scene, this.camera);
    r.setRenderTarget(this.colour), r.render(this.toColour, this.flat);
    r.setRenderTarget(before);
    if (atOnce) r.readRenderTargetPixels(this.colour, 0, 0, EYE.width, EYE.height, this.bytes);
    else await r.readRenderTargetPixelsAsync(this.colour, 0, 0, EYE.width, EYE.height, this.bytes);
    return this.bytes;
  }

  /** Exact depth of the last view, in metres. */
  truth() {
    const r = this.renderer, before = r.getRenderTarget(), out = new Float32Array(4 * EYE.width * EYE.height);
    r.setRenderTarget(this.exact), r.render(this.toDepth, this.flat), r.setRenderTarget(before);
    r.readRenderTargetPixels(this.exact, 0, 0, EYE.width, EYE.height, out);
    return out.filter((_, i) => i % 4 === 0);
  }
}

const RUNTIME = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";
let network;

/** Whether the network can run: on the local server, or in this browser on the graphics card. */
export const canRun = async () => SERVED || Boolean((await navigator.gpu?.requestAdapter())?.features.has("shader-f16"));      // the network is stored at half precision

const load = () => (network ??= import(`${RUNTIME}ort.webgpu.min.mjs`).then(async (ort) => {
  ort.env.wasm.wasmPaths = RUNTIME;
  return { ort, session: await ort.InferenceSession.create(new Uint8Array(await (await get("data/depth.onnx")).arrayBuffer()), { executionProviders: ["webgpu"] }) };
}));

/** Start fetching the network, so that it is ready by the time the city is. */
export const warm = async () => { if (!SERVED && (await canRun())) load().catch(() => {}); };

/** The network's depth for an image, in metres. Negative where its two predictions disagree. */
export async function askNetwork(bytes) {
  if (SERVED) return new Float32Array(await (await fetch(`depth?w=${EYE.width}&h=${EYE.height}`, { method: "POST", body: bytes })).arrayBuffer());
  const { ort, session } = await load(), n = EYE.width * EYE.height, image = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) image[i] = bytes[4 * i] / 255, image[n + i] = bytes[4 * i + 1] / 255, image[2 * n + i] = bytes[4 * i + 2] / 255;
  return (await session.run({ image: new ort.Tensor("float32", image, [1, 3, EYE.height, EYE.width]) })).depth.data;
}
