import * as THREE from "three";

// The car's front camera: what the network sees, and the simulator's exact depth for checking it.
export const EYE = { width: 512, height: 288, focal: 0.58 };     // focal length as a share of the width, as in the training data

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

/** The network's depth for an image, in metres, from the local server. */
export async function askNetwork(bytes) {
  const reply = await fetch(`depth?w=${EYE.width}&h=${EYE.height}`, { method: "POST", body: bytes });
  if (!reply.ok) throw new Error(await reply.text());
  return new Float32Array(await reply.arrayBuffer());
}
