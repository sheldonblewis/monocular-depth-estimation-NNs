// The magma colour map as a polynomial, near light and far dark. flight.js has the same fit in its shader.
const FIT = [[-.0021, -.0007, -.0054], [.2516, .6775, 2.494], [8.3537, -3.5777, .3145], [-27.6687, 14.2647, -13.6492],
  [52.1761, -27.9436, 12.9442], [-50.7685, 29.0466, 4.2342], [18.6557, -11.4898, -5.602]];

/** Red, green and blue, 0 to 255, for a position from 0 (near) to 1 (far). */
export function ramp(t) {
  const s = 1 - Math.min(1, Math.max(0, t));
  return [0, 1, 2].map((j) => 255 * Math.min(1, Math.max(0, FIT.reduceRight((v, r) => v * s + r[j], 0))));
}

export function scaleBar(width) {
  const c = new OffscreenCanvas(width, 1), pen = c.getContext("2d");
  for (let i = 0; i < width; i++) pen.fillStyle = `rgb(${ramp(i / (width - 1))})`, pen.fillRect(i, 0, 1, 1);
  return c;
}
