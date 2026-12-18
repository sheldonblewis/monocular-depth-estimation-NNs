import * as THREE from "three";

// How the car moves. It flies at a steady speed, and the keys turn it and pitch it.
export const CRUISE = 22, TURN = 0.9, CLIMB = 0.5;              // m/s, rad/s, rad

const toward = (from, to, most) => from + Math.max(-most, Math.min(most, to - from));
export const start = (x, y, z, yaw) => ({ x, y, z, yaw, pitch: 0, turn: 0, speed: CRUISE });
export const pose = (s, q = new THREE.Quaternion()) => q.setFromEuler(new THREE.Euler(s.pitch, s.yaw, (-0.32 * s.turn) / TURN, "YXZ"));

/** Advance a state by dt. want = { turn, climb }, each in -1..1. Nothing moves into a place where blocked(x, y, z) is true. */
export function advance(s, want, dt, blocked = () => false) {
  s.turn = toward(s.turn, want.turn * TURN, 3 * dt);
  s.pitch = toward(s.pitch, want.climb * CLIMB, 1.1 * dt);
  s.yaw -= s.turn * dt;
  const step = CRUISE * dt, flat = Math.cos(s.pitch) * step;
  const x = s.x - Math.sin(s.yaw) * flat, y = s.y + Math.sin(s.pitch) * step, z = s.z - Math.cos(s.yaw) * flat;
  const from = { x: s.x, y: s.y, z: s.z };
  if (!blocked(x, y, z)) s.x = x, s.y = y, s.z = z;             // otherwise slide along whatever is in the way
  else if (!blocked(x, y, s.z)) s.x = x, s.y = y;
  else if (!blocked(s.x, y, z)) s.y = y, s.z = z;
  else if (!blocked(x, s.y, z)) s.x = x, s.z = z;
  else if (!blocked(s.x, y, s.z)) s.y = y;
  s.speed = Math.hypot(s.x - from.x, s.y - from.y, s.z - from.z) / dt;
  return s;
}
