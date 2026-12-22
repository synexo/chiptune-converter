// Stereo audio is passed around as [left, right] Float32Arrays at 44.1 kHz.

import { resample } from '../dsp/resample.js';

export const SR = 44100;

export function toMono([L, R]) {
  const out = new Float32Array(L.length);
  for (let i = 0; i < L.length; i++) out[i] = (L[i] + R[i]) / 2;
  return out;
}

/** a + k*b (stereo), b may be null. */
export function addStereo(a, b, k = 1) {
  if (!b) return a;
  const n = a[0].length;
  const L = new Float32Array(n), R = new Float32Array(n);
  for (let i = 0; i < n; i++) { L[i] = a[0][i] + k * b[0][i]; R[i] = a[1][i] + k * b[1][i]; }
  return [L, R];
}

export function rmsStereo([L, R]) {
  let s = 0;
  for (let i = 0; i < L.length; i++) s += L[i] * L[i] + R[i] * R[i];
  return Math.sqrt(s / Math.max(1, 2 * L.length));
}

/** mono 22.05 kHz version of a stereo 44.1 kHz signal (float32 like the Python version). */
export function mono22(st) {
  return Float32Array.from(resample(toMono(st), SR, 22050));
}

export function slice([L, R], start, end) {
  return [L.subarray(start, end), R.subarray(start, end)];
}
