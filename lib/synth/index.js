import { render } from './apu.js';
import { sequence } from './driver.js';
import { getPreset } from './presets.js';

export { getPreset, PRESETS } from './presets.js';
export { render, sequence };

export const SR = 44100;

/** Consistent loudness without clipping (RMS -16 dBFS, peak <= 0.95), on both channels together. */
export function normalizeLoudness([L, R], targetRmsDb = -16.0, peak = 0.95) {
  let s = 0, pk = 0;
  const n = L.length;
  for (let i = 0; i < n; i++) { s += L[i] * L[i] + R[i] * R[i]; }
  const rms = Math.sqrt(s / (2 * n) + 1e-12);
  let gain = 10 ** (targetRmsDb / 20) / rms;
  for (let i = 0; i < n; i++) pk = Math.max(pk, Math.abs(L[i] * gain), Math.abs(R[i] * gain));
  pk += 1e-12;
  if (pk > peak) gain *= peak / pk;
  const outL = new Float32Array(n), outR = L === R ? outL : new Float32Array(n);
  for (let i = 0; i < n; i++) outL[i] = L[i] * gain;
  if (outR !== outL) for (let i = 0; i < n; i++) outR[i] = R[i] * gain;
  return [outL, outR];
}

/** Arrangement -> stereo audio at 44.1 kHz. preset: name or a preset object. */
export function synthesize(arr, preset = 'nes', { sampleRate = SR } = {}) {
  const p = typeof preset === 'string' ? getPreset(preset) : preset;
  const regs = sequence(arr.channels, p.channels, arr.analysis.duration);
  let [L, R] = render(regs, { sampleRate, pan: p.pan });
  const n = Math.round(arr.analysis.duration * sampleRate) + Math.trunc(0.5 * sampleRate);
  L = L.subarray(0, n);
  R = R === undefined ? L : R.subarray(0, n);
  return normalizeLoudness([L, R]);
}
