// Emulation of the NES 2A03 sound chip (the "APU"), ported from the Python
// version: two pulse channels, the 4-bit triangle, the 15-bit LFSR noise
// channel, 11-bit timers, the non-linear DAC mixer and the output filters.
// Audio is generated 4x oversampled and decimated with an anti-aliasing filter.

import { resamplePoly } from '../dsp/resample.js';
import { roundHalfEven } from '../dsp/util.js';

export const CPU_HZ = 1789773.0;
export const FRAME_HZ = 60.0;
export const NOISE_PERIODS = [4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068];

const DUTY = [
  [0, 1, 0, 0, 0, 0, 0, 0],
  [0, 1, 1, 0, 0, 0, 0, 0],
  [0, 1, 1, 1, 1, 0, 0, 0],
  [1, 0, 0, 1, 1, 1, 1, 1],
];
const TRI = [];
for (let i = 15; i >= 0; i--) TRI.push(i);
for (let i = 0; i < 16; i++) TRI.push(i);

function lfsrSequence(short) {
  let reg = 1;
  const tap = short ? 6 : 1;
  const out = [];
  const seen = new Map();
  while (!seen.has(reg)) {
    seen.set(reg, out.length);
    out.push(reg & 1 ? 0 : 1);
    const fb = (reg & 1) ^ ((reg >> tap) & 1);
    reg = (reg >> 1) | (fb << 14);
  }
  return Uint8Array.from(out.slice(seen.get(reg)));
}
export const LFSR_LONG = lfsrSequence(false);
export const LFSR_SHORT = lfsrSequence(true);

export const midiToHz = (m) => 440.0 * 2.0 ** ((m - 69.0) / 12.0);

export function pulseTimer(freq) {
  const t = roundHalfEven(CPU_HZ / (16.0 * freq) - 1.0);
  return Math.min(2047, Math.max(8, t));
}

export function triangleTimer(freq) {
  const t = roundHalfEven(CPU_HZ / (32.0 * freq) - 1.0);
  return Math.min(2047, Math.max(2, t));
}

/** Per-frame (60 Hz) register values for every channel. */
export class FrameRegisters {
  constructor(n) {
    this.nFrames = n;
    const full = (v) => new Int32Array(n).fill(v);
    this.p1Period = full(400); this.p1Vol = full(0); this.p1Duty = full(2);
    this.p2Period = full(400); this.p2Vol = full(0); this.p2Duty = full(2);
    this.triPeriod = full(400); this.triOn = full(0);
    this.noisePeriod = full(8); this.noiseVol = full(0); this.noiseMode = full(0);
  }
}

function frameLengths(n, rate) {
  const out = new Int32Array(n);
  let prev = 0;
  for (let i = 0; i < n; i++) {
    const e = roundHalfEven(((i + 1) * rate) / FRAME_HZ);
    out[i] = e - prev;
    prev = e;
  }
  return out;
}

function mixSample(ps, tri, noise) {
  const pulse = ps > 0 ? 95.88 / (8128.0 / ps + 100.0) : 0;
  const tndIn = tri / 8227.0 + noise / 12241.0;
  const tnd = tndIn > 0 ? 159.79 / (1.0 / tndIn + 100.0) : 0;
  return Math.fround(pulse + tnd);
}

function butter1(fc, sr, high) {
  const wc = 4 * Math.tan((Math.PI * (fc / (sr / 2))) / 2);
  const d = 4 + wc;
  const a1 = (wc - 4) / d;
  return high ? { b0: 4 / d, b1: -4 / d, a1 } : { b0: wc / d, b1: wc / d, a1 };
}

function lfilter1({ b0, b1, a1 }, x) {
  const y = new Float64Array(x.length);
  let xp = 0, yp = 0;
  for (let i = 0; i < x.length; i++) {
    const v = b0 * x[i] + b1 * xp - a1 * yp;
    y[i] = v; xp = x[i]; yp = v;
  }
  return y;
}

/** Famicom output stage: first-order high-pass 37 Hz, low-pass 14 kHz. */
export const FAMICOM_FILTERS = [{ type: 'hp', freq: 37.0 }, { type: 'lp', freq: 14000.0 }];
/** NES-001 ("front loader"): high-pass 90 Hz and 440 Hz, low-pass 14 kHz. */
export const NES_FILTERS = [{ type: 'hp', freq: 90.0 }, { type: 'hp', freq: 440.0 }, { type: 'lp', freq: 14000.0 }];

/** First-order output filters, then a fixed gain (x1.6 keeps typical material below 0 dBFS). */
export function consoleFilters(x, sr, filters = FAMICOM_FILTERS, gain = 1.6) {
  let y = x;
  for (const f of filters) y = lfilter1(butter1(f.type === 'lp' ? Math.min(f.freq, 0.45 * sr) : f.freq, sr, f.type === 'hp'), y);
  if (y === x) y = Float64Array.from(x);
  for (let i = 0; i < y.length; i++) y[i] *= gain;
  return y;
}

/**
 * Render registers to audio. pan: {p1,p2,tri,noise} in [-1,1] or null (mono console mix).
 * Returns [left, right] Float32Arrays.
 */
export function render(regs, { sampleRate = 44100, oversample = 4, pan = null, chunkFrames = 1200, filters = FAMICOM_FILTERS } = {}) {
  const rate = sampleRate * oversample;
  const lengths = frameLengths(regs.nFrames, rate);
  let total = 0;
  for (const l of lengths) total += l;
  const stereo = !!pan && Object.values(pan).some((v) => Math.abs(v) > 1e-6);
  const L = new Float32Array(total), R = stereo ? new Float32Array(total) : null;
  const g = (k, side) => Math.sqrt(0.5 * (1 + side * (pan?.[k] ?? 0))) * Math.SQRT2;
  const gl = stereo ? { p1: g('p1', -1), p2: g('p2', -1), tri: g('tri', -1), noise: g('noise', -1) } : null;
  const gr = stereo ? { p1: g('p1', 1), p2: g('p2', 1), tri: g('tri', 1), noise: g('noise', 1) } : null;
  let ph1 = 0, ph2 = 0, phT = 0.5, posN = 0;
  let o = 0;
  for (let f0 = 0; f0 < regs.nFrames; f0 += chunkFrames) {
    const f1 = Math.min(regs.nFrames, f0 + chunkFrames);
    let s1 = 0, s2 = 0, sT = 0, sN = 0, c1 = ph1, c2 = ph2, cT = phT, cN = posN;
    for (let f = f0; f < f1; f++) {
      const len = lengths[f];
      const inc1 = CPU_HZ / (16.0 * (regs.p1Period[f] + 1.0)) / rate;
      const inc2 = CPU_HZ / (16.0 * (regs.p2Period[f] + 1.0)) / rate;
      const incT = (CPU_HZ / (32.0 * (regs.triPeriod[f] + 1.0))) * (regs.triOn[f] > 0 ? 1 : 0) / rate;
      const incN = CPU_HZ / NOISE_PERIODS[Math.min(15, Math.max(0, regs.noisePeriod[f]))] / rate;
      const d1 = DUTY[regs.p1Duty[f]], d2 = DUTY[regs.p2Duty[f]];
      const v1 = regs.p1Period[f] < 8 ? 0 : regs.p1Vol[f];
      const v2 = regs.p2Period[f] < 8 ? 0 : regs.p2Vol[f];
      const nv = regs.noiseVol[f];
      const seq = regs.noiseMode[f] > 0 ? LFSR_SHORT : LFSR_LONG;
      for (let i = 0; i < len; i++) {
        s1 += inc1; s2 += inc2; sT += incT; sN += incN;
        c1 = ph1 + s1; c2 = ph2 + s2; cT = phT + sT; cN = posN + sN;
        const p1 = d1[Math.floor(c1 * 8) & 7] * v1;
        const p2 = d2[Math.floor(c2 * 8) & 7] * v2;
        const tri = TRI[Math.floor(cT * 32) & 31];
        const noi = seq[Math.floor(cN) % seq.length] * nv;
        if (!stereo) L[o] = mixSample(p1 + p2, tri, noi);
        else {
          L[o] = mixSample(p1 * gl.p1 + p2 * gl.p2, tri * gl.tri, noi * gl.noise);
          R[o] = mixSample(p1 * gr.p1 + p2 * gr.p2, tri * gr.tri, noi * gr.noise);
        }
        o++;
      }
    }
    ph1 = c1 % 1.0; ph2 = c2 % 1.0; phT = cT % 1.0; posN = cN;
  }
  const finish = (x) => Float32Array.from(consoleFilters(resamplePoly(x, 1, oversample), sampleRate, filters));
  const left = finish(L);
  return [left, stereo ? finish(R) : left];
}
