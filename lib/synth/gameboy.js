// Game Boy (DMG) sound: two pulse channels (11-bit frequency registers, 4-bit
// volume), the wave channel playing a 32-step 4-bit wavetable, and the noise
// channel's LFSR in 15-bit and 7-bit modes.  Channels go through 4-bit DACs,
// are mixed linearly and pass the console's output capacitor (high-pass).
// Driven by the same 60 Hz instrument driver as the NES chip.

import { FRAME_HZ, NOISE_PERIODS, CPU_HZ as NES_CPU, midiToHz } from './apu.js';
import { sequenceFrames } from './driver.js';
import { resamplePoly } from '../dsp/resample.js';
import { consoleFilters } from './apu.js';

const DUTY = [
  [0, 0, 0, 0, 0, 0, 0, 1],
  [1, 0, 0, 0, 0, 0, 0, 1],
  [1, 0, 0, 0, 0, 1, 1, 1],
  [0, 1, 1, 1, 1, 1, 1, 0],
];

export const WAVES = {
  triangle: [...Array.from({ length: 16 }, (_, i) => i), ...Array.from({ length: 16 }, (_, i) => 15 - i)],
  sine: Array.from({ length: 32 }, (_, i) => Math.round(7.5 + 7.5 * Math.sin((2 * Math.PI * i) / 32))),
  saw: Array.from({ length: 32 }, (_, i) => Math.floor(i / 2)),
  square: Array.from({ length: 32 }, (_, i) => (i < 16 ? 15 : 0)),
};

// 7-bit and 15-bit LFSR output sequences (1 = high)
function lfsr(width7) {
  let reg = 0x7fff;
  const out = [];
  const seen = new Map();
  while (!seen.has(reg)) {
    seen.set(reg, out.length);
    out.push(~reg & 1);
    const x = (reg & 1) ^ ((reg >> 1) & 1);
    reg = (reg >> 1) | (x << 14);
    if (width7) reg = (reg & ~(1 << 6)) | (x << 6);
  }
  return Uint8Array.from(out.slice(seen.get(reg)));
}
const LFSR15 = lfsr(false), LFSR7 = lfsr(true);

// Game Boy noise clocks: 262144 / (r * 2^s) Hz, r = 0.5, 1..7, s = 0..13
const GB_NOISE = [];
for (let s = 0; s < 14; s++) for (const r of [0.5, 1, 2, 3, 4, 5, 6, 7]) GB_NOISE.push(262144 / (r * 2 ** s));
/** NES noise period index -> nearest Game Boy LFSR clock. */
const NOISE_CLOCK = NOISE_PERIODS.map((p) => {
  const target = NES_CPU / p;
  return GB_NOISE.reduce((b, c) => (Math.abs(Math.log(c / target)) < Math.abs(Math.log(b / target)) ? c : b));
});

const gbPulseFreq = (hz) => { const x = Math.min(2047, Math.max(0, Math.round(2048 - 131072 / hz))); return 131072 / (2048 - x); };
const gbWaveFreq = (hz) => { const x = Math.min(2047, Math.max(0, Math.round(2048 - 65536 / hz))); return 65536 / (2048 - x); };

export function renderGameBoy(channels, specs, duration, { sampleRate = 44100, oversample = 4, pan = null, wave = 'triangle', filters = [{ type: 'hp', freq: 28 }] } = {}) {
  const fr = sequenceFrames(channels, specs, duration);
  const n = fr.nFrames;
  const rate = sampleRate * oversample;
  const lengths = new Int32Array(n);
  let prev = 0, total = 0;
  for (let i = 0; i < n; i++) { const e = Math.round(((i + 1) * rate) / FRAME_HZ); lengths[i] = e - prev; prev = e; total += lengths[i]; }
  const table = WAVES[wave] || WAVES.triangle;
  const freqs = (ch, conv) => {
    if (!ch) return null;
    const ok = ch.pitch.map((p) => (Number.isNaN(p) ? 0 : 1));
    // hold the last frequency through silences so the phase stays continuous
    const f = new Float64Array(n);
    let last = 440;
    for (let i = 0; i < n; i++) { if (ok[i]) last = conv(midiToHz(ch.pitch[i])); f[i] = last; }
    return { f, ok };
  };
  const p1 = freqs(fr.pulse1, gbPulseFreq), p2 = freqs(fr.pulse2, gbPulseFreq), w = freqs(fr.triangle, gbWaveFreq);
  const stereo = !!pan && Object.values(pan).some((v) => Math.abs(v) > 1e-6);
  const gainL = (k) => (stereo ? Math.min(1, 1 - (pan[k] ?? 0)) : 1), gainR = (k) => (stereo ? Math.min(1, 1 + (pan[k] ?? 0)) : 1);
  const L = new Float32Array(total), R = stereo ? new Float32Array(total) : null;
  let a1 = 0, a2 = 0, aw = 0, an = 0, o = 0;
  const dac = (d) => d / 7.5 - 1; // 4-bit DAC, digital 0..15 -> -1..1
  for (let f = 0; f < n; f++) {
    const len = lengths[f];
    const v1 = fr.pulse1 && p1.ok[f] ? fr.pulse1.vol[f] : 0, v2 = fr.pulse2 && p2.ok[f] ? fr.pulse2.vol[f] : 0;
    const vw = fr.triangle && w.ok[f] && fr.triangle.vol[f] > 0 ? 1 : 0;
    const vn = fr.noise ? fr.noise.vol[f] : 0;
    const d1 = DUTY[fr.pulse1 ? fr.pulse1.duty[f] : 2], d2 = DUTY[fr.pulse2 ? fr.pulse2.duty[f] : 2];
    const i1 = p1 ? p1.f[f] / rate : 0, i2 = p2 ? p2.f[f] / rate : 0, iw = w ? w.f[f] / rate : 0;
    const iN = fr.noise ? NOISE_CLOCK[Math.min(15, Math.max(0, fr.noise.nper[f]))] / rate : 0;
    const seq = fr.noise && fr.noise.nmode[f] > 0 ? LFSR7 : LFSR15;
    for (let i = 0; i < len; i++) {
      a1 += i1; a2 += i2; aw += iw; an += iN;
      // a channel whose volume is 0 has its DAC off (no DC step)
      const c1 = v1 ? dac(d1[Math.floor(a1 * 8) & 7] * v1) : 0;
      const c2 = v2 ? dac(d2[Math.floor(a2 * 8) & 7] * v2) : 0;
      const cw = vw ? dac(table[Math.floor(aw * 32) & 31]) * 0.8 : 0;
      const cn = vn ? dac(seq[Math.floor(an) % seq.length] * vn) : 0;
      if (!stereo) L[o] = (c1 + c2 + cw + cn) / 4;
      else {
        L[o] = (c1 * gainL('p1') + c2 * gainL('p2') + cw * gainL('tri') + cn * gainL('noise')) / 4;
        R[o] = (c1 * gainR('p1') + c2 * gainR('p2') + cw * gainR('tri') + cn * gainR('noise')) / 4;
      }
      o++;
    }
    a1 %= 1; a2 %= 1; aw %= 1;
  }
  const finish = (x) => Float32Array.from(consoleFilters(resamplePoly(x, 1, oversample), sampleRate, filters, 1.0));
  const left = finish(L);
  return [left, stereo ? finish(R) : left];
}
