// Drum transcription: kick / snare / hi-hat / crash from the drum stem
// (band-wise spectral flux, ported from drums.py).

import { stft, fftFrequencies } from '../dsp/spectral.js';
import { peakPick } from '../dsp/onset.js';
import { percentile, rms } from '../dsp/util.js';
import { note } from '../arrange.js';

const SR = 44100, N_FFT = 2048, HOP = 441;

function bandRange(freqs, lo, hi) {
  let a = 0;
  while (a < freqs.length && freqs[a] < lo) a++;
  let b = a;
  while (b < freqs.length && freqs[b] < hi) b++;
  return [a, b];
}

function bandFlux(S, freqs, lo, hi) {
  const [a, b] = bandRange(freqs, lo, hi);
  const { data, nFrames, nBins } = S;
  const flux = new Float64Array(nFrames);
  for (let t = 1; t < nFrames; t++) {
    let s = 0;
    for (let k = a; k < b; k++) {
      const d = Math.log1p(100.0 * data[t * nBins + k]) - Math.log1p(100.0 * data[(t - 1) * nBins + k]);
      if (d > 0) s += d;
    }
    flux[t] = s;
  }
  return flux;
}

function bandEnergy(S, freqs, lo, hi) {
  const [a, b] = bandRange(freqs, lo, hi);
  const { data, nFrames, nBins } = S;
  const e = new Float64Array(nFrames);
  for (let t = 0; t < nFrames; t++) { let s = 0; for (let k = a; k < b; k++) s += data[t * nBins + k]; e[t] = s; }
  return e;
}

const winMax = (x, a, b) => { let m = -Infinity; for (let i = Math.max(0, a); i < Math.min(b, x.length); i++) m = Math.max(m, x[i]); return m; };
const winSum = (x, a, b) => { let s = 0; for (let i = Math.max(0, a); i < Math.min(b, x.length); i++) s += x[i]; return s; };

/** drums: mono Float32Array at 44.1 kHz. */
export function transcribeDrums(y, sensitivity = 1.0) {
  if (rms(y) < 1e-4) return [];
  const S = stft(y, N_FFT, HOP).magnitude(2);
  const freqs = fftFrequencies(SR, N_FFT);
  const low = bandFlux(S, freqs, 30, 130);
  const mid1 = bandFlux(S, freqs, 150, 1200), mid2 = bandFlux(S, freqs, 1200, 5000);
  const mid = mid1.map((v, i) => v + 0.6 * mid2[i]);
  const high = bandFlux(S, freqs, 7000, 16000);
  const total = bandFlux(S, freqs, 30, 16000);
  let mx = 0;
  for (const v of total) mx = Math.max(mx, v);
  if (mx <= 0) return [];
  const e = total.map((v) => v / mx);
  const cand = peakPick(e, 3, 3, 10, 10, 0.08 / sensitivity, 4);
  if (!cand.length) return [];
  const norm = (x) => { const ref = percentile(cand.map((f) => x[f]), 90) + 1e-9; return x.map((v) => v / ref); };
  const loN = norm(low), miN = norm(mid), hiN = norm(high);
  const eLow = bandEnergy(S, freqs, 30, 130), eMid = bandEnergy(S, freqs, 150, 5000), eHigh = bandEnergy(S, freqs, 7000, 16000);
  const totRef = percentile(cand.map((f) => total[f]), 90) + 1e-9;
  const notes = [];
  for (const f of cand) {
    const a = winMax(loN, f - 1, f + 3), b = winMax(miN, f - 1, f + 3), c = winMax(hiN, f - 1, f + 3);
    const strength = Math.min(1.5, Math.max(0, total[f] / totRef));
    if (strength < 0.12) continue;
    const el = winSum(eLow, f, f + 6), em = winSum(eMid, f, f + 6), eh = winSum(eHigh, f, f + 6);
    const tot = el + em + eh + 1e-12;
    const t = (f * HOP) / SR;
    let kind = null;
    if (a > 0.45 && el / tot > 0.45 && a >= 0.8 * b) kind = 'kick';
    else if (b > 0.4 && em / tot > 0.25) kind = 'snare';
    else if (c > 0.3) kind = 'hat';
    else if (a > 0.3) kind = 'kick';
    if (!kind) continue;
    if ((kind === 'hat' || kind === 'snare') && eh / tot > 0.55) {
      const tail = winSum(eHigh, f + 10, f + 40) / (winSum(eHigh, f, f + 10) + 1e-12);
      if (tail > 1.6 && strength > 0.6) kind = 'crash';
    }
    const vel = Math.min(1.0, Math.max(0.3, 0.45 + 0.55 * strength));
    notes.push(note(t, t + 0.08, 0, vel, null, kind, kind));
  }
  return notes;
}
