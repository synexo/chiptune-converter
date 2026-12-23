// Onset strength, peak picking and onset detection (librosa.onset).

import { melspectrogram, powerToDb } from './spectral.js';

/**
 * librosa.onset.onset_strength (flux mode, lag 1, max_size 1, aggregate mean,
 * centre=True). Pass either y (mono) or S (a real dB spectrogram).
 */
export function onsetStrength({ y = null, S = null, sr = 22050, nFft = 2048, hop = 512, fmax = null, nMels = 128, aggregate = 'mean' } = {}) {
  if (!S) {
    S = melspectrogram(y, sr, nFft, hop, nMels, 0, fmax ?? sr / 2);
    powerToDb(S, { topDb: 80 });
  }
  const { data, nFrames, nBins } = S;
  const lag = 1;
  const padWidth = lag + Math.floor(nFft / (2 * hop));
  const env = new Float64Array(nFrames);
  for (let t = lag; t < nFrames; t++) {
    const tt = t - lag + padWidth; // index after padding
    if (tt >= nFrames) break;
    const a = t * nBins, b = (t - lag) * nBins;
    if (aggregate === 'median') {
      const v = new Float64Array(nBins);
      for (let k = 0; k < nBins; k++) v[k] = Math.max(0, data[a + k] - data[b + k]);
      v.sort();
      env[tt] = nBins % 2 ? v[(nBins - 1) / 2] : 0.5 * (v[nBins / 2 - 1] + v[nBins / 2]);
      continue;
    }
    let s = 0;
    for (let k = 0; k < nBins; k++) {
      const d = data[a + k] - data[b + k];
      if (d > 0) s += d;
    }
    env[tt] = s / nBins;
  }
  return env;
}

/** librosa.util.peak_pick, greedy method. Returns frame indices. */
export function peakPick(x, preMax, postMax, preAvg, postAvg, delta, wait) {
  preMax = Math.ceil(preMax); postMax = Math.ceil(postMax);
  preAvg = Math.ceil(preAvg); postAvg = Math.ceil(postAvg); wait = Math.ceil(wait);
  const n = x.length;
  const peaks = [];
  if (n === 0) return peaks;
  const winMax = (a, b) => { let m = -Infinity; for (let i = a; i < b; i++) if (x[i] > m) m = x[i]; return m; };
  const winMean = (a, b) => { let s = 0; for (let i = a; i < b; i++) s += x[i]; return s / (b - a); };
  let p0 = x[0] >= winMax(0, Math.min(postMax, n));
  p0 = p0 && x[0] >= winMean(0, Math.min(postAvg, n)) + delta;
  let i;
  if (p0) { peaks.push(0); i = wait + 1; } else i = 1;
  while (i < n) {
    const maxn = winMax(Math.max(0, i - preMax), Math.min(i + postMax, n));
    if (x[i] !== maxn) { i++; continue; }
    const avgn = winMean(Math.max(0, i - preAvg), Math.min(i + postAvg, n));
    if (!(x[i] >= avgn + delta)) { i++; continue; }
    peaks.push(i);
    i += wait + 1;
  }
  return peaks;
}

/** librosa.onset.onset_detect(onset_envelope, ...). Returns frames (or seconds with units='time'). */
export function onsetDetect(env, { sr = 22050, hop = 512, delta = 0.07, wait = null, units = 'frames' } = {}) {
  const n = env.length;
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < n; i++) if (env[i] < mn) mn = env[i];
  const e = new Float64Array(n);
  for (let i = 0; i < n; i++) { e[i] = env[i] - mn; if (e[i] > mx) mx = e[i]; }
  const tiny = 2.2250738585072014e-308;
  let any = false;
  for (let i = 0; i < n; i++) { e[i] /= mx + tiny; if (e[i]) any = true; }
  if (!any) return [];
  const preMax = Math.floor((0.03 * sr) / hop);
  const postMax = 1;
  const preAvg = Math.floor((0.1 * sr) / hop);
  const postAvg = Math.floor((0.1 * sr) / hop) + 1;
  wait = wait ?? Math.floor((0.03 * sr) / hop);
  const peaks = peakPick(e, preMax, postMax, preAvg, postAvg, delta, wait);
  return units === 'time' ? peaks.map((f) => (f * hop) / sr) : peaks;
}
