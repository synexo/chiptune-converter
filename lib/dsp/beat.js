// Tempo estimation and dynamic-programming beat tracking (librosa.beat /
// librosa.feature.tempo), ported to match librosa's results.

import { RealFFT, nextPow2 } from './fft.js';
import { hann, hanning } from './spectral.js';
import { roundHalfEven, std, median } from './util.js';

const TINY32 = 1.17549435e-38;

function convolveSame(x, w) {
  // np.convolve(x, w, mode='same') for odd-length w no longer than x
  const n = x.length, K = w.length, h = (K - 1) >> 1;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const kLo = Math.max(0, i + h - (n - 1)), kHi = Math.min(K - 1, i + h);
    for (let k = kLo; k <= kHi; k++) s += w[k] * x[i + h - k];
    out[i] = s;
  }
  return out;
}

function convolveSameAny(x, w) {
  // np.convolve(a, v, 'same'): full convolution, centred slice of len max(M,N)
  const n = x.length, m = w.length;
  const full = new Float64Array(n + m - 1);
  for (let i = 0; i < n; i++) for (let k = 0; k < m; k++) full[i + k] += x[i] * w[k];
  const L = Math.max(n, m);
  const start = Math.floor((n + m - 1 - L) / 2);
  return full.subarray(start, start + L);
}

function localmaxMask(x) {
  const n = x.length, m = new Uint8Array(n);
  for (let i = 1; i < n - 1; i++) m[i] = x[i] > x[i - 1] && x[i] >= x[i + 1] ? 1 : 0;
  if (n >= 2) m[n - 1] = x[n - 1] > x[n - 2] ? 1 : 0;
  return m;
}

/**
 * librosa.beat.beat_track(onset_envelope, sr, hop_length, bpm, tightness, trim)
 * Returns beat frame indices.
 */
export function beatTrack(env, { sr = 22050, hop = 512, bpm, tightness = 100, trim = true } = {}) {
  let any = false;
  for (const v of env) if (v) { any = true; break; }
  if (!any) return [];
  const frameRate = sr / hop;
  const fpb = roundHalfEven((frameRate * 60.0) / bpm);
  const sd = std(env, 1);
  const norm = new Float64Array(env.length);
  for (let i = 0; i < env.length; i++) norm[i] = env[i] / (sd + TINY32);
  const win = new Float64Array(2 * fpb + 1);
  for (let k = -fpb; k <= fpb; k++) win[k + fpb] = Math.exp(-0.5 * ((k * 32.0) / fpb) ** 2);
  const local = convolveSame(norm, win);

  // dynamic programme
  const n = local.length;
  const backlink = new Int32Array(n);
  const cum = new Float64Array(n);
  let lmax = -Infinity;
  for (const v of local) if (v > lmax) lmax = v;
  const thresh = 0.01 * lmax;
  let first = true;
  backlink[0] = -1;
  cum[0] = local[0];
  const logFpb = Math.log(fpb);
  const t32 = Math.fround(tightness);
  for (let i = 0; i < n; i++) {
    let best = -Infinity, loc = -1;
    const hi = i - roundHalfEven(fpb / 2), lo = Math.trunc(i - 2 * fpb - 1);
    for (let l = hi; l > lo; l--) {
      if (l < 0) break;
      const s = cum[l] - t32 * (Math.log(i - l) - logFpb) ** 2;
      if (s > best) { best = s; loc = l; }
    }
    cum[i] = loc >= 0 ? local[i] + best : local[i];
    if (first && local[i] < thresh) backlink[i] = -1;
    else { backlink[i] = loc; first = false; }
  }

  // last beat
  const mask = localmaxMask(cum);
  const vals = [];
  for (let i = 0; i < n; i++) if (mask[i]) vals.push(cum[i]);
  const thr = 0.5 * (vals.length ? median(vals) : 0);
  let tail = n - 1;
  for (let k = n - 1; k >= 0; k--) if (mask[k] && cum[k] >= thr) { tail = k; break; }

  const beats = new Uint8Array(n);
  for (let k = tail; k >= 0; k = backlink[k]) beats[k] = 1;

  // trim (librosa's loop walks the frames from each end)
  const bIdx = [];
  for (let i = 0; i < n; i++) if (beats[i]) bIdx.push(i);
  let threshold = 0;
  if (trim) {
    const smooth = convolveSameAny(bIdx.map((i) => local[i]), hanning(5));
    let s = 0;
    for (const v of smooth) s += v * v;
    threshold = 0.5 * Math.sqrt(s / smooth.length);
  }
  let k = 0;
  while (k < n && local[k] <= threshold) { beats[k] = 0; k++; }
  k = n - 1;
  while (k >= 0 && local[k] <= threshold) { beats[k] = 0; k--; }
  const out = [];
  for (let i = 0; i < n; i++) if (beats[i]) out.push(i);
  return out;
}

/**
 * librosa.feature.tempo(onset_envelope, aggregate=None) -> per-frame BPM.
 */
export function tempoPerFrame(env, { sr = 22050, hop = 512, startBpm = 120, stdBpm = 1.0, acSize = 8.0, maxTempo = 320 } = {}) {
  const win = Math.floor((acSize * sr) / hop);
  const n = env.length;
  const half = Math.floor(win / 2);
  const padded = new Float64Array(n + 2 * half);
  for (let i = 0; i < half; i++) {
    padded[i] = (env[0] * i) / half; // linspace(0, edge, w, endpoint=False)
    padded[n + 2 * half - 1 - i] = (env[n - 1] * i) / half;
  }
  padded.set(env, half);
  const w = hann(win);
  const bpms = new Float64Array(win);
  bpms[0] = Infinity;
  for (let l = 1; l < win; l++) bpms[l] = (60.0 * sr) / (hop * l);
  const logprior = new Float64Array(win);
  for (let l = 0; l < win; l++) logprior[l] = -0.5 * ((Math.log2(bpms[l]) - Math.log2(startBpm)) / stdBpm) ** 2;
  let maxIdx = 0;
  for (let l = 0; l < win; l++) if (bpms[l] < maxTempo) { maxIdx = l; break; }
  for (let l = 0; l < maxIdx; l++) logprior[l] = -Infinity;

  const N = nextPow2(2 * win - 1);
  const fft = RealFFT.get(N);
  const frame = new Float64Array(N);
  const re = new Float64Array(N / 2 + 1), im = new Float64Array(N / 2 + 1);
  const ac = new Float64Array(N);
  const out = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    frame.fill(0);
    for (let i = 0; i < win; i++) frame[i] = padded[t + i] * w[i];
    fft.forward(frame, re, im);
    for (let k = 0; k < re.length; k++) { re[k] = re[k] * re[k] + im[k] * im[k]; im[k] = 0; }
    fft.inverse(re, im, ac);
    let mx = 0;
    for (let l = 0; l < win; l++) if (Math.abs(ac[l]) > mx) mx = Math.abs(ac[l]);
    const scale = mx < TINY32 ? 1 : mx;
    let best = -Infinity, bi = 0;
    for (let l = 0; l < win; l++) {
      const v = Math.log1p((1e6 * ac[l]) / scale) + logprior[l];
      if (v > best) { best = v; bi = l; }
    }
    out[t] = bpms[bi];
  }
  return out;
}
