// Spectrograms the way librosa computes them: STFT (centred, zero padded,
// periodic Hann window), mel filter banks (Slaney), dB conversion.
// Spectrogram layout everywhere: frame-major, S[t * nBins + f].

import { RealFFT } from './fft.js';

const windows = new Map();

/** scipy.signal.get_window('hann', n, fftbins=True) */
export function hann(n) {
  let w = windows.get(n);
  if (!w) {
    w = new Float64Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
    windows.set(n, w);
  }
  return w;
}

/** Symmetric Hann (np.hanning). */
export function hanning(n) {
  const w = new Float64Array(n);
  if (n === 1) { w[0] = 1; return w; }
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  return w;
}

export class Spectrogram {
  constructor(nFrames, nBins, complex = true) {
    this.nFrames = nFrames;
    this.nBins = nBins;
    this.re = new Float64Array(nFrames * nBins);
    this.im = complex ? new Float64Array(nFrames * nBins) : null;
  }

  /** |S| ** power as a new real spectrogram ({data, nFrames, nBins}). */
  magnitude(power = 1) {
    const out = new Float64Array(this.re.length);
    for (let i = 0; i < out.length; i++) {
      const m = Math.hypot(this.re[i], this.im[i]);
      out[i] = power === 1 ? m : power === 2 ? m * m : m ** power;
    }
    return { data: out, nFrames: this.nFrames, nBins: this.nBins };
  }
}

/**
 * librosa.stft(y, n_fft, hop_length, center=True, pad_mode) -> Spectrogram
 */
export function stft(y, nFft = 2048, hop = 512, { center = true, padMode = 'constant', window = null } = {}) {
  let x = y;
  if (center) {
    const p = nFft >> 1;
    x = new Float64Array(y.length + 2 * p);
    x.set(y, p);
    if (padMode === 'reflect') {
      for (let i = 1; i <= p; i++) {
        x[p - i] = y[Math.min(i, y.length - 1)];
        x[p + y.length - 1 + i] = y[Math.max(0, y.length - 1 - i)];
      }
    }
  }
  const nFrames = x.length >= nFft ? 1 + Math.floor((x.length - nFft) / hop) : 0;
  const nBins = nFft / 2 + 1;
  const S = new Spectrogram(nFrames, nBins);
  const w = window || hann(nFft);
  const fft = RealFFT.get(nFft);
  const frame = new Float64Array(nFft);
  const re = new Float64Array(nBins), im = new Float64Array(nBins);
  for (let t = 0; t < nFrames; t++) {
    const o = t * hop;
    for (let i = 0; i < nFft; i++) frame[i] = x[o + i] * w[i];
    fft.forward(frame, re, im);
    S.re.set(re, t * nBins);
    S.im.set(im, t * nBins);
  }
  return S;
}

/**
 * librosa.istft(S, hop_length, length) with the default Hann window and
 * window-sum normalisation (centre=True).
 */
export function istft(S, hop = 512, length = null) {
  const nFft = 2 * (S.nBins - 1);
  const w = hann(nFft);
  const nFrames = S.nFrames;
  const expected = nFft + hop * (nFrames - 1);
  const y = new Float64Array(expected);
  const wss = new Float64Array(expected);
  const fft = RealFFT.get(nFft);
  const frame = new Float64Array(nFft);
  const re = new Float64Array(S.nBins), im = new Float64Array(S.nBins);
  for (let t = 0; t < nFrames; t++) {
    for (let f = 0; f < S.nBins; f++) {
      re[f] = S.re[t * S.nBins + f];
      im[f] = S.im[t * S.nBins + f];
    }
    im[0] = 0; im[S.nBins - 1] = 0;
    fft.inverse(re, im, frame);
    const o = t * hop;
    for (let i = 0; i < nFft; i++) {
      y[o + i] += frame[i] * w[i];
      wss[o + i] += w[i] * w[i];
    }
  }
  const tiny = 1.1754944e-38;
  for (let i = 0; i < expected; i++) if (wss[i] > tiny) y[i] /= wss[i];
  const start = nFft >> 1;
  const n = length ?? expected - nFft;
  const out = new Float64Array(n);
  for (let i = 0; i < n && start + i < expected; i++) out[i] = y[start + i];
  return out;
}

export function fftFrequencies(sr, nFft) {
  const n = nFft / 2 + 1;
  const f = new Float64Array(n);
  for (let i = 0; i < n; i++) f[i] = (i * sr) / nFft;
  return f;
}

// Slaney mel scale (librosa htk=False)
const F_SP = 200.0 / 3;
const MIN_LOG_HZ = 1000.0;
const MIN_LOG_MEL = MIN_LOG_HZ / F_SP;
const LOGSTEP = Math.log(6.4) / 27.0;

export function hzToMel(f) {
  return f >= MIN_LOG_HZ ? MIN_LOG_MEL + Math.log(f / MIN_LOG_HZ) / LOGSTEP : f / F_SP;
}

export function melToHz(m) {
  return m >= MIN_LOG_MEL ? MIN_LOG_HZ * Math.exp(LOGSTEP * (m - MIN_LOG_MEL)) : F_SP * m;
}

const melCache = new Map();

/** librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, norm='slaney') -> rows of weights. */
export function melFilters(sr, nFft, nMels = 128, fmin = 0, fmax = null) {
  fmax = fmax ?? sr / 2;
  const key = [sr, nFft, nMels, fmin, fmax].join(',');
  if (melCache.has(key)) return melCache.get(key);
  const nBins = nFft / 2 + 1;
  const fftf = fftFrequencies(sr, nFft);
  const minMel = hzToMel(fmin), maxMel = hzToMel(fmax);
  const melf = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) melf[i] = melToHz(minMel + ((maxMel - minMel) * i) / (nMels + 1));
  const weights = [];
  for (let m = 0; m < nMels; m++) {
    const w = new Float64Array(nBins);
    const fd0 = melf[m + 1] - melf[m], fd1 = melf[m + 2] - melf[m + 1];
    const enorm = 2.0 / (melf[m + 2] - melf[m]);
    let lo = nBins, hi = 0;
    for (let k = 0; k < nBins; k++) {
      const lower = -(melf[m] - fftf[k]) / fd0;
      const upper = (melf[m + 2] - fftf[k]) / fd1;
      const v = Math.max(0, Math.min(lower, upper)) * enorm;
      w[k] = v;
      if (v > 0) { if (k < lo) lo = k; hi = k + 1; }
    }
    weights.push({ w, lo, hi });
  }
  melCache.set(key, weights);
  return weights;
}

/** Mel power spectrogram from a power spectrogram ({data,nFrames,nBins}). */
export function melFromPower(P, sr, nFft, nMels = 128, fmin = 0, fmax = null) {
  const F = melFilters(sr, nFft, nMels, fmin, fmax);
  const out = new Float64Array(P.nFrames * nMels);
  for (let t = 0; t < P.nFrames; t++) {
    const o = t * P.nBins;
    for (let m = 0; m < nMels; m++) {
      const { w, lo, hi } = F[m];
      let s = 0;
      for (let k = lo; k < hi; k++) s += w[k] * P.data[o + k];
      out[t * nMels + m] = s;
    }
  }
  return { data: out, nFrames: P.nFrames, nBins: nMels };
}

/** librosa.feature.melspectrogram(y, sr, n_fft, hop_length) (power 2). */
export function melspectrogram(y, sr, nFft = 2048, hop = 512, nMels = 128, fmin = 0, fmax = null) {
  const P = stft(y, nFft, hop).magnitude(2);
  return melFromPower(P, sr, nFft, nMels, fmin, fmax);
}

/** librosa.power_to_db(S, ref=1, amin=1e-10, top_db). In place on S.data. */
export function powerToDb(S, { ref = 1.0, amin = 1e-10, topDb = 80.0 } = {}) {
  const d = S.data;
  const refDb = 10 * Math.log10(Math.max(amin, ref));
  let mx = -Infinity;
  for (let i = 0; i < d.length; i++) {
    d[i] = 10 * Math.log10(Math.max(amin, d[i])) - refDb;
    if (d[i] > mx) mx = d[i];
  }
  if (topDb !== null) {
    const floor = mx - topDb;
    for (let i = 0; i < d.length; i++) if (d[i] < floor) d[i] = floor;
  }
  return S;
}

/** librosa.amplitude_to_db(S, ref=np.max) in place. */
export function amplitudeToDbRefMax(S, { amin = 1e-5, topDb = 80.0 } = {}) {
  const d = S.data;
  let mx = 0;
  for (let i = 0; i < d.length; i++) if (Math.abs(d[i]) > mx) mx = Math.abs(d[i]);
  for (let i = 0; i < d.length; i++) d[i] = d[i] * d[i];
  return powerToDb(S, { ref: mx * mx, amin: amin * amin, topDb });
}

/** Keep only bins [lo, hi) of a real spectrogram. */
export function selectBins(S, lo, hi) {
  const nb = hi - lo;
  const out = new Float64Array(S.nFrames * nb);
  for (let t = 0; t < S.nFrames; t++)
    for (let k = 0; k < nb; k++) out[t * nb + k] = S.data[t * S.nBins + lo + k];
  return { data: out, nFrames: S.nFrames, nBins: nb };
}

/** librosa.feature.rms(y, frame_length, hop_length, center=True) (constant pad). */
export function rmsFrames(y, frameLength = 2048, hop = 512) {
  const p = frameLength >> 1;
  const n = y.length + 2 * p;
  const nFrames = 1 + Math.floor((n - frameLength) / hop);
  const out = new Float64Array(nFrames);
  // prefix sums of squares on the padded signal
  const cs = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const j = i - p;
    const v = j >= 0 && j < y.length ? y[j] : 0;
    cs[i + 1] = cs[i] + v * v;
  }
  for (let t = 0; t < nFrames; t++) {
    const a = t * hop;
    out[t] = Math.sqrt(Math.max(0, cs[a + frameLength] - cs[a]) / frameLength);
  }
  return out;
}
