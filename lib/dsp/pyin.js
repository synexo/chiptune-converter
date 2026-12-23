// Probabilistic YIN pitch tracking, a port of librosa.pyin.

import { RealFFT, nextPow2 } from './fft.js';

const TINY32 = 1.17549435e-38;
const TINY64 = 2.2250738585072014e-308;

function binom(n, k) {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return r;
}

/** Regularised incomplete beta I_x(a, b) for integer a, b (scipy.stats.beta.cdf). */
function betaCdfInt(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const n = a + b - 1;
  let s = 0;
  for (let j = a; j <= n; j++) s += binom(n, j) * x ** j * (1 - x) ** (n - j);
  return s;
}

/** Window of librosa/scipy 'triangle' (symmetric, fftbins=False). */
function triang(M) {
  const w = new Float64Array(M);
  const n = Array.from({ length: Math.floor((M + 1) / 2) }, (_, i) => i + 1);
  let half;
  if (M % 2 === 0) half = n.map((k) => (2 * k - 1) / M);
  else half = n.map((k) => (2 * k) / (M + 1));
  for (let i = 0; i < half.length; i++) w[i] = half[i];
  const mirror = M % 2 === 0 ? half.slice().reverse() : half.slice(0, -1).reverse();
  for (let i = 0; i < mirror.length; i++) w[half.length + i] = mirror[i];
  return w;
}

/** librosa.sequence.transition_local(n, width, 'triangle', wrap=False) as sparse rows. */
function transitionLocal(n, width) {
  const win = triang(width);
  const rows = [];
  for (let i = 0; i < n; i++) {
    // pad_center(window, n) then roll by n//2 + i + 1
    const row = new Float64Array(n);
    const lpad = Math.floor((n - width) / 2);
    const shift = Math.floor(n / 2) + i + 1;
    for (let k = 0; k < width; k++) row[(lpad + k + shift) % n] = win[k];
    for (let k = Math.min(n, i + Math.floor(width / 2) + 1); k < n; k++) row[k] = 0;
    for (let k = 0; k < Math.max(0, i - Math.floor(width / 2)); k++) row[k] = 0;
    let s = 0;
    for (let k = 0; k < n; k++) s += row[k];
    for (let k = 0; k < n; k++) row[k] /= s;
    rows.push(row);
  }
  return rows;
}

/**
 * librosa.pyin(y, fmin, fmax, sr, frame_length, hop_length, ...).
 * Returns { f0 (NaN when unvoiced), voiced (Uint8Array), voicedProb }.
 */
export function pyin(y, {
  fmin, fmax, sr = 22050, frameLength = 2048, hop = null, nThresholds = 100,
  betaA = 2, betaB = 18, boltzmann = 2, resolution = 0.1, maxTransitionRate = 35.92,
  switchProb = 0.01, noTroughProb = 0.01, transitionMinProb = 1e-4,
} = {}) {
  hop = hop ?? frameLength / 4;
  const pad = frameLength >> 1;
  const yp = new Float64Array(y.length + 2 * pad);
  yp.set(y, pad);
  const nFrames = 1 + Math.floor((yp.length - frameLength) / hop);
  const minP = Math.floor(sr / fmax);
  const maxP = Math.min(Math.ceil(sr / fmin), frameLength - 1);
  const nPer = maxP - minP + 1;

  const thresholds = Array.from({ length: nThresholds + 1 }, (_, i) => i / nThresholds);
  const cdf = thresholds.map((x) => betaCdfInt(x, betaA, betaB));
  const betaProbs = new Float64Array(nThresholds);
  for (let i = 0; i < nThresholds; i++) betaProbs[i] = cdf[i + 1] - cdf[i];
  const prefixBeta = new Float64Array(nThresholds + 1);
  for (let i = 0; i < nThresholds; i++) prefixBeta[i + 1] = prefixBeta[i] + betaProbs[i];

  const nbps = Math.ceil(1.0 / resolution);
  const nBins = Math.floor(12 * nbps * Math.log2(fmax / fmin)) + 1;
  const lam = boltzmann;

  const N = nextPow2(2 * frameLength - 1);
  const fft = RealFFT.get(N);
  const buf = new Float64Array(N);
  const re = new Float64Array(N / 2 + 1), im = new Float64Array(N / 2 + 1);
  const ac = new Float64Array(N);
  const yinRaw = new Float64Array(maxP + 1);
  const yf = new Float64Array(nPer);

  // Per-frame sparse observations: voiced bins and their probabilities
  const obsBins = [], obsVals = [], voicedProb = new Float64Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const o = t * hop;
    buf.fill(0);
    for (let i = 0; i < frameLength; i++) buf[i] = yp[o + i];
    fft.forward(buf, re, im);
    for (let k = 0; k < re.length; k++) { re[k] = re[k] * re[k] + im[k] * im[k]; im[k] = 0; }
    fft.inverse(re, im, ac);
    // cumulative energy
    let cs = 0;
    const csArr = new Float64Array(maxP + 1);
    for (let i = 0; i <= maxP; i++) { cs += yp[o + i] * yp[o + i]; csArr[i] = cs; }
    yinRaw[0] = 0;
    for (let k = 1; k <= maxP; k++) yinRaw[k] = 2 * (ac[0] - ac[k]) - (k - 1 === 0 ? 0 : csArr[k - 1]);
    let cum = 0;
    for (let k = 1; k <= maxP; k++) {
      cum += yinRaw[k];
      if (k >= minP) yf[k - minP] = yinRaw[k] / (cum / k + TINY32);
    }
    // troughs
    const troughs = [];
    if (yf[0] < yf[1]) troughs.push(0);
    for (let i = 1; i < nPer - 1; i++) if (yf[i] < yf[i - 1] && yf[i] <= yf[i + 1]) troughs.push(i);
    if (nPer >= 2 && yf[nPer - 1] < yf[nPer - 2]) troughs.push(nPer - 1);
    const bins = [], vals = [];
    let vp = 0;
    if (troughs.length) {
      const nT = troughs.length;
      const probs = new Float64Array(nT);
      // for each threshold j, the troughs below it ranked by position
      for (let j = 0; j < nThresholds; j++) {
        const th = thresholds[j + 1];
        let count = 0;
        for (let q = 0; q < nT; q++) if (yf[troughs[q]] < th) count++;
        if (!count) continue;
        const norm = (1 - Math.exp(-lam)) / (1 - Math.exp(-lam * count));
        let pos = 0;
        for (let q = 0; q < nT; q++) {
          if (yf[troughs[q]] < th) {
            probs[q] += norm * Math.exp(-lam * pos) * betaProbs[j];
            pos++;
          }
        }
      }
      let gmin = 0;
      for (let q = 1; q < nT; q++) if (yf[troughs[q]] < yf[troughs[gmin]]) gmin = q;
      let below = 0;
      for (let j = 0; j < nThresholds; j++) if (!(yf[troughs[gmin]] < thresholds[j + 1])) below++;
      probs[gmin] += noTroughProb * prefixBeta[below];
      // parabolic interpolation and binning (later writes win, as in NumPy)
      const binMap = new Map();
      for (let q = 0; q < nT; q++) {
        if (probs[q] === 0) continue;
        const p = troughs[q];
        const pc = Math.min(Math.max(p, 1), nPer - 2);
        const vc = yf[pc], vplus = yf[pc + 1], vminus = yf[pc - 1];
        const a = vplus + vminus - 2 * vc, b = 0.5 * (vplus - vminus);
        const interior = p > 0 && p < nPer - 1;
        const shift = interior && Math.abs(b) < Math.abs(a) ? -b / a : 0;
        const f0c = sr / (minP + p + shift);
        let bi = Math.round(12 * nbps * Math.log2(f0c / fmin));
        // np.round is half-to-even
        const raw = 12 * nbps * Math.log2(f0c / fmin);
        if (Math.abs(raw % 1) === 0.5) bi = 2 * Math.round(raw / 2);
        bi = Math.min(Math.max(bi, 0), nBins);
        binMap.set(bi, probs[q]);
      }
      for (const [b, v] of binMap) {
        bins.push(b); vals.push(v);
        if (b < nBins) vp += v;
      }
    }
    vp = Math.min(1, Math.max(0, vp));
    voicedProb[t] = vp;
    obsBins.push(Int32Array.from(bins));
    obsVals.push(Float64Array.from(vals));
  }

  // HMM: voiced pitch bins [0, nBins) and unvoiced copies [nBins, 2 nBins)
  const maxSemi = Math.round((maxTransitionRate * 12 * hop) / sr);
  const width = maxSemi * nbps + 1;
  const local = transitionLocal(nBins, width);
  const stay = 1 - switchProb;
  const S = 2 * nBins;
  const thr = Math.log(transitionMinProb + TINY64);
  // predecessors of state j: from the local band in both halves
  const preds = [], plogs = [];
  for (let j = 0; j < S; j++) {
    const jb = j % nBins, jv = j < nBins;
    const ks = [], ls = [];
    for (let k = 0; k < S; k++) {
      const kb = k % nBins, kv = k < nBins;
      const w = local[kb][jb] * (kv === jv ? stay : switchProb);
      const l = Math.log(w + TINY64);
      if (l >= thr) { ks.push(k); ls.push(l); }
    }
    preds.push(Int32Array.from(ks));
    plogs.push(Float64Array.from(ls));
  }
  const logInit = Math.log(1 / S + TINY64);
  let value = new Float64Array(S), next = new Float64Array(S);
  const ptr = new Uint16Array(nFrames * S);
  const lp = new Float64Array(S);
  const fillLogProb = (t) => {
    const unv = Math.log((1 - voicedProb[t]) / nBins + TINY64);
    const zero = Math.log(TINY64);
    for (let j = 0; j < nBins; j++) lp[j] = zero;
    for (let j = nBins; j < S; j++) lp[j] = unv;
    const b = obsBins[t], v = obsVals[t];
    for (let q = 0; q < b.length; q++) if (b[q] < nBins) lp[b[q]] = Math.log(v[q] + TINY64);
  };
  fillLogProb(0);
  for (let j = 0; j < S; j++) value[j] = lp[j] + logInit;
  for (let t = 1; t < nFrames; t++) {
    fillLogProb(t);
    const base = t * S;
    for (let j = 0; j < S; j++) {
      const ks = preds[j], ls = plogs[j];
      let best = -Infinity, arg = 0;
      for (let q = 0; q < ks.length; q++) {
        const c = value[ks[q]] + ls[q];
        if (c > best) { best = c; arg = ks[q]; }
      }
      ptr[base + j] = arg;
      next[j] = lp[j] + best;
    }
    [value, next] = [next, value];
  }
  const states = new Int32Array(nFrames);
  let bi = 0, bv = -Infinity;
  for (let j = 0; j < S; j++) if (value[j] > bv) { bv = value[j]; bi = j; }
  states[nFrames - 1] = bi;
  for (let t = nFrames - 2; t >= 0; t--) states[t] = ptr[(t + 1) * S + states[t + 1]];

  const f0 = new Float64Array(nFrames), voiced = new Uint8Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const s = states[t];
    voiced[t] = s < nBins ? 1 : 0;
    f0[t] = voiced[t] ? fmin * 2 ** ((s % nBins) / (12 * nbps)) : NaN;
  }
  return { f0, voiced, voicedProb };
}
