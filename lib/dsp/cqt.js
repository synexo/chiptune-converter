// Constant-Q transform and CQT chroma following librosa's multi-rate
// algorithm (librosa.cqt / librosa.feature.chroma_cqt).  The per-octave
// downsampling uses a long linear-phase low-pass filter in place of soxr.

import { RealFFT, FFT } from './fft.js';
import { hann } from './spectral.js';
import { firwinLowpass } from './resample.js';

const C1 = 32.70319566257483;

let halfband = null;

/** Halve the sample rate (librosa.resample(y, 2, 1, res_type='soxr_hq', scale=True)). */
export function decimate2(y) {
  if (!halfband) halfband = firwinLowpass(2 * 96 + 1, 0.48, 9.0);
  const h = halfband, K = (h.length - 1) / 2;
  const n = Math.ceil(y.length / 2);
  const out = new Float64Array(n);
  const s = Math.SQRT2; // scale=True: divide by sqrt(ratio)
  for (let k = 0; k < n; k++) {
    const c = 2 * k;
    let acc = 0;
    const lo = Math.max(-K, c - (y.length - 1)), hi = Math.min(K, c);
    for (let j = lo; j <= hi; j++) acc += h[j + K] * y[c - j];
    out[k] = acc * s;
  }
  return out;
}

function relativeBandwidth(freqs) {
  const n = freqs.length;
  const logf = freqs.map(Math.log2);
  const bpo = new Float64Array(n);
  bpo[0] = 1 / (logf[1] - logf[0]);
  bpo[n - 1] = 1 / (logf[n - 1] - logf[n - 2]);
  for (let i = 1; i < n - 1; i++) bpo[i] = 2 / (logf[i + 1] - logf[i - 1]);
  return Array.from(bpo, (b) => (2 ** (2 / b) - 1) / (2 ** (2 / b) + 1));
}

const basisCache = new Map();

/** FFT-domain filter bank for one octave (librosa __vqt_filter_fft). Sparse rows. */
function octaveBasis(sr, freqs, alpha, filterScale = 1, sparsity = 0.01) {
  const key = [sr, freqs[0], freqs.length].join(',');
  if (basisCache.has(key)) return basisCache.get(key);
  const lengths = freqs.map((f, i) => ((filterScale / alpha[i]) * sr) / f);
  let maxLen = Math.max(...lengths);
  const nFft = 2 ** Math.ceil(Math.log2(maxLen));
  const rows = [];
  const fft = FFT.get(nFft);
  for (let i = 0; i < freqs.length; i++) {
    const ilen = lengths[i];
    const start = Math.floor(-ilen / 2), stop = Math.floor(ilen / 2);
    const len = stop - start; // np.arange(-ilen//2, ilen//2)
    const nMin = Math.floor(len), w = hann(nMin);
    const re = new Float64Array(nFft), im = new Float64Array(nFft);
    let l1 = 0;
    const sigRe = new Float64Array(len), sigIm = new Float64Array(len);
    for (let k = 0; k < len; k++) {
      const ph = ((start + k) * 2 * Math.PI * freqs[i]) / sr;
      const wk = k < nMin ? w[k] : 0;
      sigRe[k] = Math.cos(ph) * wk;
      sigIm[k] = Math.sin(ph) * wk;
      l1 += Math.hypot(sigRe[k], sigIm[k]);
    }
    // pad_center into nFft, normalise (L1), scale by length / n_fft
    const off = Math.floor((nFft - len) / 2);
    const g = ilen / nFft / l1;
    for (let k = 0; k < len; k++) { re[off + k] = sigRe[k] * g; im[off + k] = sigIm[k] * g; }
    fft.transform(re, im);
    const nb = nFft / 2 + 1;
    // sparsify: drop the smallest magnitudes that add up to `sparsity` of the row's L1 norm
    const mags = new Float64Array(nb);
    let norm = 0;
    for (let k = 0; k < nb; k++) { mags[k] = Math.hypot(re[k], im[k]); norm += mags[k]; }
    const sorted = Float64Array.from(mags).sort();
    let cum = 0, idx = 0;
    for (; idx < nb; idx++) { cum += sorted[idx] / norm; if (!(cum < sparsity)) break; }
    const thresh = sorted[Math.min(idx, nb - 1)];
    const ks = [], vr = [], vi = [];
    for (let k = 0; k < nb; k++) if (mags[k] >= thresh) { ks.push(k); vr.push(re[k]); vi.push(im[k]); }
    rows.push({ k: Int32Array.from(ks), re: Float64Array.from(vr), im: Float64Array.from(vi) });
  }
  const res = { rows, nFft };
  basisCache.set(key, res);
  return res;
}

/**
 * librosa.cqt(y, sr, hop_length, fmin=C1, n_bins, bins_per_octave, tuning) magnitudes.
 * Returns {data (frame-major), nFrames, nBins}.
 */
export function cqtMagnitude(y, { sr = 22050, hop = 512, nBins = 84, binsPerOctave = 12, tuning = 0, fmin = C1 } = {}) {
  fmin = fmin * 2 ** (tuning / binsPerOctave);
  const freqs = Array.from({ length: nBins }, (_, i) => fmin * 2 ** (i / binsPerOctave));
  const alpha = relativeBandwidth(freqs);
  const nOct = Math.ceil(nBins / binsPerOctave);
  const nFilt = Math.min(binsPerOctave, nBins);
  let myY = y, mySr = sr, myHop = hop;
  const resp = [];
  for (let o = 0; o < nOct; o++) {
    const hi = nBins - nFilt * o, lo = Math.max(0, nBins - nFilt * (o + 1));
    const fo = freqs.slice(lo, hi), ao = alpha.slice(lo, hi);
    const { rows, nFft } = octaveBasis(mySr, fo, ao);
    const gain = Math.sqrt(sr / mySr);
    // STFT with a rectangular window, centred, zero padded
    const p = nFft >> 1;
    const nFrames = 1 + Math.floor((myY.length + 2 * p - nFft) / myHop);
    const fft = RealFFT.get(nFft);
    const frame = new Float64Array(nFft);
    const nb = nFft / 2 + 1;
    const re = new Float64Array(nb), im = new Float64Array(nb);
    const out = new Float64Array(nFrames * fo.length);
    for (let t = 0; t < nFrames; t++) {
      const s0 = t * myHop - p;
      for (let i = 0; i < nFft; i++) {
        const j = s0 + i;
        frame[i] = j >= 0 && j < myY.length ? myY[j] : 0;
      }
      fft.forward(frame, re, im);
      for (let r = 0; r < rows.length; r++) {
        const row = rows[r];
        let ar = 0, ai = 0;
        for (let q = 0; q < row.k.length; q++) {
          const k = row.k[q];
          ar += row.re[q] * re[k] - row.im[q] * im[k];
          ai += row.re[q] * im[k] + row.im[q] * re[k];
        }
        out[t * fo.length + r] = Math.hypot(ar, ai) * gain;
      }
    }
    resp.push({ out, nFrames, lo, hi });
    if (o < nOct - 1) {
      const fMaxNext = freqs[lo - 1];
      if (myHop % 2 === 0 && fMaxNext <= mySr / 5) {
        myHop /= 2;
        mySr /= 2;
        myY = decimate2(myY);
      }
    }
  }
  const nFrames = Math.min(...resp.map((r) => r.nFrames));
  const data = new Float64Array(nFrames * nBins);
  const lengths = freqs.map((f, i) => sr / alpha[i] / f);
  for (const { out, lo, hi } of resp) {
    const w = hi - lo;
    for (let t = 0; t < nFrames; t++)
      for (let b = 0; b < w; b++) data[t * nBins + lo + b] = out[t * w + b] / Math.sqrt(lengths[lo + b]);
  }
  return { data, nFrames, nBins };
}

/**
 * librosa.feature.chroma_cqt(y, sr, hop_length, tuning, n_chroma=12, bins_per_octave)
 * Returns {data (frame-major, 12 per frame), nFrames}.
 */
export function chromaCqt(y, { sr = 22050, hop = 512, tuning = 0, binsPerOctave = 36, nOctaves = 7 } = {}) {
  const C = cqtMagnitude(y, { sr, hop, nBins: nOctaves * binsPerOctave, binsPerOctave, tuning });
  const nMerge = binsPerOctave / 12;
  // cq_to_chroma: bin b -> chroma ((b + floor(nMerge/2)) // nMerge) % 12, rolled so C1 is pitch class 0
  const map = new Int32Array(C.nBins);
  for (let b = 0; b < C.nBins; b++) map[b] = Math.floor(((b + Math.floor(nMerge / 2)) % binsPerOctave) / nMerge) % 12;
  const out = new Float64Array(C.nFrames * 12);
  for (let t = 0; t < C.nFrames; t++) {
    let mx = 0;
    for (let b = 0; b < C.nBins; b++) out[t * 12 + map[b]] += C.data[t * C.nBins + b];
    for (let c = 0; c < 12; c++) mx = Math.max(mx, Math.abs(out[t * 12 + c]));
    if (mx >= 1.1754944e-38) for (let c = 0; c < 12; c++) out[t * 12 + c] /= mx;
  }
  return { data: out, nFrames: C.nFrames };
}
