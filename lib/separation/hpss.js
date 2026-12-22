// Rough, model-free fallback separation (separation.py _hpss): harmonic part
// -> 'other' (+ low-passed 'bass'), percussive part -> 'drums', no vocals.

import { stft, istft, Spectrogram } from '../dsp/spectral.js';
import { butterLowpassSos, sosfiltfilt } from '../dsp/filters.js';
import { toMono } from '../audio/buffer.js';

const TINY32 = 1.17549435e-38;

/** scipy.ndimage.median_filter 1-D, mode='reflect', on a strided view. */
function medianLine(src, out, start, stride, n, size) {
  const h = Math.floor(size / 2);
  const w = new Float64Array(size);
  const at = (j) => {
    if (j < 0) j = -j - 1;
    if (j >= n) j = 2 * n - j - 1;
    return src[start + j * stride];
  };
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < size; k++) w[k] = at(i + k - h);
    w.sort();
    out[start + i * stride] = w[h];
  }
}

export function hpss(mixSt, { kernel = 31, marginH = 1.0, marginP = 2.0, power = 2.0 } = {}) {
  const mono = toMono(mixSt);
  const D = stft(mono, 2048, 512);
  const { nFrames, nBins } = D;
  const S = D.magnitude().data;
  const H = new Float64Array(S.length), P = new Float64Array(S.length);
  for (let f = 0; f < nBins; f++) medianLine(S, H, f, nBins, nFrames, kernel); // along time
  for (let t = 0; t < nFrames; t++) medianLine(S, P, t * nBins, 1, nBins, kernel); // along frequency
  const Dh = new Spectrogram(nFrames, nBins), Dp = new Spectrogram(nFrames, nBins);
  const soft = (x, ref) => {
    const z = Math.max(x, ref);
    if (z < TINY32) return 0;
    const m = (x / z) ** power, r = (ref / z) ** power;
    return m / (m + r);
  };
  for (let i = 0; i < S.length; i++) {
    const mh = soft(H[i], P[i] * marginH), mp = soft(P[i], H[i] * marginP);
    Dh.re[i] = D.re[i] * mh; Dh.im[i] = D.im[i] * mh;
    Dp.re[i] = D.re[i] * mp; Dp.im[i] = D.im[i] * mp;
  }
  const harm = istft(Dh, 512, mono.length), perc = istft(Dp, 512, mono.length);
  const bass = sosfiltfilt(butterLowpassSos(4, 180 / (44100 / 2)), harm);
  const st = (x) => { const a = Float32Array.from(x); return [a, Float32Array.from(a)]; };
  const other = harm.map((v, i) => v - bass[i]);
  return { drums: st(perc), bass: st(bass), other: st(other), vocals: st(new Float64Array(mono.length)) };
}
