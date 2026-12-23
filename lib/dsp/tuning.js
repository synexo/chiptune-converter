// librosa.estimate_tuning via piptrack (parabolic peak interpolation).

import { stft, fftFrequencies } from './spectral.js';
import { median } from './util.js';

export function estimateTuning(y, { sr = 22050, nFft = 2048, binsPerOctave = 12, resolution = 0.01, fmin = 150, fmax = 4000, threshold = 0.1 } = {}) {
  const S = stft(y, nFft, nFft / 4).magnitude();
  const { data, nFrames, nBins } = S;
  const fr = fftFrequencies(sr, nFft);
  fmax = Math.min(fmax, sr / 2);
  const pitches = [], mags = [];
  for (let t = 0; t < nFrames; t++) {
    const o = t * nBins;
    let mx = 0;
    for (let k = 0; k < nBins; k++) if (data[o + k] > mx) mx = data[o + k];
    const ref = threshold * mx;
    for (let k = 1; k < nBins - 1; k++) {
      if (!(fmin <= fr[k] && fr[k] < fmax)) continue;
      const c = data[o + k];
      if (!(c > data[o + k - 1] && c >= data[o + k + 1])) continue;
      if (!(c > ref)) continue;
      const vp = data[o + k + 1], vm = data[o + k - 1];
      const a = vp + vm - 2 * c, b = 0.5 * (vp - vm);
      const shift = Math.abs(b) < Math.abs(a) ? -b / a : 0;
      pitches.push(((k + shift) * sr) / nFft);
      mags.push(c + 0.5 * b * shift);
    }
  }
  const pos = [];
  for (let i = 0; i < pitches.length; i++) if (pitches[i] > 0) pos.push(i);
  if (!pos.length) return 0;
  const thr = median(pos.map((i) => mags[i]));
  const nEdges = Math.ceil(1 / resolution) + 1;
  const counts = new Int32Array(nEdges - 1);
  const step = 1 / (nEdges - 1);
  for (const i of pos) {
    if (!(mags[i] >= thr)) continue;
    let r = (binsPerOctave * Math.log2(pitches[i] / 27.5)) % 1;
    if (r < 0) r += 1;
    if (r >= 0.5) r -= 1;
    let b = Math.floor((r + 0.5) / step);
    if (b >= counts.length) b = counts.length - 1;
    if (b >= 0) counts[b]++;
  }
  let best = 0;
  for (let i = 1; i < counts.length; i++) if (counts[i] > counts[best]) best = i;
  return -0.5 + best * step;
}
