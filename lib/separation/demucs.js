// Demucs v4 (htdemucs, MIT, by Meta AI) source separation with ONNX Runtime.
// The network runs as ONNX (exported by tools/export_demucs_onnx.py); the
// STFT/iSTFT around it and the overlap-add of 7.8 s segments follow
// demucs.apply.apply_model and HTDemucs._spec/_ispec exactly.

import { RealFFT } from '../dsp/fft.js';
import { hann } from '../dsp/spectral.js';
import { getSession, runSession, ort } from '../models/runtime.js';

export const DEMUCS_MODEL = 'htdemucs.onnx';
export const SOURCES = ['drums', 'bass', 'other', 'vocals'];
const SEG = 343980; // int(7.8 s * 44100)
const NFFT = 4096, HL = 1024, BINS = 2048, LE = Math.ceil(SEG / HL); // 336 frames

function reflectPad(x, left, right) {
  const n = x.length, out = new Float64Array(n + left + right);
  for (let i = 0; i < out.length; i++) {
    let j = i - left;
    if (j < 0) j = -j;
    if (j >= n) j = 2 * (n - 1) - j;
    out[i] = x[j];
  }
  return out;
}

/** HTDemucs._spec for one channel: complex spectrogram [BINS x LE] (bin-major, like torch). */
function spec(x) {
  const pad = (HL / 2) * 3;
  const xp = reflectPad(x, pad, pad + LE * HL - x.length);
  const xc = reflectPad(xp, NFFT / 2, NFFT / 2); // torch.stft centre=True, reflect
  const w = hann(NFFT), fft = RealFFT.get(NFFT);
  const frame = new Float64Array(NFFT);
  const re = new Float64Array(NFFT / 2 + 1), im = new Float64Array(NFFT / 2 + 1);
  const outRe = new Float32Array(BINS * LE), outIm = new Float32Array(BINS * LE);
  const norm = 1 / Math.sqrt(NFFT);
  for (let f = 0; f < LE; f++) {
    const o = (f + 2) * HL;
    for (let i = 0; i < NFFT; i++) frame[i] = xc[o + i] * w[i];
    fft.forward(frame, re, im);
    for (let b = 0; b < BINS; b++) {
      outRe[b * LE + f] = re[b] * norm;
      outIm[b * LE + f] = im[b] * norm;
    }
  }
  return [outRe, outIm];
}

/** HTDemucs._ispec for one channel: [BINS x LE] complex -> SEG samples. */
function ispec(zr, zi, frameOffset = 0) {
  const pad = (HL / 2) * 3;
  const le = HL * LE + 2 * pad;
  const nFrames = LE + 4;
  const w = hann(NFFT), fft = RealFFT.get(NFFT);
  const total = NFFT + HL * (nFrames - 1);
  const y = new Float64Array(total), env = new Float64Array(total);
  const re = new Float64Array(NFFT / 2 + 1), im = new Float64Array(NFFT / 2 + 1);
  const frame = new Float64Array(NFFT);
  const scale = Math.sqrt(NFFT);
  for (let f = 0; f < nFrames; f++) {
    const src = f - 2;
    re.fill(0); im.fill(0);
    if (src >= 0 && src < LE) for (let b = 0; b < BINS; b++) { re[b] = zr[frameOffset + b * LE + src] * scale; im[b] = zi[frameOffset + b * LE + src] * scale; }
    im[0] = 0;
    fft.inverse(re, im, frame);
    const o = f * HL;
    for (let i = 0; i < NFFT; i++) { y[o + i] += frame[i] * w[i]; env[o + i] += w[i] * w[i]; }
  }
  const out = new Float64Array(SEG);
  const start = NFFT / 2 + pad;
  for (let i = 0; i < SEG; i++) {
    const j = start + i;
    out[i] = env[j] > 1e-11 ? y[j] / env[j] : 0;
  }
  void le;
  return out;
}

/** Run the network on one padded segment. seg: [L, R] Float64Array of SEG samples. Returns 4 sources x [L, R]. */
async function runSegment(seg) {
  const Tensor = ort().Tensor;
  const mix = new Float32Array(2 * SEG);
  mix.set(seg[0], 0); mix.set(seg[1], SEG);
  const mag = new Float32Array(4 * BINS * LE);
  for (let c = 0; c < 2; c++) {
    const [r, i] = spec(seg[c]);
    mag.set(r, (2 * c) * BINS * LE);
    mag.set(i, (2 * c + 1) * BINS * LE);
  }
  const res = await runSession(DEMUCS_MODEL, { mix: new Tensor('float32', mix, [1, 2, SEG]), spec: new Tensor('float32', mag, [1, 4, BINS, LE]) });
  const t = res.time.data, fr = res.freq.data;
  const plane = BINS * LE;
  const out = [];
  for (let s = 0; s < 4; s++) {
    const st = [];
    for (let c = 0; c < 2; c++) {
      const base = (s * 4 + 2 * c) * plane;
      const xf = ispec(fr.subarray(base, base + plane), fr.subarray(base + plane, base + 2 * plane));
      const y = new Float64Array(SEG);
      const tb = (s * 2 + c) * SEG;
      for (let i = 0; i < SEG; i++) y[i] = t[tb + i] + xf[i];
      st.push(y);
    }
    out.push(st);
  }
  return out;
}

/**
 * Separate a stereo 44.1 kHz mix into {drums, bass, other, vocals} ([L, R] Float32Arrays).
 * overlap 0.25 with triangular cross-fades, like demucs.apply.apply_model(split=True, shifts=0).
 */
export async function separateDemucs(mixSt, { onProgress = null, overlap = 0.25 } = {}) {
  await getSession(DEMUCS_MODEL); // load the model before the first segment
  const length = mixSt[0].length;
  // normalise by the mono reference (separation.py)
  let sum = 0;
  for (let i = 0; i < length; i++) sum += (mixSt[0][i] + mixSt[1][i]) / 2;
  const mean = sum / length;
  let ss = 0;
  for (let i = 0; i < length; i++) ss += ((mixSt[0][i] + mixSt[1][i]) / 2 - mean) ** 2;
  const std = Math.sqrt(ss / Math.max(1, length - 1)) + 1e-8;
  const wav = mixSt.map((ch) => Float64Array.from(ch, (v) => (v - mean) / std));

  const stride = Math.trunc((1 - overlap) * SEG);
  const weight = new Float64Array(SEG);
  const half = Math.floor(SEG / 2);
  for (let i = 0; i < half; i++) weight[i] = i + 1;
  for (let i = half; i < SEG; i++) weight[i] = SEG - i;
  let wmax = 0;
  for (const v of weight) wmax = Math.max(wmax, v);
  for (let i = 0; i < SEG; i++) weight[i] /= wmax;
  const out = SOURCES.map(() => [new Float64Array(length), new Float64Array(length)]);
  const sumW = new Float64Array(length);
  const offsets = [];
  for (let o = 0; o < length; o += stride) offsets.push(o);
  for (let k = 0; k < offsets.length; k++) {
    const offset = offsets[k];
    const chunkLen = Math.min(SEG, length - offset);
    // TensorChunk(mix, offset, SEG).padded(SEG): centred zero padding around the chunk
    const delta = SEG - chunkLen;
    const start = offset - Math.floor(delta / 2);
    const seg = [new Float64Array(SEG), new Float64Array(SEG)];
    for (let i = 0; i < SEG; i++) {
      const j = start + i;
      if (j >= 0 && j < length && j >= offset - Math.floor(delta / 2) && j < offset + chunkLen + (delta - Math.floor(delta / 2))) {
        seg[0][i] = wav[0][j]; seg[1][i] = wav[1][j];
      }
    }
    const res = await runSegment(seg);
    // centre_trim back to chunkLen
    const trim = Math.floor((SEG - chunkLen) / 2);
    for (let s = 0; s < 4; s++) for (let c = 0; c < 2; c++) {
      const y = res[s][c], o = out[s][c];
      for (let i = 0; i < chunkLen; i++) o[offset + i] += weight[i] * y[trim + i];
    }
    for (let i = 0; i < chunkLen; i++) sumW[offset + i] += weight[i];
    if (onProgress) onProgress((k + 1) / offsets.length);
  }
  const stems = {};
  SOURCES.forEach((name, s) => {
    stems[name] = out[s].map((o) => {
      const r = new Float32Array(length);
      for (let i = 0; i < length; i++) r[i] = (o[i] / sumW[i]) * std + mean;
      return r;
    });
  });
  return stems;
}
