// Song analysis: tuning, tempo and beat grid, downbeats, key and chords.
// Ported from analysis.py; the librosa functions it relies on live in lib/dsp.

import { onsetStrength } from './dsp/onset.js';
import { beatTrack, tempoPerFrame } from './dsp/beat.js';
import { chromaCqt } from './dsp/cqt.js';
import { estimateTuning as tuningDsp } from './dsp/tuning.js';
import { viterbi, transitionLoop } from './dsp/sequence.js';
import { median, mean, rms, roundHalfEven } from './dsp/util.js';
import { SR, addStereo, mono22 } from './audio/buffer.js';

export const SR_A = 22050;
export const HOP = 512;

const MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

export const CHORD_QUALITIES = {
  maj: [0, 4, 7],
  min: [0, 3, 7],
  7: [0, 4, 7, 10],
  min7: [0, 3, 7, 10],
  maj7: [0, 4, 7, 11],
  dim: [0, 3, 6],
  sus4: [0, 5, 7],
};
// object key order: JS puts integer-like keys first, so keep an explicit order
export const QUALITY_ORDER = ['maj', 'min', '7', 'min7', 'maj7', 'dim', 'sus4'];
export const POWER = [0, 7];
export const PITCH_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];

export function estimateTuning(harm22) {
  const x = harm22.subarray(0, SR_A * 120);
  if (rms(x) < 1e-4) return 0.0;
  return tuningDsp(x, { sr: SR_A, binsPerOctave: 36 });
}

function foldTempo(bpm, lo = 60.0, hi = 190.0) {
  while (bpm < lo) bpm *= 2;
  while (bpm > hi) bpm /= 2;
  return bpm;
}

function chooseTempo(env) {
  const tg = tempoPerFrame(env, { sr: SR_A, hop: HOP, startBpm: 110, stdBpm: 1.0 });
  const base = median(tg);
  let best = foldTempo(base), bestScore = -1e9;
  const m = mean(env) + 1e-9;
  for (const f of [1.0, 2.0, 0.5, 1.5, 2 / 3, 4 / 3, 3 / 4]) {
    const c = base * f;
    if (!(c >= 55.0 && c <= 210.0)) continue;
    const b = beatTrack(env, { sr: SR_A, hop: HOP, bpm: c, tightness: 300, trim: true });
    if (b.length < 4) continue;
    const on = mean(b.map((i) => env[i])) / m;
    const halfIdx = [];
    for (let i = 0; i + 1 < b.length; i++) halfIdx.push(Math.min(Math.max(Math.floor((b[i] + b[i + 1]) / 2), 0), env.length - 1));
    const half = mean(halfIdx.map((i) => env[i])) / m;
    const d = [];
    for (let i = 1; i < b.length; i++) d.push(b[i] - b[i - 1]);
    const real = 60.0 / ((median(d) * HOP) / SR_A);
    const prior = Math.exp(-0.5 * (Math.log2(real / 115.0) / 0.7) ** 2);
    const score = (on - 0.5 * half) * prior;
    if (score > bestScore) { best = real; bestScore = score; }
  }
  return best;
}

function regularize(beats) {
  if (beats.length < 4) return beats;
  const d = [];
  for (let i = 1; i < beats.length; i++) d.push(beats[i] - beats[i - 1]);
  const period = median(d);
  const out = [beats[0]];
  for (const b of beats.slice(1)) {
    const gap = b - out[out.length - 1];
    if (gap < 0.55 * period) continue;
    const n = roundHalfEven(gap / period);
    if (n >= 2) for (let k = 1; k < n; k++) out.push(out[out.length - 1] + gap / n);
    out.push(b);
  }
  return out.sort((a, b) => a - b);
}

function extend(beats, duration) {
  let period = 0.5;
  if (beats.length > 2) {
    const tail = beats.slice(-8), d = [];
    for (let i = 1; i < tail.length; i++) d.push(tail[i] - tail[i - 1]);
    period = median(d);
  }
  const head = [];
  for (let t = beats[0] - period; t > -period * 0.5; t -= period) head.push(t);
  const tail = [];
  for (let t = beats[beats.length - 1] + period; t < duration + period; t += period) tail.push(t);
  return [...head.reverse(), ...beats, ...tail];
}

export function beatGrid(mix22, drums22, duration, tempoHint = null) {
  const envMix = onsetStrength({ y: mix22, sr: SR_A, hop: HOP });
  let env = envMix;
  if (drums22) {
    const dr = rms(drums22), mr = rms(mix22) + 1e-9;
    if (dr / mr > 0.15) {
      const envD = onsetStrength({ y: drums22, sr: SR_A, hop: HOP });
      const n = Math.min(envD.length, envMix.length);
      let mxD = 0, mxM = 0;
      for (let i = 0; i < n; i++) { mxD = Math.max(mxD, envD[i]); mxM = Math.max(mxM, envMix[i]); }
      env = new Float64Array(n);
      for (let i = 0; i < n; i++) env[i] = (0.65 * envD[i]) / (mxD + 1e-9) + (0.35 * envMix[i]) / (mxM + 1e-9);
    }
  }
  let bpm = tempoHint ? Number(tempoHint) : chooseTempo(env);
  let beats = beatTrack(env, { sr: SR_A, hop: HOP, bpm, tightness: 300, trim: false }).map((f) => (f * HOP) / SR_A);
  if (beats.length < 4) {
    const period = 60.0 / bpm;
    beats = [];
    for (let t = 0; t < duration + period; t += period) beats.push(t);
  } else {
    const d = [];
    for (let i = 1; i < beats.length; i++) d.push(beats[i] - beats[i - 1]);
    bpm = 60.0 / median(d);
    beats = regularize(beats);
  }
  beats = refinePhase(beats, drums22 && rms(drums22) / (rms(mix22) + 1e-9) > 0.15 ? drums22 : mix22);
  return { bpm, beats: extend(beats, duration) };
}

/** The onset envelope (hop 512) peaks a frame or so after an attack, and the beat tracker
 *  inherits that lag (about 30 ms on the ground-truth songs). Shift the whole grid to where
 *  a finer onset envelope (512-sample window, hop 128: about 6 ms) is strongest on the beats, within -60..+30 ms. */
function refinePhase(beats, y22) {
  const hop = 128;
  const env = onsetStrength({ y: y22, sr: SR_A, hop, nFft: 512 });
  const fps = SR_A / hop;
  let best = 0, bestV = -Infinity, base = 0;
  for (let k = -10; k <= 5; k++) {
    const s = (k * hop) / SR_A;
    let v = 0;
    for (const b of beats) {
      const i = Math.round((b + s) * fps);
      if (i < 1 || i + 1 >= env.length) continue;
      v += Math.max(env[i - 1], env[i], env[i + 1]);
    }
    if (k === 0) base = v;
    if (v > bestV) { bestV = v; best = s; }
  }
  return bestV > base * 1.02 ? beats.map((b) => b + best) : beats;
}

/** Beat-synchronous chroma: array of columns (one per beat interval), each 12 values. */
export function beatSyncChroma(y22, beats, tuning) {
  const C = chromaCqt(y22, { sr: SR_A, hop: HOP, tuning, binsPerOctave: 36 });
  const n = C.nFrames;
  const fr = beats.map((t) => Math.min(Math.max(Math.floor((t * SR_A) / HOP), 0), n));
  // One column per interval of [0, ...beats, end], always beats.length + 1 of them, so that
  // column i belongs to the time span edges[i]..edges[i+1] that callers use. (librosa's
  // util.sync drops repeated frame indices; with a first beat at or before 0 s that shifted
  // every column, and so every chord, one beat early.) An empty interval takes the
  // nearest frame's values.
  const edges = [0, ...fr, n];
  const cols = [];
  for (let i = 0; i + 1 < edges.length; i++) {
    const a = edges[i], b = Math.max(edges[i + 1], a);
    const col = new Float64Array(12);
    for (let c = 0; c < 12; c++) {
      if (b > a) {
        const v = [];
        for (let t = a; t < b; t++) v.push(C.data[t * 12 + c]);
        col[c] = median(v);
      } else col[c] = n ? C.data[Math.min(a, n - 1) * 12 + c] : 0;
    }
    cols.push(col);
  }
  return cols;
}

function corrcoef(a, b) {
  const ma = mean(a), mb = mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return sab / Math.sqrt(saa * sbb);
}

export function estimateKey(chroma) {
  const prof = new Float64Array(12);
  for (const col of chroma) for (let c = 0; c < 12; c++) prof[c] += col[c];
  let tot = 0;
  for (const v of prof) tot += v;
  if (tot <= 0) return [0, 'major', 0.0];
  let best = [-2.0, 0, 'major'];
  for (let tonic = 0; tonic < 12; tonic++) {
    for (const [mode, p] of [['major', MAJOR], ['minor', MINOR]]) {
      const rolled = Array.from({ length: 12 }, (_, i) => p[(i - tonic + 12) % 12]);
      const r = corrcoef(prof, rolled);
      if (r > best[0]) best = [r, tonic, mode];
    }
  }
  return [best[1], best[2], best[0]];
}

function chordTemplates() {
  const labels = [], T = [];
  for (let root = 0; root < 12; root++) {
    for (const q of QUALITY_ORDER) {
      const v = new Float64Array(12);
      CHORD_QUALITIES[q].forEach((i, k) => { v[(root + i) % 12] = k < 3 ? 1.0 : 0.6; });
      v[root] += 0.4;
      let nrm = 0;
      for (const x of v) nrm += x * x;
      nrm = Math.sqrt(nrm);
      labels.push([root, q]);
      T.push(v.map((x) => x / nrm));
    }
  }
  return { labels, T };
}

export function estimateChords(chromaBeats, bassChromaBeats, keyTonic, keyMode, { selfProb = 0.7, sharpness = 25.0, keyBonus = 0.04, bassWeight = 0.5 } = {}) {
  const { labels, T } = chordTemplates();
  const nB = chromaBeats.length;
  const X = chromaBeats.map((col, i) => {
    const x = Float64Array.from(col);
    if (bassChromaBeats) for (let c = 0; c < 12; c++) x[c] += bassWeight * bassChromaBeats[i][c];
    return x;
  });
  const energy = X.map((x) => x.reduce((a, b) => a + b, 0));
  const scale = keyMode === 'major' ? [0, 2, 4, 5, 7, 9, 11] : [0, 2, 3, 5, 7, 8, 10, 11];
  const inKey = new Set(scale.map((s) => (keyTonic + s) % 12));
  const prior = labels.map(([r, q]) => (CHORD_QUALITIES[q].slice(0, 3).every((i) => inKey.has((r + i) % 12)) ? keyBonus : 0.0));
  const complexity = labels.map(([, q]) => (q === 'maj' || q === 'min' ? 0.0 : -0.06));
  const pos = energy.filter((e) => e > 0);
  const silentThr = pos.length ? 0.05 * median(pos) : 1;
  const nStates = labels.length + 1;
  const prob = [];
  for (let b = 0; b < nB; b++) {
    const x = X[b];
    let nrm = 0;
    for (const v of x) nrm += v * v;
    nrm = Math.sqrt(nrm) + 1e-9;
    const row = new Float64Array(nStates);
    for (let s = 0; s < labels.length; s++) {
      let sim = 0;
      for (let c = 0; c < 12; c++) sim += T[s][c] * (x[c] / nrm);
      row[s] = sim + prior[s] + complexity[s];
    }
    row[labels.length] = energy[b] < silentThr ? 2.0 : 0.55;
    let tot = 0;
    for (let s = 0; s < nStates; s++) { row[s] = Math.exp(row[s] * sharpness); tot += row[s]; }
    for (let s = 0; s < nStates; s++) row[s] /= tot;
    prob.push(row);
  }
  const path = viterbi(prob, transitionLoop(nStates, selfProb));
  return Array.from(path, (s) => (s === labels.length ? null : labels[s]));
}

function markPowerChords(segs, chroma, edges) {
  return segs.map(([s, e, root, q]) => {
    if (root === null || (q !== 'maj' && q !== 'min')) return [s, e, root, q];
    const cols = [];
    for (let i = 0; i < chroma.length; i++) if (i + 1 < edges.length && edges[i] >= s - 1e-6 && edges[i + 1] <= e + 1e-6) cols.push(i);
    if (!cols.length) return [s, e, root, q];
    const c = new Float64Array(12);
    for (const i of cols) for (let k = 0; k < 12; k++) c[k] += chroma[i][k] / cols.length;
    const third = Math.max(c[(root + 3) % 12], c[(root + 4) % 12]);
    const ref = Math.max(c[root], c[(root + 7) % 12]);
    return [s, e, root, third < 0.22 * ref ? 'power' : q];
  });
}

export function estimateDownbeats(beats, stems, chordSeq, meter = 4) {
  let src = stems.bass || stems.mix;
  if (!src) return beats.filter((_, i) => i % meter === 0);
  const lo = mono22(addStereo(src, stems.drums, 0.5));
  const env = onsetStrength({ y: lo, sr: SR_A, hop: HOP, fmax: 200, nMels: 32 });
  const strength = beats.map((t) => env[Math.min(Math.max(Math.floor((t * SR_A) / HOP), 0), env.length - 1)]);
  let mx = 0;
  for (const v of strength) mx = Math.max(mx, v);
  const change = new Float64Array(beats.length);
  for (let i = 1; i < Math.min(chordSeq.length, beats.length); i++) {
    const a = chordSeq[i], b = chordSeq[i - 1];
    if (!(a === b || (a && b && a[0] === b[0] && a[1] === b[1]))) change[i] = 1.0;
  }
  const st = strength.map((v, i) => v / (mx + 1e-9) + 0.8 * change[i]);
  let k = 0, bestS = -Infinity;
  for (let ph = 0; ph < meter; ph++) {
    const v = st.filter((_, i) => i % meter === ph);
    const s = mean(v);
    if (s > bestS) { bestS = s; k = ph; }
  }
  return beats.filter((_, i) => i >= k && (i - k) % meter === 0);
}

/** mix and stems: [L, R] Float32Array pairs at 44.1 kHz. */
export function analyze(mix, stems, tempoHint = null) {
  const duration = mix[0].length / SR;
  const mix22 = mono22(mix);
  const drums22 = stems.drums ? mono22(stems.drums) : null;
  let harm = mix;
  if (stems.other) harm = addStereo(addStereo(stems.other, stems.bass), stems.vocals);
  const harm22 = mono22(harm);
  const tuning = estimateTuning(harm22);
  const { bpm, beats } = beatGrid(mix22, drums22, duration, tempoHint);
  const acc = stems.other || mix;
  const acc22 = stems.bass ? mono22(addStereo(acc, stems.bass, 0.5)) : mono22(acc);
  const chromaAcc = beatSyncChroma(acc22, beats, tuning);
  const chromaAll = beatSyncChroma(harm22, beats, tuning);
  const [tonic, mode] = estimateKey(chromaAll);
  const bassChroma = stems.bass ? beatSyncChroma(mono22(stems.bass), beats, tuning) : null;
  const chordSeq = estimateChords(chromaAcc, bassChroma, tonic, mode);

  const segs = [];
  const edges = [0.0, ...beats, duration];
  const same = (a, b) => a[0] === b[0] && a[1] === b[1];
  for (let i = 0; i < chordSeq.length; i++) {
    if (i + 1 >= edges.length) break;
    const s = edges[i], e = edges[i + 1];
    const ch = chordSeq[i];
    const lab = ch ? [ch[0], ch[1]] : [null, null];
    if (segs.length && same(segs[segs.length - 1].slice(2), lab)) segs[segs.length - 1][1] = e;
    else segs.push([s, e, ...lab]);
  }
  const chords = markPowerChords(segs, chromaAcc, edges);
  const downbeats = estimateDownbeats(beats, stems, chordSeq);
  return { duration, tempo: bpm, beats, downbeats, key_tonic: tonic, key_mode: mode, tuning, chords, beatChroma: chromaAll };
}
