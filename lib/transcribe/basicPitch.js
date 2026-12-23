// Portions of this file are adapted from Spotify's Basic Pitch
// (https://github.com/spotify/basic-pitch), Copyright 2022 Spotify AB,
// licensed under the Apache License, Version 2.0. See THIRD_PARTY_NOTICES.md.
// The model file models/basic_pitch_nmp.onnx is Basic Pitch's ICASSP 2022
// model, also Apache-2.0.
//
// Polyphonic note transcription: the ONNX model plus the upstream decoding.

import { getSession, runSession, ort } from '../models/runtime.js';
import { findPeaks, roundHalfEven } from '../dsp/util.js';

const FFT_HOP = 256;
const SR = 22050;
const FPS = Math.floor(SR / FFT_HOP); // 86
const N_SAMPLES = SR * 2 - FFT_HOP; // 43844
const ANNOT_FRAMES = FPS * 2;
export const MIDI_OFFSET = 21;
const MAX_FREQ_IDX = 87;
const N_OVERLAP = 30;
const NP = 88;

/** Run the network on mono 22.05 kHz audio. Returns {note, onset, n} (frame-major, 88 per frame). */
export async function runModel(audio, { batch = 8, onProgress = null } = {}) {
  await getSession('basic_pitch_nmp.onnx');
  const overlapLen = N_OVERLAP * FFT_HOP;
  const hop = N_SAMPLES - overlapLen;
  const xLen = overlapLen / 2 + audio.length;
  const starts = [];
  for (let i = 0; i < xLen; i += hop) starts.push(i);
  const nOut = Math.floor(audio.length * (FPS / SR));
  const half = N_OVERLAP / 2;
  const per = 172 - 2 * half;
  const note = new Float32Array(nOut * NP), onset = new Float32Array(nOut * NP);
  const Tensor = ort().Tensor;
  for (let b = 0; b < starts.length; b += batch) {
    const ws = starts.slice(b, b + batch);
    const input = new Float32Array(ws.length * N_SAMPLES);
    ws.forEach((s, k) => {
      for (let j = 0; j < N_SAMPLES; j++) {
        const xi = s + j - overlapLen / 2;
        input[k * N_SAMPLES + j] = xi >= 0 && xi < audio.length ? audio[xi] : 0;
      }
    });
    const res = await runSession('basic_pitch_nmp.onnx', { 'serving_default_input_2:0': new Tensor('float32', input, [ws.length, N_SAMPLES, 1]) });
    const nt = res['StatefulPartitionedCall:1'].data, on = res['StatefulPartitionedCall:2'].data;
    ws.forEach((_, k) => {
      const w = b + k;
      for (let f = 0; f < per; f++) {
        const outF = w * per + f;
        if (outF >= nOut) break;
        const src = (k * 172 + half + f) * NP;
        note.set(nt.subarray(src, src + NP), outF * NP);
        onset.set(on.subarray(src, src + NP), outF * NP);
      }
    });
    if (onProgress) onProgress(Math.min(1, (b + ws.length) / starts.length));
  }
  return { note, onset, n: nOut };
}

export function modelFramesToTime(nFrames) {
  const off = (FFT_HOP / SR) * (ANNOT_FRAMES - N_SAMPLES / FFT_HOP) + 0.0018;
  const t = new Float64Array(nFrames);
  for (let i = 0; i < nFrames; i++) t[i] = (i * FFT_HOP) / SR - off * Math.floor(i / ANNOT_FRAMES);
  return t;
}

/** Decode model output into [[start, end, midi, amplitude]] (upstream algorithm). */
export function notesFromOutput(out, { onsetThresh = 0.5, frameThresh = 0.3, minNoteLen = 11, minMidi = null, maxMidi = null, inferOnsets = true, melodiaTrick = true, energyTol = 11 } = {}) {
  const n = out.n;
  const frames = Float64Array.from(out.note), onsets = Float64Array.from(out.onset);
  if (maxMidi !== null) { const i = maxMidi - MIDI_OFFSET; for (let t = 0; t < n; t++) for (let f = Math.max(0, i); f < NP; f++) { onsets[t * NP + f] = 0; frames[t * NP + f] = 0; } }
  if (minMidi !== null) { const i = Math.max(0, minMidi - MIDI_OFFSET); for (let t = 0; t < n; t++) for (let f = 0; f < Math.min(i, NP); f++) { onsets[t * NP + f] = 0; frames[t * NP + f] = 0; } }
  let ons = onsets;
  if (inferOnsets) {
    // frame differences (min over lags 1..2), scaled to the onset maximum
    const fd = new Float64Array(n * NP);
    let fdMax = 0, onMax = 0;
    for (let i = 0; i < onsets.length; i++) onMax = Math.max(onMax, onsets[i]);
    for (let t = 0; t < n; t++) for (let f = 0; f < NP; f++) {
      const v = frames[t * NP + f];
      const d1 = v - (t >= 1 ? frames[(t - 1) * NP + f] : 0);
      const d2 = v - (t >= 2 ? frames[(t - 2) * NP + f] : 0);
      let d = Math.min(d1, d2);
      if (d < 0 || t < 2) d = 0;
      fd[t * NP + f] = d;
      if (d > fdMax) fdMax = d;
    }
    ons = new Float64Array(n * NP);
    for (let i = 0; i < ons.length; i++) {
      const s = fdMax > 0 ? (onMax * fd[i]) / fdMax : fd[i];
      ons[i] = Math.max(onsets[i], s);
    }
  }
  // peaks along time (argrelmax, strict both sides)
  const cand = [];
  for (let t = 1; t < n - 1; t++) for (let f = 0; f < NP; f++) {
    const v = ons[t * NP + f];
    if (v > ons[(t - 1) * NP + f] && v > ons[(t + 1) * NP + f] && v >= onsetThresh) cand.push([t, f]);
  }
  cand.reverse();
  const remaining = Float64Array.from(frames);
  const events = [];
  const meanFrames = (a, b, f) => { let s = 0; for (let t = a; t < b; t++) s += frames[t * NP + f]; return s / (b - a); };
  for (const [start, fi] of cand) {
    if (start >= n - 1) continue;
    let i = start + 1, k = 0;
    while (i < n - 1 && k < energyTol) { k = remaining[i * NP + fi] < frameThresh ? k + 1 : 0; i++; }
    i -= k;
    if (i - start <= minNoteLen) continue;
    for (let t = start; t < i; t++) {
      remaining[t * NP + fi] = 0;
      if (fi < MAX_FREQ_IDX) remaining[t * NP + fi + 1] = 0;
      if (fi > 0) remaining[t * NP + fi - 1] = 0;
    }
    events.push([start, i, fi + MIDI_OFFSET, meanFrames(start, i, fi)]);
  }
  if (melodiaTrick) {
    for (;;) {
      let mx = -Infinity, arg = -1;
      for (let q = 0; q < remaining.length; q++) if (remaining[q] > mx) { mx = remaining[q]; arg = q; }
      if (!(mx > frameThresh)) break;
      const mid = Math.floor(arg / NP), fi = arg % NP;
      remaining[arg] = 0;
      let i = mid + 1, k = 0;
      while (i < n - 1 && k < energyTol) {
        k = remaining[i * NP + fi] < frameThresh ? k + 1 : 0;
        for (let f = Math.max(0, fi - 1); f < Math.min(NP, fi + 2); f++) remaining[i * NP + f] = 0;
        i++;
      }
      const end = i - 1 - k;
      i = mid - 1; k = 0;
      while (i > 0 && k < energyTol) {
        k = remaining[i * NP + fi] < frameThresh ? k + 1 : 0;
        for (let f = Math.max(0, fi - 1); f < Math.min(NP, fi + 2); f++) remaining[i * NP + f] = 0;
        i--;
      }
      const begin = i + 1 + k;
      if (end - begin <= minNoteLen) continue;
      events.push([begin, end, fi + MIDI_OFFSET, meanFrames(begin, end, fi)]);
    }
  }
  const times = modelFramesToTime(n + 1);
  return events.map(([s, e, p, a]) => [times[s], times[Math.min(e, n)], p, a]);
}

/** One monophonic line from the activations (bass). */
export function monoDecode(out, minMidi, maxMidi, { prefer = 'strong', onsetThresh = 0.35, voiceThresh = 0.3, minFrames = 5, changeFrames = 6 } = {}) {
  const lo = minMidi - MIDI_OFFSET, hi = maxMidi - MIDI_OFFSET, K = hi - lo;
  const n = out.n;
  if (!n) return [];
  const S = (t, k) => out.note[t * NP + lo + k];
  const times = modelFramesToTime(n + 1);
  const voiced = new Uint8Array(n), dom = new Int32Array(n), onsetFn = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    let mx = -Infinity, am = 0, omx = -Infinity;
    for (let k = 0; k < K; k++) { const v = S(t, k); if (v > mx) { mx = v; am = k; } omx = Math.max(omx, out.onset[t * NP + lo + k]); }
    voiced[t] = mx > voiceThresh ? 1 : 0;
    onsetFn[t] = omx;
    let d;
    if (prefer === 'low') {
      d = -1;
      if (mx > 0) for (let k = 0; k < K; k++) if (S(t, k) >= 0.55 * mx) { d = k; break; }
    } else d = am;
    dom[t] = voiced[t] ? d : -1;
  }
  const peaks = findPeaks(onsetFn, { height: onsetThresh, distance: 3 });
  const bounds = new Set(peaks);
  let runP = null, runLen = 0, start = 0;
  for (let i = 0; i < n; i++) {
    const p = dom[i];
    if (p === runP) runLen++;
    else { runP = p; runLen = 1; start = i; }
    if (runLen === changeFrames && p >= 0) {
      const prev = dom[Math.max(0, start - 1)];
      if (prev >= 0 && Math.abs(prev - p) >= 1) {
        let near = false;
        for (const b of bounds) if (Math.abs(start - b) <= 3) { near = true; break; }
        if (!near) bounds.add(start);
      }
    }
  }
  const segs = [];
  let i = 0;
  while (i < n) {
    if (!voiced[i]) { i++; continue; }
    let j = i + 1;
    while (j < n && voiced[j] && !bounds.has(j)) j++;
    segs.push([i, j]);
    i = j;
  }
  const notes = [];
  for (const [a, b] of segs) {
    if (b - a < minFrames) continue;
    const prof = new Float64Array(K);
    for (let t = a; t < b; t++) for (let k = 0; k < K; k++) prof[k] += S(t, k);
    let pm = -Infinity, pa = 0;
    for (let k = 0; k < K; k++) { prof[k] /= b - a; if (prof[k] > pm) { pm = prof[k]; pa = k; } }
    let p = pa;
    if (prefer === 'low') for (let k = 0; k < K; k++) if (prof[k] >= 0.55 * pm) { p = k; break; }
    notes.push([times[a], times[b], p + minMidi, pm]);
  }
  const merged = [];
  const peakSet = new Set(peaks);
  for (const nt of notes) {
    const m = merged[merged.length - 1];
    if (m && m[2] === nt[2] && nt[0] - m[1] < 0.05) {
      const fi = roundHalfEven(nt[0] * FPS);
      let near = false;
      for (const pk of peakSet) if (Math.abs(fi - pk) <= 2) { near = true; break; }
      if (!near) { merged[merged.length - 1] = [m[0], nt[1], m[2], Math.max(m[3], nt[3])]; continue; }
    }
    merged.push(nt);
  }
  return merged;
}
