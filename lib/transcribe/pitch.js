// Monophonic pitch tracking and note segmentation (vocals, bass, solo lines).

import { pyin } from '../dsp/pyin.js';
import { rmsFrames, stft, fftFrequencies, selectBins, amplitudeToDbRefMax } from '../dsp/spectral.js';
import { onsetStrength, onsetDetect } from '../dsp/onset.js';
import { medianFilterNearest, nanmedian, percentile, median, roundHalfEven } from '../dsp/util.js';
import { note } from '../arrange.js';

export const SR = 22050;
export const HOP = 256;
export const FPS = SR / HOP;

/** pYIN track: {times, midi (NaN unvoiced), prob, rmsDb}. */
export function track(y22, { fmin, fmax, frameLength = 2048 }) {
  const { f0, voicedProb } = pyin(y22, { fmin, fmax, sr: SR, frameLength, hop: HOP, maxTransitionRate: 36.0, switchProb: 0.02, noTroughProb: 0.01 });
  const r = rmsFrames(y22, frameLength, HOP);
  const n = Math.min(f0.length, r.length);
  const times = new Float64Array(n), midi = new Float64Array(n), prob = new Float64Array(n), rmsDb = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    times[i] = i / FPS;
    midi[i] = Number.isNaN(f0[i]) ? NaN : 12 * (Math.log2(f0[i]) - Math.log2(440.0)) + 69;
    prob[i] = voicedProb[i];
    rmsDb[i] = 20 * Math.log10(r[i] + 1e-9);
  }
  return { times, midi, prob, rmsDb };
}

export function stemOnsets(y22, delta = 0.07) {
  const env = onsetStrength({ y: y22, sr: SR, hop: HOP });
  return onsetDetect(env, { sr: SR, hop: HOP, delta, wait: 3, units: 'time' });
}

function keyRound(m, inKey) {
  const lo = Math.floor(m), hi = lo + 1, frac = m - lo;
  if (inKey && frac > 0.3 && frac < 0.7) {
    const a = inKey.has(((lo % 12) + 12) % 12), b = inKey.has(((hi % 12) + 12) % 12);
    if (a && !b) return lo;
    if (b && !a) return hi;
  }
  return roundHalfEven(m);
}

/** Frame-wise pitch track -> notes (breaks at silences, onsets and sustained pitch moves). */
export function segment({ times, midi, prob, rmsDb }, {
  onsets = [], tuning = 0.0, gateDb = -45.0, relGateDb = -32.0, minDur = 0.07, splitSemitones = 0.75,
  splitFrames = 4, inKey = null, probThresh = 0.15,
} = {}) {
  const n = midi.length;
  if (!n) return [];
  const m = midi.map((v) => v - tuning);
  const loudRef = percentile(rmsDb, 98);
  const active = new Uint8Array(n);
  for (let i = 0; i < n; i++) active[i] = !Number.isNaN(m[i]) && prob[i] > probThresh && rmsDb[i] > gateDb && rmsDb[i] > loudRef + relGateDb ? 1 : 0;
  const filled = new Float64Array(n);
  for (let i = 0; i < n; i++) filled[i] = active[i] ? m[i] : 0.0;
  const sm = medianFilterNearest(filled, 5);
  for (let i = 0; i < n; i++) if (!active[i]) sm[i] = NaN;
  const onsetFrames = new Set(onsets.map((t) => roundHalfEven(t * FPS)));
  const notes = [], byOnset = [];
  let cur = [], onsetFlag = false;
  const flush = () => {
    if (!cur.length) return;
    const seg = cur.map((i) => sm[i]).filter((v) => !Number.isNaN(v));
    if (!seg.length) return;
    const t0 = times[cur[0]], t1 = times[cur[cur.length - 1]] + 1.0 / FPS;
    if (t1 - t0 < minDur) return;
    const core = seg.length > 8 ? seg.slice(Math.min(Math.floor(seg.length / 4), 4)) : seg;
    const pitch = keyRound(median(core), inKey);
    let mx = -Infinity;
    for (const i of cur) mx = Math.max(mx, rmsDb[i]);
    const vel = Math.min(1.0, Math.max(0.25, (mx - loudRef + 30) / 30));
    notes.push(note(t0, t1, pitch, vel));
    byOnset.push(onsetFlag);
  };
  for (let i = 0; i < n; i++) {
    if (!active[i]) { flush(); cur = []; onsetFlag = false; continue; }
    if (cur.length) {
      const ref = nanmedian(cur.slice(-Math.min(cur.length, 10)).map((k) => sm[k]));
      let moved = false;
      if (i + splitFrames <= n) {
        moved = true;
        for (let k = i; k < i + splitFrames; k++) if (!(Math.abs(sm[k] - ref) > splitSemitones)) { moved = false; break; }
      }
      const onsetHere = (onsetFrames.has(i - 1) || onsetFrames.has(i) || onsetFrames.has(i + 1)) && (cur.length * HOP) / SR > 0.09;
      if (moved || onsetHere) { flush(); cur = []; onsetFlag = onsetHere && !moved; }
    }
    cur.push(i);
  }
  flush();
  return mergeSame(notes, byOnset);
}

function mergeSame(notes, byOnset, gap = 0.03) {
  const out = [];
  notes.forEach((nt, i) => {
    const last = out[out.length - 1];
    if (last && last.pitch === nt.pitch && nt.start - last.end < gap && !byOnset[i]) {
      last.end = nt.end;
      last.velocity = Math.max(last.velocity, nt.velocity);
    } else out.push(nt);
  });
  return out;
}

/** Re-articulate long notes where the stem has a clear onset inside them. */
export function splitAtOnsets(notes, onsets, minPiece = 0.07, guard = 0.05) {
  const ons = [...onsets].sort((a, b) => a - b);
  const out = [];
  for (const n of notes) {
    const inner = ons.filter((o) => o > n.start + Math.max(minPiece, guard) && o < n.end - minPiece);
    const cuts = [n.start, ...inner, n.end];
    for (let i = 0; i + 1 < cuts.length; i++) out.push(note(cuts[i], cuts[i + 1], n.pitch, n.velocity, n.chord, n.instrument, n.drum));
  }
  return out;
}

/** Move each note's start back to an onset up to maxLead earlier, when nothing else sounds in
 *  between (a transcriber often reports a note only once its pitch has settled). */
export function pullBackToOnsets(notes, onsets, maxLead = 0.2, minLead = 0.02) {
  const ons = [...onsets].sort((a, b) => a - b);
  const srt = [...notes].sort((a, b) => a.start - b.start);
  let prevEnd = -Infinity;
  return srt.map((n) => {
    let best = null;
    for (const o of ons) {
      if (o >= n.start - minLead) break;
      if (o >= n.start - maxLead && o >= prevEnd) best = o;
    }
    const m = best === null ? n : note(best, n.end, n.pitch, n.velocity, n.chord, n.instrument, n.drum);
    prevEnd = m.end;
    return m;
  });
}

export function bandOnsets(y22, fmin = 0.0, fmax = null, delta = 0.07, wait = 3) {
  const S = stft(y22, 2048, HOP).magnitude();
  const fr = fftFrequencies(SR, 2048);
  const hiF = fmax || SR / 2;
  let lo = 0;
  while (lo < fr.length && fr[lo] < fmin) lo++;
  let hi = lo;
  while (hi < fr.length && fr[hi] <= hiF) hi++;
  const D = amplitudeToDbRefMax(selectBins(S, lo, hi));
  const env = onsetStrength({ S: D, sr: SR, hop: HOP });
  return onsetDetect(env, { sr: SR, hop: HOP, delta, wait, units: 'time' });
}
