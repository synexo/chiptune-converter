// Objective scores for a chiptune cover (port of eval/metrics.py).
//
// * Ground-truth scores (synthetic songs): the notes that made the song are known.
// * Reference-free scores (real recordings): compare the cover with the original audio.
// All scores are in [0, 1] (higher is better) unless named otherwise.

import { chromaCqt } from '../lib/dsp/cqt.js';
import { onsetStrength, onsetDetect } from '../lib/dsp/onset.js';
import { resample } from '../lib/dsp/resample.js';
import { estimateTuning } from '../lib/dsp/tuning.js';
import { roundHalfEven, searchsorted, mean, rms } from '../lib/dsp/util.js';

export const FR = 100.0;
const TRIAD = { maj: 'maj', 7: 'maj', maj7: 'maj', min: 'min', min7: 'min', dim: 'dim', sus4: 'sus', power: 'power' };
const DRUM_CLASS = { kick: 'kick', snare: 'snare', rim: 'snare', hat: 'hat', open_hat: 'hat', ride: 'hat', crash: 'crash' };
const CHORD_PCS = { maj: [0, 4, 7], min: [0, 3, 7], 7: [0, 4, 7, 10], min7: [0, 3, 7, 10], maj7: [0, 4, 7, 11], dim: [0, 3, 6], sus4: [0, 5, 7], power: [0, 7] };
const mod12 = (x) => ((x % 12) + 12) % 12;

function prf(m, nEst, nRef) {
  const p = nEst ? m / nEst : 0, r = nRef ? m / nRef : 0;
  return [p, r, p + r ? (2 * p * r) / (p + r) : 0];
}

const byTuple = (a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];

/** Greedy one-to-one onset+pitch matching. ref/est: [[start, end, pitch]]. */
export function noteF1(ref, est, { onsetTol = 0.1, octaveInvariant = true } = {}) {
  if (!ref.length && !est.length) return [1, 1, 1];
  ref = [...ref].sort(byTuple);
  est = [...est].sort(byTuple);
  const used = new Uint8Array(est.length);
  let m = 0;
  for (const [s, , p] of ref) {
    if (!est.length) break;
    let best = -1, bd = 1e9;
    for (let c = 0; c < est.length; c++) {
      if (used[c] || !(Math.abs(est[c][0] - s) <= onsetTol)) continue;
      const ep = est[c][2];
      const same = octaveInvariant ? mod12(roundHalfEven(ep) - roundHalfEven(p)) === 0 : roundHalfEven(ep) === roundHalfEven(p);
      if (same && Math.abs(est[c][0] - s) < bd) { best = c; bd = Math.abs(est[c][0] - s); }
    }
    if (best >= 0) { used[best] = 1; m++; }
  }
  return prf(m, est.length, ref.length);
}

export function roll(notes, duration) {
  const n = Math.ceil(duration * FR) + 1;
  const pc = new Int32Array(n).fill(-1);
  for (const [s, e, p] of [...notes].sort(byTuple)) {
    const a = Math.trunc(s * FR), b = Math.trunc(e * FR);
    for (let i = Math.max(0, a); i < Math.max(0, Math.min(n, b)); i++) pc[i] = mod12(roundHalfEven(p));
  }
  return pc;
}

export function chromaAccuracy(ref, est, duration) {
  const r = roll(ref, duration), e = roll(est, duration);
  let v = 0, hit = 0, eOn = 0;
  for (let i = 0; i < r.length; i++) { if (r[i] >= 0) { v++; if (e[i] === r[i]) hit++; } if (e[i] >= 0) eOn++; }
  if (!v) return eOn ? 0 : 1;
  return hit / v;
}

export function chordScores(refChords, estChords, duration) {
  const n = Math.ceil(duration * FR);
  const lab = (chs) => {
    const root = new Int32Array(n).fill(-1), q = new Array(n).fill('');
    for (const [s, e, r, qq] of chs) {
      const a = Math.trunc(Math.max(0, s) * FR), b = Math.trunc(Math.min(duration, e) * FR);
      if (r === null || r === undefined) continue;
      for (let i = Math.max(0, a); i < Math.min(n, b); i++) { root[i] = r; q[i] = TRIAD[qq] ?? qq; }
    }
    return [root, q];
  };
  const [rr, rq] = lab(refChords), [er, eq] = lab(estChords);
  let v = 0, rootHit = 0, mm = 0;
  for (let i = 0; i < n; i++) {
    if (rr[i] < 0) continue;
    v++;
    if (er[i] === rr[i]) { rootHit++; if (eq[i] === rq[i] || eq[i] === 'power') mm++; }
  }
  return v ? [rootHit / v, mm / v] : [0, 0];
}

export function harmonyConsonance(harmNotes, refChords, refMelody, duration) {
  const n = Math.ceil(duration * FR);
  const allowed = Array.from({ length: n }, () => new Set());
  for (const [s, e, r, q] of refChords) {
    if (r === null || r === undefined) continue;
    const pcs = (CHORD_PCS[q] || [0, 4, 7]).map((i) => (r + i) % 12);
    for (let i = Math.trunc(s * FR); i < Math.min(n, Math.trunc(e * FR)); i++) if (i >= 0) for (const p of pcs) allowed[i].add(p);
  }
  for (const [s, e, p] of refMelody) for (let i = Math.trunc(s * FR); i < Math.min(n, Math.trunc(e * FR)); i++) if (i >= 0) allowed[i].add(mod12(roundHalfEven(p)));
  let good = 0, tot = 0;
  for (const [s, e, p, chord] of harmNotes) {
    const pcs = (chord && chord.length ? chord : [0]).map((c) => mod12(roundHalfEven(p) + Math.trunc(c)));
    for (let i = Math.trunc(s * FR); i < Math.min(n, Math.trunc(e * FR)); i++) {
      if (i < 0) continue;
      const al = allowed[i];
      if (!al.size) continue;
      tot++;
      if (pcs.every((x) => al.has(x))) good++;
    }
  }
  return tot ? good / tot : 0;
}

const PRIORITY = { snare: 4, kick: 3, crash: 2, hat: 0 };

export function audibleHits(hits, window = 0.03) {
  const out = [];
  for (const [t, k] of [...hits].sort((a, b) => a[0] - b[0] || String(a[1]).localeCompare(String(b[1])))) {
    const cls = DRUM_CLASS[k] ?? k;
    const last = out[out.length - 1];
    if (last && t - last[0] <= window) {
      if ((PRIORITY[cls] ?? 0) > (PRIORITY[last[1]] ?? 0)) out[out.length - 1] = [last[0], cls];
      continue;
    }
    out.push([t, cls]);
  }
  return out;
}

export function drumScores(refHits, estHits, { tol = 0.05, reduceReference = true } = {}) {
  if (reduceReference) refHits = audibleHits(refHits);
  const match = (r, e) => {
    r = [...r].sort((a, b) => a - b);
    e = [...e].sort((a, b) => a - b);
    const used = new Uint8Array(e.length);
    let m = 0;
    for (const t of r) {
      if (!e.length) break;
      let best = -1, bd = Infinity;
      for (let c = 0; c < e.length; c++) if (!used[c] && Math.abs(e[c] - t) <= tol && Math.abs(e[c] - t) < bd) { bd = Math.abs(e[c] - t); best = c; }
      if (best >= 0) { used[best] = 1; m++; }
    }
    return prf(m, e.length, r.length)[2];
  };
  const out = { any: match(refHits.map((h) => h[0]), estHits.map((h) => h[0])) };
  for (const cls of ['kick', 'snare', 'hat']) {
    const r = refHits.filter(([, k]) => DRUM_CLASS[k] === cls).map((h) => h[0]);
    const e = estHits.filter(([, k]) => DRUM_CLASS[k] === cls).map((h) => h[0]);
    if (r.length) out[cls] = match(r, e);
  }
  return out;
}

export function tempoScore(refBpm, estBpm) {
  const ratio = estBpm / refBpm;
  if (Math.abs(ratio - 1) < 0.04) return 1;
  return [0.5, 2.0, 1.5, 2 / 3].some((k) => Math.abs(ratio * k - 1) < 0.04) ? 0.5 : 0;
}

export function keyScore([rt, rm], [et, em]) {
  if (rt === et && rm === em) return 1;
  if (rm === em && [5, 7].includes(mod12(et - rt))) return 0.5;
  if (rm !== em) {
    const rel = (rt + (rm === 'major' ? 9 : 3)) % 12;
    if (et === rel) return 0.3;
    if (et === rt) return 0.2;
  }
  return 0;
}

/** mir_eval.beat.f_measure (70 ms window, one-to-one matching). */
export function beatF(refBeats, estBeats, threshold = 0.07) {
  const r = [...refBeats], e = estBeats.filter((b) => b >= 0);
  if (!r.length || !e.length) return 0;
  // maximum matching on an interval graph: greedy in time order is optimal here
  const used = new Uint8Array(e.length);
  let m = 0, j0 = 0;
  for (const t of r) {
    while (j0 < e.length && e[j0] < t - threshold) j0++;
    for (let j = j0; j < e.length && e[j] <= t + threshold; j++) if (!used[j]) { used[j] = 1; m++; break; }
  }
  return prf(m, e.length, r.length)[2];
}

// ------------------------------------------------------------ reference-free

function chroma44(y) {
  // librosa.feature.chroma_cqt defaults: 36 bins per octave, tuning estimated from the signal
  const y22 = Float32Array.from(resample(y, 44100, 22050));
  const tuning = estimateTuning(y22, { sr: 22050, binsPerOctave: 36 });
  return chromaCqt(y22, { sr: 22050, hop: 512, tuning, binsPerOctave: 36 });
}

function syncMean(C, n, frames) {
  const edges = [...new Set([0, n, ...frames.map((f) => Math.min(Math.max(f, 0), n))])].sort((a, b) => a - b);
  const cols = [];
  for (let i = 0; i + 1 < edges.length; i++) {
    const col = new Float64Array(12);
    for (let t = edges[i]; t < edges[i + 1]; t++) for (let c = 0; c < 12; c++) col[c] += C.data[t * 12 + c];
    for (let c = 0; c < 12; c++) col[c] /= edges[i + 1] - edges[i];
    cols.push(col);
  }
  return cols;
}

/** Beat-synchronous chroma cosine similarity: [similarity, similarity minus the best wrong transposition]. */
export function chromaSimilarity(origHarm, render, beats = null) {
  const A0 = chroma44(origHarm), B0 = chroma44(render);
  const n = Math.min(A0.nFrames, B0.nFrames);
  let A, B;
  if (beats) {
    const fr = beats.map((t) => Math.floor((t * 22050) / 512));
    A = syncMean(A0, n, fr); B = syncMean(B0, n, fr);
  } else {
    A = Array.from({ length: n }, (_, t) => A0.data.subarray(t * 12, t * 12 + 12));
    B = Array.from({ length: n }, (_, t) => B0.data.subarray(t * 12, t * 12 + 12));
  }
  const s = (x) => x.reduce((a, b) => a + b, 0);
  const act = A.map((a, i) => s(a) > 0.5 && s(B[i]) > 0.5);
  const sim = (k) => {
    let tot = 0, cnt = 0;
    for (let i = 0; i < A.length; i++) {
      if (!act[i]) continue;
      let num = 0, na = 0, nb = 0;
      for (let c = 0; c < 12; c++) { const b = B[i][(c - k + 12) % 12]; num += A[i][c] * b; na += A[i][c] ** 2; nb += b * b; }
      tot += num / (Math.sqrt(na) * Math.sqrt(nb) + 1e-9); cnt++;
    }
    return cnt ? tot / cnt : 0;
  };
  const s0 = sim(0);
  let best = -Infinity;
  for (let k = 1; k < 12; k++) best = Math.max(best, sim(k));
  return [s0, s0 - best];
}

export function onsetAgreement(origDrumsMono, renderNoiseTimes, sr = 44100) {
  if (rms(origDrumsMono) < 1e-3) return null;
  const env = onsetStrength({ y: origDrumsMono, sr, hop: 441 });
  const on = onsetDetect(env, { sr, hop: 441, delta: 0.1, units: 'time' });
  return drumScores(on.map((t) => [t, 'x']), renderNoiseTimes.map((t) => [t, 'x'])).any;
}

export function qualityChecks([L, R], channels, duration, gridStep) {
  let peak = 0, clip = 0, ss = 0;
  for (let i = 0; i < L.length; i++) for (const v of [L[i], R[i]]) { const a = Math.abs(v); peak = Math.max(peak, a); if (a >= 0.999) clip++; ss += v * v; }
  const n2 = 2 * L.length;
  const q = { peak, clipped_fraction: clip / n2, rms_db: 20 * Math.log10(Math.sqrt(ss / n2) + 1e-9) };
  for (const [ch, notes] of Object.entries(channels)) {
    q[`${ch}_notes_per_s`] = notes.length / Math.max(duration, 1e-6);
    if (notes.length && ch !== 'noise') {
      q[`${ch}_short_frac`] = notes.filter((n) => n.end - n.start < 0.95 * gridStep).length / notes.length;
      const srt = [...notes].sort((a, b) => a.start - b.start);
      let ov = 0;
      for (let i = 0; i + 1 < srt.length; i++) if (srt[i + 1].start < srt[i].end - 1e-6) ov++;
      q[`${ch}_overlaps`] = ov;
    }
  }
  const lead = [...(channels.pulse1 || [])].sort((a, b) => a.start - b.start);
  if (lead.length > 1) {
    const leaps = [];
    for (let i = 0; i + 1 < lead.length; i++) if (lead[i + 1].start - lead[i].end < 0.5) leaps.push(Math.abs(lead[i + 1].pitch - lead[i].pitch));
    q.lead_big_leap_frac = leaps.length ? leaps.filter((l) => l > 12).length / leaps.length : 0;
  }
  const fr = Math.trunc(duration * 20) + 1;
  const on = new Uint8Array(fr);
  for (const notes of Object.values(channels)) for (const nt of notes) for (let i = Math.trunc(nt.start * 20); i < Math.min(fr, Math.trunc(nt.end * 20) + 1); i++) if (i >= 0) on[i] = 1;
  q.coverage = mean(on);
  return q;
}

export function melodyF0Agreement(times, midi, confident, leadNotes, duration) {
  let nConf = 0;
  for (const c of confident) if (c) nConf++;
  if (!nConf) return [null, null];
  const lead = roll(leadNotes.map((n) => [n.start, n.end, n.pitch]), duration);
  let hit = 0, snd = 0;
  for (let i = 0; i < times.length; i++) {
    if (!confident[i]) continue;
    const idx = Math.min(Math.max(roundHalfEven(times[i] * FR), 0), lead.length - 1);
    const sounding = lead[idx] >= 0;
    if (sounding) snd++;
    if (sounding && lead[idx] === mod12(roundHalfEven(midi[i]))) hit++;
  }
  return [hit / nConf, snd / nConf];
}

export function fitToOriginal(notes, beatChroma, beats, topK = 4) {
  const top = beatChroma.map((col) => new Set(Array.from(col, (v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, topK).map((x) => x[1])));
  let good = 0, tot = 0;
  for (const n of notes) {
    const pcs = new Set((n.chord && n.chord.length ? n.chord : [0]).map((c) => mod12(roundHalfEven(n.pitch) + Math.trunc(c))));
    const i0 = searchsorted(beats, n.start, 'right');
    const i1 = searchsorted(beats, n.end - 1e-3, 'right');
    for (let i = i0; i <= Math.min(i1, beatChroma.length - 1); i++) {
      const col = top[Math.min(i, top.length - 1)];
      tot++;
      let h = 0;
      for (const p of pcs) if (col.has(p)) h++;
      good += h / pcs.size;
    }
  }
  return tot ? good / tot : null;
}
