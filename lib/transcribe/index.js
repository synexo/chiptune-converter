// Turn separated stems into note lists (ported from transcribe/__init__.py).

import { toMono, mono22 } from '../audio/buffer.js';
import { note } from '../arrange.js';
import { roundHalfEven } from '../dsp/util.js';
import * as P from './pitch.js';
import * as BP from './basicPitch.js';
export { transcribeDrums } from './drums.js';

const SCALES = { major: [0, 2, 4, 5, 7, 9, 11], minor: [0, 2, 3, 5, 7, 8, 10, 11] };

export function keySet(tonic, mode) {
  return new Set(SCALES[mode].map((s) => (tonic + s) % 12));
}

/** Fraction of the song where the vocal stem is clearly audible. */
export function vocalPresence(vocals, mix) {
  const v = toMono(vocals), m = toMono(mix);
  const hop = 4410;
  const n = Math.floor(Math.min(v.length, m.length) / hop);
  if (!n) return 0.0;
  let c = 0;
  for (let i = 0; i < n; i++) {
    let sv = 0, sm = 0;
    for (let j = i * hop; j < (i + 1) * hop; j++) { sv += v[j] * v[j]; sm += m[j] * m[j]; }
    const ve = Math.sqrt(sv / hop), me = Math.sqrt(sm / hop) + 1e-9;
    if (ve / me > 0.18 && ve > 3e-3) c++;
  }
  return c / n;
}

const tuningShift = (t) => (Math.abs(t) > 0.5 ? roundHalfEven(t) : 0);

export function melodyFromVocals(vocals, analysis, params = {}) {
  const y = mono22(vocals);
  const tr = P.track(y, { fmin: 70.0, fmax: 1100.0 });
  const onsets = P.stemOnsets(y, 0.12);
  const p = { minDur: 0.05, relGateDb: -40.0, probThresh: 0.05, splitSemitones: 0.6, ...params };
  return P.segment(tr, { onsets, tuning: analysis.tuning, inKey: keySet(analysis.key_tonic, analysis.key_mode), ...p });
}

export async function bassLine(bass, analysis, { onsetThresh = 0.6, voiceThresh = 0.45, onsetDelta = 0.2, pullBack = 0.2 } = {}) {
  const y = mono22(bass);
  const out = await BP.runModel(y);
  const raw = BP.monoDecode(out, 24, 64, { prefer: 'low', onsetThresh, voiceThresh });
  const shift = tuningShift(analysis.tuning);
  const notes = raw.map(([s, e, p, a]) => note(s, e, p - shift, Math.min(1.0, Math.max(0.3, a * 1.5))));
  const ons = P.bandOnsets(y, 0.0, 300.0, onsetDelta);
  // Basic Pitch reports a bass note once its pitch has settled, which on synth and
  // slid basses can be 100+ ms after the attack; start such notes at the attack.
  return P.pullBackToOnsets(P.splitAtOnsets(notes, ons), ons, pullBack);
}

export async function polyphonicNotes(y, analysis, { minMidi = null, maxMidi = null, onsetThresh = 0.5, frameThresh = 0.3 } = {}) {
  const out = await BP.runModel(mono22(y));
  const raw = BP.notesFromOutput(out, { onsetThresh, frameThresh, minNoteLen: 8, minMidi, maxMidi });
  const shift = tuningShift(analysis.tuning);
  return raw.map(([s, e, p, a]) => note(s, e, p - shift, Math.min(1.0, Math.max(0.2, a * 1.6))));
}
