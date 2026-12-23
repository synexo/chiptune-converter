// End-to-end conversion, split in two halves so a front end can keep the
// expensive part in memory:
//
//   prepare(mix)  -> separation, analysis, transcription  (slow, run once)
//   render(prep)  -> arrangement + synthesis + MIDI        (fast, rerun per setting)
//
// Works the same in Node and in the browser; the host sets up ONNX Runtime
// (lib/models/runtime.js) and decodes/encodes audio files.

import { SR, rmsStereo, toMono } from './audio/buffer.js';
import { analyze, PITCH_NAMES } from './analysis.js';
import { arrange, registerFilter, skyline, ARRANGE_DEFAULTS } from './arrange.js';
import { separateDemucs } from './separation/demucs.js';
import { hpss } from './separation/hpss.js';
import * as T from './transcribe/index.js';
import { synthesize, getPreset } from './synth/index.js';
import { toMidi } from './export/midi.js';
import { applyTunables, TUNABLE_DEFAULTS } from './tunables.js';

export const DEFAULTS = {
  separation: 'demucs', // 'demucs' | 'hpss' (rough, no model) | 'none'
  tempo: null,
  preset: 'nes',
  arrange: {},
  tunables: {},
};

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

function addMono(a, b) {
  return [Float32Array.from(a[0], (v, i) => v + b[0][i]), Float32Array.from(a[1], (v, i) => v + b[1][i])];
}

/** Notes for every line the arranger can use (transcribe_lines in pipeline.py). */
export async function transcribeLines(mix, stems, analysis, { onStage = null } = {}) {
  const lines = { melody: [], other_lead: [], counter: [], bass: [], drums: [] };
  if (stems.vocals && T.vocalPresence(stems.vocals, mix) > 0.08) {
    onStage?.('melody');
    lines.melody = T.melodyFromVocals(stems.vocals, analysis);
  }
  const other = stems.other || mix;
  if (rmsStereo(other) > 1e-3) {
    onStage?.('accompaniment');
    const src = stems.vocals ? addMono(other, stems.vocals) : other;
    const poly = await T.polyphonicNotes(src, analysis, { minMidi: 48, maxMidi: 100 });
    lines.other_lead = skyline(registerFilter(poly), { minAmp: 0.3 });
    lines.other_poly = poly;
    if (lines.melody.length) {
      const polyO = await T.polyphonicNotes(other, analysis, { minMidi: 45, maxMidi: 96 });
      lines.counter = skyline(registerFilter(polyO), { minAmp: 0.3 });
    }
  }
  onStage?.('bass');
  if (stems.bass && rmsStereo(stems.bass) > 2e-3) lines.bass = await T.bassLine(stems.bass, analysis);
  else if (rmsStereo(other) > 1e-3) lines.bass = await T.bassLine(other, analysis);
  if (stems.drums) {
    const level = rmsStereo(stems.drums) / (rmsStereo(mix) + 1e-9);
    if (level > 0.12) {
      onStage?.('drums');
      lines.drums = T.transcribeDrums(toMono(stems.drums));
    }
  }
  return lines;
}

/**
 * The slow half: separate, analyse, transcribe.
 * mix: [L, R] Float32Arrays at 44.1 kHz. Returns {mix, stems, analysis, lines, timings}.
 */
export async function prepare(mix, { separation = 'demucs', tempo = null, onProgress = null, stems: given = null, onStems = null } = {}) {
  const timings = {};
  const report = (stage, p) => onProgress?.({ stage, progress: p });
  let t = now();
  let stems;
  if (given) stems = given;
  else if (separation === 'demucs') {
    report('separate', 0);
    stems = await separateDemucs(mix, { onProgress: (p) => report('separate', p) });
    onStems?.(stems);
  } else if (separation === 'hpss') {
    report('separate', 0);
    stems = hpss(mix);
  } else stems = { mix };
  timings.separate = (now() - t) / 1000;
  t = now();
  report('analyze', 0);
  const analysis = analyze(mix, stems, tempo);
  timings.analyze = (now() - t) / 1000;
  t = now();
  report('transcribe', 0);
  const lines = await transcribeLines(mix, stems, analysis, { onStage: (s) => report('transcribe:' + s, 0) });
  timings.transcribe = (now() - t) / 1000;
  return { mix, stems, analysis, lines, timings };
}

/**
 * The fast half: arrangement (with tunables) -> audio and MIDI.
 * Returns {arrangement, audio: [L, R], midi: Uint8Array, sampleRate}.
 */
export function render(prep, { preset = 'nes', arrange: arrangeOpts = {}, tunables = {} } = {}) {
  const arr = arrange(prep.analysis, prep.lines, { ...ARRANGE_DEFAULTS, ...arrangeOpts });
  arr.meta.lines = Object.fromEntries(Object.entries(prep.lines).map(([k, v]) => [k, v.length]));
  const p = applyTunables(typeof preset === 'string' ? getPreset(preset) : preset, { ...TUNABLE_DEFAULTS, ...tunables });
  const audio = synthesize(arr, p);
  const midi = toMidi(arr, { expandArpeggios: true });
  return { arrangement: arr, audio, midi, sampleRate: SR, preset: p };
}

export async function convert(mix, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
  const prep = await prepare(mix, o);
  const t = now();
  const out = render(prep, o);
  prep.timings.synth = (now() - t) / 1000;
  return { ...out, prep, timings: prep.timings };
}

export function describe(analysis) {
  return `${analysis.tempo.toFixed(0)} BPM, ${PITCH_NAMES[analysis.key_tonic]} ${analysis.key_mode}`;
}

/** JSON of the arrangement in the Python version's format. */
export function arrangementToJson(arr) {
  const clean = (n) => Object.fromEntries(Object.entries(n).filter(([, v]) => v !== null && v !== undefined));
  const { beatChroma, ...an } = arr.analysis;
  void beatChroma;
  return JSON.stringify({
    analysis: an,
    channels: Object.fromEntries(Object.entries(arr.channels).map(([k, v]) => [k, v.map(clean)])),
    meta: arr.meta,
  }, null, 1);
}
