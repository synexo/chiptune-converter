// Run the converter over the test sets and score the results (port of run_eval.py).
//
//   node eval/run_eval.js synthetic --data eval/data/synthetic --out eval/out
//   node eval/run_eval.js real --data eval/data/real --out eval/out
//   add --diagnose for the per-channel report (eval/diagnose.js) of every song
//
// Writes one JSON per song, summary_<set>.md/.json and (unless --no-audio) the covers.

import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from 'node:fs';
import { join, basename, extname } from 'node:path';
import { parseArgs } from 'node:util';
import * as M from './metrics.js';
import { setupNode, loadAudio, saveAudio, hasFfmpeg, stemKey, loadCachedStems, saveCachedStems } from '../lib/node/index.js';
import { prepare, render } from '../lib/pipeline.js';
import { synthesize } from '../lib/synth/index.js';
import { toMono, mono22, addStereo, rmsStereo } from '../lib/audio/buffer.js';
import { beatSyncChroma } from '../lib/analysis.js';
import { lowline } from '../lib/arrange.js';
import * as T from '../lib/transcribe/index.js';
import * as P from '../lib/transcribe/pitch.js';
import { percentile, mean } from '../lib/dsp/util.js';
import { resample } from '../lib/dsp/resample.js';
import { onsetStrength } from '../lib/dsp/onset.js';
import { beatTrack } from '../lib/dsp/beat.js';

const SYN_WEIGHTS = { melody: 0.30, bass: 0.15, chords: 0.15, harmony: 0.10, drums: 0.15, rhythm: 0.10, key: 0.05 };
const REAL_WEIGHTS = { harmonic_similarity: 0.30, melody: 0.25, bass: 0.15, drums: 0.15, rhythm: 0.05, quality: 0.10 };

const trip = (notes) => notes.map((n) => [n.start, n.end, n.pitch]);

function weighted(parts, weights) {
  let tot = 0, ws = 0;
  for (const [k, w] of Object.entries(weights)) {
    const v = parts[k];
    if (v === null || v === undefined) continue;
    tot += w * v; ws += w;
  }
  return ws ? (100 * tot) / ws : 0;
}

export function scoreSynthetic(res, gt) {
  const arr = res.arrangement, an = arr.analysis, ch = arr.channels, dur = gt.duration;
  const refMel = gt.notes.melody.map((x) => x.slice(0, 3)), refBass = gt.notes.bass.map((x) => x.slice(0, 3));
  const s = {};
  const [mp, mr, mf] = M.noteF1(refMel, trip(ch.pulse1), { onsetTol: 0.1 });
  Object.assign(s, { melody_note_f1: mf, melody_note_precision: mp, melody_note_recall: mr });
  s.melody_chroma_acc = M.chromaAccuracy(refMel, trip(ch.pulse1), dur);
  s.bass_note_f1 = M.noteF1(refBass, trip(ch.triangle), { onsetTol: 0.1 })[2];
  s.bass_chroma_acc = M.chromaAccuracy(refBass, trip(ch.triangle), dur);
  [s.chord_root_acc, s.chord_majmin_acc] = M.chordScores(gt.chords, an.chords, dur);
  s.harmony_consonance = M.harmonyConsonance(ch.pulse2.map((n) => [n.start, n.end, n.pitch, n.chord]), gt.chords, refMel, dur);
  const refHits = gt.notes.drums.map((x) => [x[0], x[2]]);
  const estHits = ch.noise.map((n) => [n.start, n.drum]);
  if (refHits.length) for (const [k, v] of Object.entries(M.drumScores(refHits, estHits))) s[`drums_${k}_f1`] = v;
  s.tempo = M.tempoScore(gt.tempo, an.tempo);
  s.beat_f = M.beatF(gt.beats, an.beats);
  s.key = M.keyScore(gt.key, [an.key_tonic, an.key_mode]);
  s.est_tempo = an.tempo; s.est_key = [an.key_tonic, an.key_mode];
  s.quality = M.qualityChecks(res.audio, ch, dur, arr.meta.grid_step);
  const anyF = s.drums_any_f1 ?? 0;
  const parts = {
    melody: 0.5 * s.melody_note_f1 + 0.5 * s.melody_chroma_acc,
    bass: 0.5 * s.bass_note_f1 + 0.5 * s.bass_chroma_acc,
    chords: 0.5 * s.chord_root_acc + 0.5 * s.chord_majmin_acc,
    harmony: s.harmony_consonance,
    drums: refHits.length ? 0.6 * anyF + 0.4 * mean(['kick', 'snare', 'hat'].map((k) => s[`drums_${k}_f1`] ?? anyF)) : null,
    rhythm: 0.5 * s.tempo + 0.5 * s.beat_f,
    key: s.key,
  };
  s.parts = parts;
  s.score = weighted(parts, SYN_WEIGHTS);
  return s;
}

export async function scoreReal(res) {
  const arr = res.arrangement, an = arr.analysis, ch = arr.channels, stems = res.prep.stems, mix = res.prep.mix, dur = an.duration;
  const s = {};
  const harm = addStereo(addStereo(stems.vocals, stems.bass), stems.other);
  const pitched = { ...arr, channels: { ...ch, noise: [] } };
  const yp = synthesize(pitched, 'nes');
  const n = harm[0].length;
  const ypm = toMono([yp[0].subarray(0, n), yp[1].subarray(0, n)]);
  [s.chroma_similarity, s.chroma_excess] = M.chromaSimilarity(toMono(harm), ypm, an.beats);
  const full = beatSyncChroma(mono22(harm), an.beats, an.tuning);
  for (const c of ['pulse1', 'pulse2', 'triangle']) s[`fit_${c}`] = M.fitToOriginal(ch[c], full, an.beats);
  const vp = T.vocalPresence(stems.vocals, mix);
  s.vocal_presence = vp;
  if (vp > 0.08) {
    const y22 = mono22(stems.vocals);
    const tr = P.track(y22, { fmin: 70.0, fmax: 1100.0 });
    const thr = percentile(tr.rmsDb, 98) - 25;
    const conf = tr.midi.map((m, i) => (!Number.isNaN(m) && tr.prob[i] > 0.5 && tr.rmsDb[i] > thr ? 1 : 0));
    const midi = tr.midi.map((m) => (Number.isNaN(m) ? 0 : m - an.tuning));
    [s.melody_f0_acc, s.melody_coverage] = M.melodyF0Agreement(tr.times, midi, conf, ch.pulse1, dur);
  }
  if (rmsStereo(stems.bass) > 2e-3) {
    const refb = lowline(await T.polyphonicNotes(stems.bass, an, { minMidi: 24, maxMidi: 64, onsetThresh: 0.4 }));
    s.bass_chroma_acc = M.chromaAccuracy(trip(refb), trip(ch.triangle), dur);
  }
  const level = rmsStereo(stems.drums) / (rmsStereo(mix) + 1e-9);
  s.drum_level = level;
  s.drum_onset_f1 = level > 0.12 ? M.onsetAgreement(toMono(stems.drums), ch.noise.map((x) => x.start)) : null;
  // beats of the rendered cover (librosa.beat.beat_track(y=..., bpm=tempo))
  const y22 = Float32Array.from(resample(toMono(res.audio), 44100, 22050));
  const env = onsetStrength({ y: y22, sr: 22050, hop: 512, aggregate: 'median' });
  const b = beatTrack(env, { sr: 22050, hop: 512, bpm: an.tempo, tightness: 100, trim: true }).map((f) => (f * 512) / 22050);
  s.render_beat_f = M.beatF(an.beats.filter((x) => x >= 0), b);
  const q = M.qualityChecks(res.audio, ch, dur, arr.meta.grid_step);
  s.quality = q;
  let qual = 1.0;
  if (q.clipped_fraction > 1e-4) qual -= 0.4;
  if ((q.pulse1_short_frac ?? 0) > 0.5) qual -= 0.2;
  if ((q.lead_big_leap_frac ?? 0) > 0.15) qual -= 0.2;
  if (q.coverage < 0.7) qual -= 0.3;
  s.quality_score = Math.max(0, qual);
  s.est_tempo = an.tempo; s.est_key = [an.key_tonic, an.key_mode];
  const fits = [s.fit_pulse2, s.fit_triangle].filter((v) => v !== null && v !== undefined);
  const parts = {
    harmonic_similarity: Math.min(1, Math.max(0, s.chroma_excess / 0.35)),
    harmony_fit: fits.length ? mean(fits) : null,
    melody: s.melody_f0_acc ?? null,
    bass: s.bass_chroma_acc ?? null,
    drums: s.drum_onset_f1,
    rhythm: s.render_beat_f,
    quality: s.quality_score,
  };
  s.parts = parts;
  s.score = weighted(parts, REAL_WEIGHTS);
  return s;
}

function summary(rows, which, out) {
  const keys = Object.keys(rows[0].parts);
  const lines = [`| song | genre | score | ${keys.join(' | ')} |`, '|' + '---|'.repeat(keys.length + 3)];
  for (const r of rows) lines.push(`| ${r.name} | ${r.genre || ''} | ${r.score.toFixed(1)} | ${keys.map((k) => (r.parts[k] === null || r.parts[k] === undefined ? '–' : r.parts[k].toFixed(2))).join(' | ')} |`);
  const ms = mean(rows.map((r) => r.score));
  const means = keys.map((k) => { const v = rows.map((r) => r.parts[k]).filter((x) => x !== null && x !== undefined); return v.length ? mean(v).toFixed(2) : '–'; });
  lines.push(`| **mean** | | **${ms.toFixed(1)}** | ${means.join(' | ')} |`);
  const md = lines.join('\n');
  writeFileSync(join(out, `summary_${which}.md`), md + '\n');
  writeFileSync(join(out, `summary_${which}.json`), JSON.stringify(rows, null, 1));
  console.log(md);
}

async function main() {
  const { values: a, positionals } = parseArgs({ allowPositionals: true, options: {
    data: { type: 'string' }, out: { type: 'string', default: 'eval/out' }, only: { type: 'string', multiple: true },
    separation: { type: 'string', default: 'demucs' }, 'no-audio': { type: 'boolean' }, diagnose: { type: 'boolean' }, tag: { type: 'string', default: '' }, 'no-cache': { type: 'boolean' },
  } });
  const which = positionals[0];
  if (!['synthetic', 'real'].includes(which) || !a.data) { console.error('usage: node eval/run_eval.js synthetic|real --data DIR [--out DIR]'); process.exit(2); }
  await setupNode();
  mkdirSync(a.out, { recursive: true });
  const files = readdirSync(a.data).filter((f) => ['.wav', '.mp3', '.ogg', '.flac'].includes(extname(f))).sort();
  const D = a.diagnose ? await import('./diagnose.js') : null; // loaded lazily: diagnose.js imports this file
  const rows = [], diags = [];
  for (const f of files) {
    const name = basename(f, extname(f));
    if (a.only && !a.only.includes(name)) continue;
    const t0 = Date.now();
    const mix = await loadAudio(join(a.data, f));
    let stems = null, key = null;
    if (a.separation === 'demucs' && !a['no-cache']) { key = stemKey(mix); stems = loadCachedStems(key); }
    const prep = await prepare(mix, { separation: a.separation, stems, onStems: (st) => key && saveCachedStems(key, st) });
    const res = { ...render(prep, {}), prep };
    let s;
    const metaPath = join(a.data, name + '.json');
    const meta = existsSync(metaPath) ? JSON.parse(readFileSync(metaPath)) : {};
    if (which === 'synthetic') { s = scoreSynthetic(res, meta); s.genre = meta.genre; }
    else { s = await scoreReal(res); s.genre = meta.genre; }
    s.name = name;
    s.seconds = (Date.now() - t0) / 1000;
    rows.push(s);
    writeFileSync(join(a.out, `${which}_${name}.json`), JSON.stringify(s, null, 1));
    if (a.diagnose) {
      const d = D.diagnose(res);
      diags.push({ name, diag: d });
      writeFileSync(join(a.out, `diagnose_${name}.json`), JSON.stringify(d, null, 1));
    }
    if (!a["no-audio"]) await saveAudio(join(a.out, `${name}${a.tag}.mp3`), res.audio);
    console.log(`${name.padEnd(32)} ${(s.genre || '').padEnd(16)} score ${s.score.toFixed(1).padStart(5)}  ` + Object.entries(s.parts).filter(([, v]) => v !== null && v !== undefined).map(([k, v]) => `${k}=${v.toFixed(2)}`).join(' '));
  }
  if (rows.length) summary(rows, which, a.out);
  if (diags.length) {
    const md = D.diagnoseTable(diags);
    writeFileSync(join(a.out, `diagnose_${which}.md`), md + '\n');
    console.log('\n' + md);
  }
}

if (import.meta.url === `file://${process.argv[1]}`) await main();
