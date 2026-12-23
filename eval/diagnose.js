// Per-channel diagnostics: how much of each separated part survives in the cover.
// Needs no ground truth, so it runs on any song, the test sets included.
//
//   node eval/diagnose.js song.mp3 [more songs or folders] [--out DIR]
//   node eval/run_eval.js real --data eval/data/real --diagnose   (same report for a test set)
//
// For each chip channel and the stem it carries (pulse 1 <- vocals, pulse 2 <- other,
// triangle <- bass, noise <- drums), beat by beat:
//   coverage        share of the beats where the stem plays that the channel also plays
//   inTop3          share of the channel's notes (time-weighted) among the stem's 3 strongest pitch classes
//   mainPitch       share of beats where the channel's main pitch class is the stem's strongest
//   overSilence     share of the channel's sounding beats where the stem is silent
//   levelDb         the channel's level in the cover minus the stem's level in the original (dB, both
//                   relative to their own mix); large positive = louder than in the song
//   onTime          share of the channel's note starts within 50 ms of an onset in the stem
//   onTimeChance    the same with the note starts shifted by 250 ms: what chance alone gives.
//                   onTime is only meaningful well above this (sung onsets often are not)
//   offsetMs        median signed offset of note starts from the nearest stem onset (+ = late)
// for the lead also:
//   shortNotes      share of lead notes shorter than 120 ms
//   bigLeaps        share of lead steps (within a phrase) larger than a fifth
// and for the noise channel: hitsPerSec, stemOnsetsPerSec, and onsetF1 against the drum stem's onsets.

import { readdirSync, statSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, basename, extname } from 'node:path';
import { parseArgs } from 'node:util';
import { beatSyncChroma } from '../lib/analysis.js';
import { mono22, toMono } from '../lib/audio/buffer.js';
import { onsetStrength, onsetDetect } from '../lib/dsp/onset.js';
import * as synth from '../lib/synth/index.js';
import { drumScores } from './metrics.js';

const PAIRS = { pulse1: 'vocals', pulse2: 'other', triangle: 'bass', noise: 'drums' };
const SR = 44100;

function meanSq(st) {
  const m = toMono(st);
  let s = 0;
  for (const v of m) s += v * v;
  return s / Math.max(1, m.length);
}
const db = (x) => 10 * Math.log10(x + 1e-12);

function beatLevels(st, edges) {
  const m = toMono(st), out = [];
  for (let i = 0; i + 1 < edges.length; i++) {
    const a = Math.floor(edges[i] * SR), b = Math.max(a + 1, Math.min(m.length, Math.floor(edges[i + 1] * SR)));
    let s = 0;
    for (let j = a; j < b; j++) s += m[j] * m[j];
    out.push(db(s / (b - a)));
  }
  return out;
}

/** Beats where the stem is audible: within 20 dB of its own loud (95th percentile) beats. */
function activeBeats(levels) {
  const s = [...levels].sort((x, y) => x - y);
  const p95 = s[Math.floor(0.95 * (s.length - 1))];
  return levels.map((v) => v > p95 - 20 && v > -70);
}

function pitchClasses(n) {
  return n.instrument === 'arp' && n.chord && n.chord.length ? n.chord.map((c) => (n.pitch + c) % 12) : [n.pitch % 12];
}

function channelChroma(notes, edges) {
  const v = Array.from({ length: edges.length - 1 }, () => new Float64Array(12));
  for (const n of notes) {
    const pcs = pitchClasses(n);
    // binary search would be faster; songs are short enough
    for (let i = 0; i + 1 < edges.length; i++) {
      if (edges[i] >= n.end) break;
      const o = Math.min(n.end, edges[i + 1]) - Math.max(n.start, edges[i]);
      if (o > 0) for (const p of pcs) v[i][p] += o / pcs.length;
    }
  }
  return v;
}

function onsets(st) {
  const env = onsetStrength({ y: toMono(st), sr: SR, hop: 441 });
  return onsetDetect(env, { sr: SR, hop: 441, delta: 0.1, units: 'time' });
}

function nearest(sorted, t) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < t) lo = m + 1; else hi = m; }
  let d = Infinity;
  if (lo < sorted.length) d = Math.min(d, Math.abs(sorted[lo] - t));
  if (lo > 0) d = Math.min(d, Math.abs(sorted[lo - 1] - t));
  return d;
}

function signedNearest(sorted, t) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < t) lo = m + 1; else hi = m; }
  let best = Infinity;
  for (const k of [lo - 1, lo]) if (k >= 0 && k < sorted.length && Math.abs(t - sorted[k]) < Math.abs(best)) best = t - sorted[k];
  return best;
}

const r2 = (x) => (x === null || Number.isNaN(x) ? null : Math.round(x * 100) / 100);

/** res: { arrangement, prep } as from render() plus the prepared song (prep.stems, prep.mix). */
export function diagnose(res, { preset = 'nes' } = {}) {
  const arr = res.arrangement, an = arr.analysis, ch = arr.channels, stems = res.prep.stems, mix = res.prep.mix;
  const edges = [0, ...an.beats.filter((b) => b > 0 && b < an.duration), an.duration];
  const p = synth.getPreset(preset);
  const renderOnly = (keep) => synth.render(synth.sequence(Object.fromEntries(Object.keys(ch).map((k) => [k, keep.includes(k) ? ch[k] : []])), p.channels, an.duration), { pan: p.pan, filters: p.filters });
  const coverAll = meanSq(renderOnly(Object.keys(ch)));
  const mixLevel = meanSq(mix);
  const out = { duration: r2(an.duration), tempo: r2(an.tempo), channels: {} };

  for (const [c, s] of Object.entries(PAIRS)) {
    const stem = stems && stems[s];
    const row = { stem: s, notes: ch[c].length, notesPerSec: r2(ch[c].length / an.duration) };
    out.channels[c] = row;
    if (!stem) continue;
    const lv = beatLevels(stem, edges);
    const act = activeBeats(lv);
    row.stemLevelDb = r2(db(meanSq(stem)) - db(mixLevel));
    row.levelDb = ch[c].length && row.stemLevelDb > -30 ? r2(db(meanSq(renderOnly([c]))) - db(coverAll) - row.stemLevelDb) : null;
    {
      const on = onsets(stem), st = ch[c].map((n) => n.start);
      if (on.length >= 10 && st.length >= 10) {
        const hit = (sh) => st.filter((t) => nearest(on, t + sh) <= 0.05).length / st.length;
        row.onTime = r2(hit(0));
        row.onTimeChance = r2((hit(0.25) + hit(-0.25)) / 2);
        const d = st.map((t) => signedNearest(on, t)).filter((x) => Math.abs(x) < 0.25).sort((x, y) => x - y);
        row.offsetMs = d.length ? Math.round(1000 * d[Math.floor(d.length / 2)]) : null;
      }
    }
    if (c === 'noise') {
      const ref = onsets(stem), est = ch.noise.map((n) => n.start);
      row.hitsPerSec = row.notesPerSec;
      row.stemOnsetsPerSec = r2(ref.length / an.duration);
      row.onsetF1 = ref.length ? r2(drumScores(ref.map((t) => [t, 'x']), est.map((t) => [t, 'x'])).any) : null;
      continue;
    }
    const cv = channelChroma(ch[c], edges);
    const sc = beatSyncChroma(mono22(stem), edges.slice(1, -1), an.tuning);
    let nAct = 0, covered = 0, inTop = 0, total = 0, main = 0, nMain = 0, sounding = 0, silent = 0;
    for (let i = 0; i < cv.length; i++) {
      const plays = cv[i].some((x) => x > 0);
      if (plays) { sounding++; if (!act[i]) silent++; }
      if (!act[i]) continue;
      nAct++;
      if (!plays) continue;
      covered++;
      const col = sc[Math.min(i, sc.length - 1)];
      const order = [...col.keys()].sort((a, b) => col[b] - col[a]);
      const top = new Set(order.slice(0, 3));
      for (let k = 0; k < 12; k++) { total += cv[i][k]; if (top.has(k)) inTop += cv[i][k]; }
      nMain++;
      if (cv[i].indexOf(Math.max(...cv[i])) === order[0]) main++;
    }
    Object.assign(row, {
      coverage: nAct ? r2(covered / nAct) : null,
      inTop3: total ? r2(inTop / total) : null,
      mainPitch: nMain ? r2(main / nMain) : null,
      overSilence: sounding ? r2(silent / sounding) : null,
    });
    if (c === 'pulse1' && ch.pulse1.length) {
      const lead = [...ch.pulse1].sort((a, b) => a.start - b.start);
      row.shortNotes = r2(lead.filter((n) => n.end - n.start < 0.12).length / lead.length);
      let steps = 0, big = 0;
      for (let i = 0; i + 1 < lead.length; i++) {
        if (lead[i + 1].start - lead[i].end > 0.3) continue; // a new phrase
        steps++;
        if (Math.abs(lead[i + 1].pitch - lead[i].pitch) > 7) big++;
      }
      row.bigLeaps = steps ? r2(big / steps) : null;
    }
    const roles = {};
    for (const n of ch[c]) { const k = n.instrument || 'note'; roles[k] = (roles[k] || 0) + (n.end - n.start); }
    row.timeByRole = Object.fromEntries(Object.entries(roles).map(([k, t]) => [k, r2(t / an.duration)]));
  }
  return out;
}

const COLS = [
  ['pulse1', ['coverage', 'inTop3', 'onTime', 'onTimeChance', 'offsetMs', 'shortNotes', 'bigLeaps']],
  ['pulse2', ['coverage', 'inTop3', 'mainPitch', 'onTime', 'onTimeChance', 'offsetMs']],
  ['triangle', ['coverage', 'inTop3', 'mainPitch', 'onTime', 'onTimeChance', 'offsetMs']],
  ['noise', ['hitsPerSec', 'stemOnsetsPerSec', 'onsetF1', 'offsetMs']],
];

/** Markdown table, one row per song plus the mean. rows: [{name, diag}] */
export function diagnoseTable(rows) {
  const head = ['song', ...COLS.flatMap(([c, ks]) => ks.map((k) => `${c} ${k}`))];
  const lines = [`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`];
  const fmt = (v) => (v === null || v === undefined ? '–' : String(v));
  for (const r of rows) lines.push(`| ${r.name} | ${COLS.flatMap(([c, ks]) => ks.map((k) => fmt(r.diag.channels[c]?.[k]))).join(' | ')} |`);
  const means = COLS.flatMap(([c, ks]) => ks.map((k) => {
    const v = rows.map((r) => r.diag.channels[c]?.[k]).filter((x) => typeof x === 'number');
    return v.length ? r2(v.reduce((a, b) => a + b, 0) / v.length) : null;
  }));
  lines.push(`| **mean** | ${means.map(fmt).join(' | ')} |`);
  return lines.join('\n');
}

async function main() {
  const { values: a, positionals } = parseArgs({ allowPositionals: true, options: { out: { type: 'string' }, separation: { type: 'string', default: 'demucs' } } });
  if (!positionals.length) { console.error('usage: node eval/diagnose.js song.mp3 [song2 | folder ...] [--out DIR]'); process.exit(2); }
  const { setupNode, loadAudio, stemKey, loadCachedStems, saveCachedStems } = await import('../lib/node/index.js');
  const { prepare, render } = await import('../lib/pipeline.js');
  const { scoreReal } = await import('./run_eval.js');
  await setupNode();
  const AUDIO = ['.wav', '.mp3', '.flac', '.ogg', '.opus'];
  const files = positionals.flatMap((p) => (statSync(p).isDirectory() ? readdirSync(p).filter((f) => AUDIO.includes(extname(f).toLowerCase())).sort().map((f) => join(p, f)) : [p]));
  if (a.out) mkdirSync(a.out, { recursive: true });
  const rows = [];
  for (const f of files) {
    const name = basename(f, extname(f));
    const mix = await loadAudio(f);
    const key = a.separation === 'demucs' ? stemKey(mix) : null;
    const stems = key ? loadCachedStems(key) : null;
    const prep = await prepare(mix, { separation: a.separation, stems, onStems: (st) => key && saveCachedStems(key, st) });
    const res = { ...render(prep, {}), prep };
    const diag = diagnose(res);
    const score = await scoreReal(res);
    rows.push({ name, diag, score: score.score });
    if (a.out) writeFileSync(join(a.out, `diagnose_${name}.json`), JSON.stringify({ name, score: score.score, parts: score.parts, ...diag }, null, 1));
    console.error(`${name}: score ${score.score.toFixed(1)}`);
  }
  const md = diagnoseTable(rows);
  if (a.out) writeFileSync(join(a.out, 'diagnose.md'), md + '\n');
  console.log(md);
}

if (import.meta.url === `file://${process.argv[1]}`) await main();
