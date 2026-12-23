#!/usr/bin/env node
// chiptune song.mp3                 -> song_chiptune.mp3 (+ .mid)
// chiptune song.mp3 -o cover.wav --preset nes-stereo
import { parseArgs } from 'node:util';
import { existsSync, writeFileSync, mkdirSync, readFileSync } from 'node:fs';
import { basename, dirname, extname, join, resolve } from 'node:path';
import { setupNode, loadAudio, saveAudio, hasFfmpeg, stemKey, loadCachedStems, saveCachedStems, findModel, modelCacheDir } from '../lib/node/index.js';
import { downloadModel } from '../lib/node/download.js';
import { prepare, render, describe, arrangementToJson } from '../lib/pipeline.js';
import { PRESETS } from '../lib/synth/presets.js';
import { TUNABLE_DEFAULTS } from '../lib/tunables.js';
import { DEMUCS_MODEL } from '../lib/separation/demucs.js';

const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)));

const HELP = `Turn any song into an NES-style chiptune cover.

usage: chiptune <input> [options]

  -o, --output PATH      output audio (.mp3, .wav, .flac, .ogg); default <input>_chiptune.mp3
      --midi PATH        where to write the MIDI file (default: next to the output)
      --no-midi          do not write a MIDI file
      --json PATH        write the arrangement (notes, chords, tempo, key) as JSON
      --stems DIR        also save the separated stems as WAV files
      --preset NAME      sound preset: ${Object.keys(PRESETS).sort().join(', ')} (default nes)
      --tempo BPM        override the detected tempo
      --start SEC        start this many seconds into the song
      --duration SEC     only convert this many seconds
      --separation MODE  demucs (default), hpss (fast and rough, no model needed) or none
      --harmony MODE     pulse 2: auto (default), arp, counter, echo, off
      --arp-rhythm MODE  how often arpeggios restart: beat (default), bar, chord
      --grid N           grid steps per beat (4 = 16th notes, 3 = triplets)
      --no-drums         leave the noise channel empty
      --no-cache         do not cache separated stems
  sound settings (defaults leave the preset as it is):
      --lead-volume X --harmony-volume X --bass-volume X --drums-volume X   (0-1.5)
      --vibrato X        vibrato depth multiplier
      --arp-speed N      frames per arpeggio note (1 = fastest, default 2)
      --lead-duty N      lead duty cycle 0-3 (12.5/25/50/75 %)
      --harmony-duty N   harmony duty cycle 0-3
      --stereo-width X   scale the preset's panning
  -q, --quiet
      --version
`;

const { values: a, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    output: { type: 'string', short: 'o' }, midi: { type: 'string' }, 'no-midi': { type: 'boolean' }, json: { type: 'string' },
    stems: { type: 'string' }, preset: { type: 'string', default: 'nes' }, tempo: { type: 'string' }, start: { type: 'string' },
    duration: { type: 'string' }, separation: { type: 'string', default: 'demucs' }, harmony: { type: 'string', default: 'auto' },
    'arp-rhythm': { type: 'string', default: 'beat' }, grid: { type: 'string', default: '4' }, 'no-drums': { type: 'boolean' },
    'no-cache': { type: 'boolean' }, quiet: { type: 'boolean', short: 'q' }, version: { type: 'boolean' }, help: { type: 'boolean', short: 'h' },
    'lead-volume': { type: 'string' }, 'harmony-volume': { type: 'string' }, 'bass-volume': { type: 'string' }, 'drums-volume': { type: 'string' },
    vibrato: { type: 'string' }, 'arp-speed': { type: 'string' }, 'lead-duty': { type: 'string' }, 'harmony-duty': { type: 'string' },
    'stereo-width': { type: 'string' },
  },
});

if (a.version) { console.log(`chiptune-converter ${pkg.version}`); process.exit(0); }
if (a.help || !positionals.length) { process.stdout.write(HELP); process.exit(a.help ? 0 : 2); }
const input = positionals[0];
if (!existsSync(input)) { console.error(`error: ${input} not found`); process.exit(2); }
const log = (...m) => { if (!a.quiet) console.error(...m); };
const num = (v) => (v === undefined ? undefined : Number(v));

if (!PRESETS[a.preset]) { console.error(`error: unknown preset ${a.preset}`); process.exit(2); }
if (a.separation === 'demucs' && !findModel(DEMUCS_MODEL)) {
  // first use: fetch the separation model from the demo site into the user cache
  const dir = modelCacheDir();
  log(`Downloading the separation model (about 175 MB, only once) into ${dir}`);
  let last = -1;
  try {
    await downloadModel(DEMUCS_MODEL, dir, {
      onProgress: (got, total) => {
        const pct = total ? Math.floor((100 * got) / total) : -1;
        if (pct !== last && pct % 10 === 0) { last = pct; log(`  ${pct} %`); }
      },
    });
  } catch (e) {
    console.error(`error: could not download the separation model: ${e.message}`);
    console.error('Try again, use --separation hpss (no model, rougher), or put htdemucs.onnx in $CHIPTUNE_MODELS.');
    process.exit(2);
  }
}

await setupNode();
const t0 = Date.now();
const mix = await loadAudio(input, { start: num(a.start) || 0, duration: num(a.duration) || null });
let stems = null, key = null;
if (a.separation === 'demucs' && !a['no-cache']) {
  key = stemKey(mix);
  stems = loadCachedStems(key);
  if (stems) log('using cached stems');
}
let lastStage = '';
const prep = await prepare(mix, {
  separation: a.separation,
  tempo: num(a.tempo) || null,
  stems,
  onStems: (s) => { if (key) saveCachedStems(key, s); },
  onProgress: ({ stage, progress }) => {
    if (a.quiet) return;
    if (stage === 'separate') process.stderr.write(`\rseparating stems ${(progress * 100).toFixed(0)}%`);
    else if (stage !== lastStage) process.stderr.write(`${lastStage === 'separate' ? '\n' : ''}${stage.replace('transcribe:', 'transcribing ')}\n`);
    lastStage = stage;
  },
});
const tunables = {};
const tmap = { 'lead-volume': 'leadVolume', 'harmony-volume': 'harmonyVolume', 'bass-volume': 'bassVolume', 'drums-volume': 'drumsVolume', vibrato: 'vibrato', 'arp-speed': 'arpSpeed', 'lead-duty': 'leadDuty', 'harmony-duty': 'harmonyDuty', 'stereo-width': 'stereoWidth' };
for (const [flag, k] of Object.entries(tmap)) if (a[flag] !== undefined) tunables[k] = Number(a[flag]);
void TUNABLE_DEFAULTS;
const res = render(prep, {
  preset: a.preset,
  arrange: { subdivisions: Number(a.grid), harmony: a.harmony, arpRhythm: a['arp-rhythm'], drums: !a['no-drums'] },
  tunables,
});

const base = join(dirname(resolve(input)), basename(input, extname(input)) + '_chiptune');
const out = a.output || base + ".mp3";
await saveAudio(out, res.audio);
const written = [out];
if (!a['no-midi']) {
  const m = a.midi || out.slice(0, out.length - extname(out).length) + '.mid';
  writeFileSync(m, res.midi);
  written.push(m);
}
if (a.json) { writeFileSync(a.json, arrangementToJson(res.arrangement)); written.push(a.json); }
if (a.stems && prep.stems) {
  mkdirSync(a.stems, { recursive: true });
  for (const [name, y] of Object.entries(prep.stems)) { const p = join(a.stems, name + ".wav"); await saveAudio(p, y); written.push(p); }
}
const counts = Object.entries(res.arrangement.channels).map(([k, v]) => `${k} ${v.length}`).join(', ');
log(`${describe(res.arrangement.analysis)}; notes: ${counts} (${((Date.now() - t0) / 1000).toFixed(1)} s)`);
for (const w of written) log(`wrote ${w}`);
