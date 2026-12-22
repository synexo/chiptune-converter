// Synthetic test songs with exact ground truth (port of eval/synthsongs.py).
//
// The notes are generated with a port of Python's random module, so the songs'
// notes, chords, tempo and key are identical to the Python generator's.  Audio
// is rendered with SpessaSynth (Apache-2.0) and a General MIDI SoundFont
// (GeneralUser GS), plus a little reverb and humanised timing.
//
//   node eval/synthsongs.js --sf2 GeneralUser-GS.sf2 --out eval/data/synthetic [--only synth_pop ...]

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { PyRandom, crc32 } from './pyrandom.js';
import { encodeWav } from '../lib/audio/wav.js';
import { FFT, nextPow2 } from '../lib/dsp/fft.js';

const SR = 44100;

export const PROGS = {
  pop: [[0, 'maj'], [7, 'maj'], [9, 'min'], [5, 'maj']],
  pop_minor: [[0, 'min'], [8, 'maj'], [3, 'maj'], [10, 'maj']],
  rock: [[0, 'maj'], [5, 'maj'], [7, 'maj'], [5, 'maj']],
  jazz: [[2, 'min7'], [7, '7'], [0, 'maj7'], [9, 'min7']],
  blues: [[0, '7'], [0, '7'], [5, '7'], [0, '7'], [7, '7'], [5, '7'], [0, '7'], [7, '7']],
  funk: [[0, 'min7'], [0, 'min7'], [5, '7'], [5, '7']],
  reggae: [[0, 'maj'], [5, 'maj'], [0, 'maj'], [7, 'maj']],
  ballad: [[0, 'maj'], [9, 'min'], [5, 'maj'], [7, 'maj']],
  folk: [[0, 'maj'], [5, 'maj'], [0, 'maj'], [7, 'maj']],
  metal: [[0, 'min'], [8, 'maj'], [10, 'maj'], [7, 'maj']],
  edm: [[9, 'min'], [5, 'maj'], [0, 'maj'], [7, 'maj']],
  waltz: [[0, 'maj'], [7, '7'], [7, '7'], [0, 'maj']],
  bossa: [[0, 'maj7'], [2, 'min7'], [7, '7'], [0, 'maj7']],
};
const QUAL = { maj: [0, 4, 7], min: [0, 3, 7], 7: [0, 4, 7, 10], min7: [0, 3, 7, 10], maj7: [0, 4, 7, 11] };
const P = { piano: 0, epiano: 4, organ: 16, nylon: 24, steel: 25, clean_gt: 27, mute_gt: 28, overdrive: 29, dist: 30,
  ac_bass: 32, fing_bass: 33, pick_bass: 34, fretless: 35, slap: 36, synbass: 38, strings: 48, choir: 52,
  voice: 53, trumpet: 56, sax: 65, alto: 65, tenor: 66, flute: 73, whistle: 78, sq_lead: 80, saw_lead: 81,
  pad: 89, violin: 40, clarinet: 71, harmonica: 22, accordion: 21 };
const R = (r) => ({ lead_style: 'song', meter: 4, swing: 0.0, bars: 16, lead_octave: 5, seed: 0, ...r });

export const RECIPES = [
  R({ name: "synth_pop", genre: "pop", prog: "pop", bpm: 112, tonic: 2, mode: "major", lead: P.voice, comp: P.epiano, bass: P.fing_bass, drums: "pop", comp_style: "stabs8", bass_style: "eighths", lead_octave: 5 }),
  R({ name: "synth_rock", genre: "rock", prog: "rock", bpm: 128, tonic: 4, mode: "major", lead: P.overdrive, comp: P.dist, bass: P.pick_bass, drums: "rock", comp_style: "power8", bass_style: "eighths", lead_octave: 5 }),
  R({ name: "synth_metal", genre: "metal", prog: "metal", bpm: 150, tonic: 4, mode: "minor", lead: P.dist, comp: P.dist, bass: P.pick_bass, drums: "metal", comp_style: "power16", bass_style: "sixteenths", lead_octave: 5 }),
  R({ name: "synth_edm", genre: "electronic", prog: "edm", bpm: 124, tonic: 9, mode: "minor", lead: P.saw_lead, comp: P.pad, bass: P.synbass, drums: "edm", comp_style: "pad", bass_style: "offbeat", lead_octave: 5 }),
  R({ name: "synth_hiphop", genre: "hip-hop", prog: "pop_minor", bpm: 90, tonic: 1, mode: "minor", lead: P.epiano, comp: P.strings, bass: P.synbass, drums: "hiphop", comp_style: "pad", bass_style: "hiphop", swing: 0.12, lead_octave: 5 }),
  R({ name: "synth_jazz", genre: "jazz", prog: "jazz", bpm: 132, tonic: 5, mode: "major", lead: P.tenor, comp: P.piano, bass: P.ac_bass, drums: "jazz", comp_style: "comp_jazz", bass_style: "walking", swing: 0.33, lead_octave: 4 }),
  R({ name: "synth_funk", genre: "funk", prog: "funk", bpm: 104, tonic: 7, mode: "minor", lead: P.clean_gt, comp: P.epiano, bass: P.slap, drums: "funk", comp_style: "funk16", bass_style: "funk", lead_octave: 5 }),
  R({ name: "synth_reggae", genre: "reggae", prog: "reggae", bpm: 76, tonic: 7, mode: "major", lead: P.voice, comp: P.organ, bass: P.fing_bass, drums: "reggae", comp_style: "skank", bass_style: "reggae", lead_octave: 5 }),
  R({ name: "synth_ballad", genre: "ballad", prog: "ballad", bpm: 72, tonic: 0, mode: "major", lead: P.violin, comp: P.piano, bass: P.fretless, drums: "ballad", comp_style: "arpeggio", bass_style: "whole", lead_octave: 5 }),
  R({ name: "synth_folk", genre: "folk/country", prog: "folk", bpm: 100, tonic: 7, mode: "major", lead: P.harmonica, comp: P.steel, bass: P.ac_bass, drums: "country", comp_style: "strum", bass_style: "rootfifth", lead_octave: 5 }),
  R({ name: "synth_waltz", genre: "classical/waltz", prog: "waltz", bpm: 150, tonic: 5, mode: "major", lead: P.flute, comp: P.strings, bass: P.ac_bass, drums: "none", comp_style: "waltz", bass_style: "waltz", meter: 3, lead_octave: 5 }),
  R({ name: "synth_bossa", genre: "latin", prog: "bossa", bpm: 120, tonic: 3, mode: "major", lead: P.sax, comp: P.nylon, bass: P.ac_bass, drums: "bossa", comp_style: "bossa", bass_style: "bossa", lead_octave: 5 }),
  R({ name: "synth_blues", genre: "blues", prog: "blues", bpm: 96, tonic: 9, mode: "major", lead: P.trumpet, comp: P.piano, bass: P.ac_bass, drums: "shuffle", comp_style: "stabs4", bass_style: "walking", swing: 0.33, bars: 16, lead_octave: 4 }),
  R({ name: "synth_pop_female", genre: "pop", prog: "pop", bpm: 96, tonic: 8, mode: "major", lead: P.choir, comp: P.clean_gt, bass: P.fing_bass, drums: "pop", comp_style: "strum", bass_style: "eighths", lead_octave: 5, seed: 3 }),];

const mod = (a, n) => ((a % n) + n) % n;

function chordAt(rec, bar) {
  const prog = PROGS[rec.prog];
  const [deg, q] = prog[bar % prog.length];
  return [(rec.tonic + deg) % 12, q];
}

function scaleOf(rec) {
  const s = rec.mode === 'major' ? [0, 2, 4, 5, 7, 9, 11] : [0, 2, 3, 5, 7, 8, 10];
  return s.map((x) => (rec.tonic + x) % 12);
}

function nearest(pcs, target, lo, hi) {
  let best = null;
  for (let m = lo; m <= hi; m++) if (pcs.includes(mod(m, 12)) && (best === null || Math.abs(m - target) < Math.abs(best - target))) best = m;
  return best;
}

const GM_KIT = { kick: 36, snare: 38, hat: 42, open_hat: 46, crash: 49, ride: 51, rim: 37 };

function drumsFor(rec, t0, sw, rnd) {
  const st = rec.drums;
  const hits = [];
  const add = (b, kind, v = 100) => hits.push([t0 + sw(b), t0 + sw(b) + 0.1, kind, v + rnd.randint(-10, 10)]);
  if (['pop', 'rock', 'country', 'ballad'].includes(st)) {
    for (let b = 0; b < 4; b++) { add(b, 'hat', 70); if (st !== 'ballad') add(b + 0.5, 'hat', 60); }
    add(0, 'kick'); add(2, 'kick');
    if (st === 'rock') add(2.5, 'kick');
    if (st === 'pop') add(1.5, 'kick', 85);
    add(1, 'snare'); add(3, 'snare');
  } else if (st === 'metal') {
    for (let i = 0; i < 8; i++) { add(i * 0.5, 'kick', 95); add(i * 0.5, 'hat', 70); }
    add(1, 'snare'); add(3, 'snare');
  } else if (st === 'edm') {
    for (let b = 0; b < 4; b++) { add(b, 'kick', 110); add(b + 0.5, 'open_hat', 65); }
    add(1, 'snare', 90); add(3, 'snare', 90);
  } else if (st === 'hiphop') {
    add(0, 'kick'); add(1.75, 'kick', 85); add(2.5, 'kick');
    add(1, 'snare'); add(3, 'snare');
    for (let i = 0; i < 8; i++) add(i * 0.5, 'hat', 60);
  } else if (st === 'jazz' || st === 'shuffle') {
    const c = st === 'jazz' ? 'ride' : 'hat';
    for (let b = 0; b < 4; b++) add(b, c, 70);
    add(1.5, c, 60); add(3.5, c, 60);
    if (st === 'jazz') { add(1, 'hat', 50); add(3, 'hat', 50); add(0, 'kick', 60); } else { add(0, 'kick'); add(2, 'kick'); add(1, 'snare'); add(3, 'snare'); }
  } else if (st === 'funk') {
    add(0, 'kick'); add(0.75, 'kick', 80); add(2.25, 'kick', 85); add(2.5, 'kick');
    add(1, 'snare'); add(3, 'snare'); add(3.75, 'snare', 60);
    for (let i = 0; i < 16; i++) add(i * 0.25, 'hat', i % 2 ? 55 : 70);
  } else if (st === 'reggae') {
    add(2, 'kick'); add(2, 'rim', 90);
    for (let i = 0; i < 8; i++) add(i * 0.5, 'hat', 55);
  } else if (st === 'bossa') {
    for (const b of [0, 1.5, 2, 3.5]) add(b, 'kick', 70);
    for (const b of [0, 0.75, 1.5, 2.5, 3.25]) add(b, 'rim', 70);
    for (let i = 0; i < 8; i++) add(i * 0.5, 'hat', 50);
  }
  return hits;
}

export function genSong(rec) {
  const rnd = new PyRandom(crc32(rec.name) + rec.seed);
  const beat = 60.0 / rec.bpm, barLen = beat * rec.meter;
  const notes = { melody: [], bass: [], comp: [], drums: [] };
  const chords = [];
  const sw = (tb) => {
    const frac = tb % 1.0;
    if (rec.swing && Math.abs(frac - 0.5) < 1e-6) tb += rec.swing * 0.5;
    return tb * beat;
  };
  const scale = scaleOf(rec);
  const leadCenter = 12 * (rec.lead_octave + 1) + rec.tonic + 4;
  let prev = leadCenter;
  const motifs4 = [
    [[0, 1], [1, 0.5], [1.5, 0.5], [2, 1.5], [3.5, 0.5]],
    [[0, 0.5], [0.5, 0.5], [1, 1], [2, 0.5], [2.5, 0.5], [3, 1]],
    [[0, 1.5], [1.5, 0.5], [2, 2]],
    [[0.5, 0.5], [1, 0.5], [1.5, 1], [2.5, 0.5], [3, 1]],
    [[0, 0.75], [0.75, 0.75], [1.5, 0.5], [2, 1], [3, 0.5], [3.5, 0.5]],
  ];
  const motifs3 = [[[0, 1], [1, 1], [2, 1]], [[0, 2], [2, 1]], [[0, 1.5], [1.5, 0.5], [2, 1]]];
  const motifs = rec.meter === 3 ? motifs3 : motifs4;
  const phrase = [0, 1, 2, 3].map(() => rnd.randrange(motifs.length));
  const restBars = new Set(rnd.sample([...Array(rec.bars).keys()], Math.max(1, Math.floor(rec.bars / 8))));
  for (let bar = 0; bar < rec.bars; bar++) {
    const t0 = bar * barLen;
    const [root, q] = chordAt(rec, bar);
    const ivs = QUAL[q];
    const chordPcs = ivs.map((i) => (root + i) % 12);
    chords.push([t0, t0 + barLen, root, q]);
    if (!restBars.has(bar)) {
      for (const [b, d] of motifs[phrase[bar % 4]]) {
        const strong = b % 1.0 === 0;
        const pcs = strong || rnd.random() < 0.5 ? chordPcs : scale;
        const step = rnd.choice([-4, -3, -2, -1, 1, 2, 3, 4, 0]);
        let target = prev + step;
        target = Math.min(Math.max(target, leadCenter - 8), leadCenter + 9);
        const p = nearest(pcs, target, leadCenter - 10, leadCenter + 11);
        prev = p;
        notes.melody.push([t0 + sw(b), t0 + sw(b + d) - 0.03, p, rnd.randint(85, 115)]);
      }
    }
    let broot = 36 + mod(root, 12);
    if (broot > 47) broot -= 12;
    const fifth = broot + 7;
    const bs = rec.bass_style;
    let pat = [];
    if (bs === 'eighths') pat = Array.from({ length: rec.meter * 2 }, (_, i) => [i * 0.5, 0.45, broot]);
    else if (bs === 'sixteenths') pat = Array.from({ length: 16 }, (_, i) => [i * 0.25, 0.22, broot]);
    else if (bs === 'offbeat') pat = Array.from({ length: rec.meter }, (_, i) => [i + 0.5, 0.45, broot]);
    else if (bs === 'hiphop') pat = [[0, 0.75, broot], [1.5, 0.5, broot], [2.5, 0.5, broot + (rec.mode === 'minor' ? 3 : 4)], [3, 0.75, broot]];
    else if (bs === 'walking') {
      const walk = [broot, broot + (q.includes('min') ? 3 : 4), broot + 7, broot + rnd.choice([9, 10, 5])];
      pat = Array.from({ length: rec.meter }, (_, i) => [i, 0.9, walk[i % 4]]);
    } else if (bs === 'funk') pat = [[0, 0.25, broot], [0.75, 0.25, broot + 12], [1.5, 0.25, broot], [2, 0.5, broot + 10], [3, 0.25, broot], [3.5, 0.25, broot + 7]];
    else if (bs === 'reggae') pat = [[0.5, 0.5, broot], [1.5, 0.5, broot + 7], [2.5, 1.0, broot]];
    else if (bs === 'whole') pat = [[0, rec.meter - 0.1, broot]];
    else if (bs === 'rootfifth') pat = [[0, 0.9, broot], [2, 0.9, fifth > 50 ? fifth - 12 : fifth]];
    else if (bs === 'waltz') pat = [[0, 0.9, broot]];
    else if (bs === 'bossa') pat = [[0, 1.4, broot], [1.5, 0.4, fifth - 12], [2, 1.4, fifth - 12], [3.5, 0.4, broot]];
    for (const [b, d, p] of pat) notes.bass.push([t0 + sw(b), t0 + sw(b + d) - 0.02, p, rnd.randint(90, 115)]);

    let base = 12 * 4 + root;
    if (base > 57) base -= 12;
    let voicing = ivs.map((i) => base + i);
    const cs = rec.comp_style;
    let hits = [];
    if (cs === 'stabs8') hits = [0.5, 1.5, 2.5, 3.5].map((b) => [b, 0.35]);
    else if (cs === 'stabs4') hits = Array.from({ length: rec.meter }, (_, b) => [b, 0.6]);
    else if (cs === 'power8') { voicing = [base, base + 7, base + 12]; hits = Array.from({ length: 8 }, (_, i) => [i * 0.5, 0.45]); }
    else if (cs === 'power16') { voicing = [base - 12, base - 5, base]; hits = Array.from({ length: 16 }, (_, i) => [i * 0.25, 0.22]); }
    else if (cs === 'pad') hits = [[0, rec.meter - 0.05]];
    else if (cs === 'comp_jazz') hits = [[0.5 + rnd.choice([0, 1]), 0.4], [2.5, 0.4]];
    else if (cs === 'funk16') hits = [0.25, 0.75, 1.25, 2.5, 2.75, 3.25].map((b) => [b, 0.15]);
    else if (cs === 'skank') hits = [0, 1, 2, 3].map((b) => [b + 0.5, 0.3]);
    else if (cs === 'arpeggio') {
      const arp = [...voicing, voicing[0] + 12, voicing[1] + 12];
      for (let k = 0; k < 8; k++) notes.comp.push([t0 + sw(k * 0.5), t0 + sw(k * 0.5 + 0.9), arp[k % arp.length], 70]);
    } else if (cs === 'strum') hits = [[0, 0.9], [1, 0.4], [1.5, 0.4], [2.5, 0.4], [3, 0.9]];
    else if (cs === 'waltz') hits = [[1, 0.8], [2, 0.8]];
    else if (cs === 'bossa') hits = [0, 1.5, 2.5, 3.0].map((b) => [b, 0.4]);
    for (const [b, d] of hits) for (const p of voicing) notes.comp.push([t0 + sw(b), t0 + sw(b + d), p, rnd.randint(60, 80)]);
    notes.drums.push(...drumsFor(rec, t0, sw, rnd));
  }
  for (const k of Object.keys(notes)) {
    const jitter = k !== 'drums' ? 0.006 : 0.004;
    notes[k] = notes[k].map(([s, e, p, v]) => {
      const s2 = Math.max(0.0, s + rnd.gauss(0, jitter));
      const e2 = Math.max(s + 0.04, e + rnd.gauss(0, jitter));
      return [s2, e2, p, v];
    });
  }
  const duration = rec.bars * barLen + 1.0;
  const beats = Array.from({ length: Math.trunc(rec.bars * rec.meter) + 1 }, (_, i) => i * beat);
  return { notes, chords, duration, beats, tempo: rec.bpm, key: [rec.tonic, rec.mode], meter: rec.meter };
}

/** Linear convolution of x with h (overlap-add FFT), first x.length samples. */
function fftConvolve(x, h) {
  const N = nextPow2(2 * h.length), L = N - h.length + 1;
  const fft = FFT.get(N);
  const Hr = new Float64Array(N), Hi = new Float64Array(N);
  Hr.set(h);
  fft.transform(Hr, Hi);
  const y = new Float64Array(x.length + h.length);
  const br = new Float64Array(N), bi = new Float64Array(N);
  for (let o = 0; o < x.length; o += L) {
    br.fill(0); bi.fill(0);
    for (let i = 0; i < L && o + i < x.length; i++) br[i] = x[o + i];
    fft.transform(br, bi);
    for (let k = 0; k < N; k++) { const r = br[k] * Hr[k] - bi[k] * Hi[k]; bi[k] = br[k] * Hi[k] + bi[k] * Hr[k]; br[k] = r; }
    fft.transform(br, bi, true);
    for (let i = 0; i < N && o + i < y.length; i++) y[o + i] += br[i] / N;
  }
  return y.subarray(0, x.length);
}

function reverb([L, R], amount, seed = 1) {
  const rnd = new PyRandom(seed);
  const n = Math.trunc(1.6 * SR), fade = Math.trunc(0.02 * SR);
  const out = [];
  for (const x of [L, R]) {
    const ir = new Float64Array(n);
    let e = 0;
    for (let i = 0; i < n; i++) {
      ir[i] = rnd.gauss(0, 1) * Math.exp(-(i / SR) / 0.45) * (i < fade ? i / (fade - 1) : 1);
      e += ir[i] * ir[i];
    }
    for (let i = 0; i < n; i++) ir[i] /= Math.sqrt(e);
    const wet = fftConvolve(x, ir);
    out.push(Float32Array.from(x, (v, i) => (1 - amount) * v + amount * wet[i]));
  }
  return out;
}

export async function render(song, rec, sf2Bytes, reverbAmount = 0.18) {
  const { SpessaSynthProcessor, SoundBankLoader } = await import('spessasynth_core');
  const synth = new SpessaSynthProcessor(SR, { effectsEnabled: false });
  synth.soundBankManager.addSoundBank(SoundBankLoader.fromArrayBuffer(sf2Bytes.buffer.slice(sf2Bytes.byteOffset, sf2Bytes.byteOffset + sf2Bytes.byteLength)), 'gm');
  await synth.ready;
  const chans = { melody: [0, rec.lead], comp: [1, rec.comp], bass: [2, rec.bass] };
  for (const [ch, prog] of Object.values(chans)) synth.programChange(ch, prog);
  const gains = { melody: 1.0, comp: 0.7, bass: 0.95, drums: 0.85 };
  const ev = [];
  for (const [k, lst] of Object.entries(song.notes)) {
    for (const [s, e, p, v] of lst) {
      const ch = k === 'drums' ? 9 : chans[k][0];
      const key = k === 'drums' ? GM_KIT[p] : Math.trunc(p);
      const vel = Math.trunc(Math.min(127, Math.max(1, v * gains[k])));
      ev.push([s, 1, ch, key, vel], [e, 0, ch, key, 0]);
    }
  }
  ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const nTotal = Math.trunc(song.duration * SR);
  const L = new Float32Array(nTotal), Rr = new Float32Array(nTotal);
  let pos = 0;
  const gen = (to) => {
    while (pos < to) { const c = Math.min(128, to - pos); synth.process(L, Rr, pos, c); pos += c; }
  };
  for (const [t, on, ch, key, vel] of ev) {
    gen(Math.min(nTotal, Math.trunc(t * SR)));
    if (on) synth.noteOn(ch, key, vel); else synth.noteOff(ch, key);
  }
  gen(nTotal);
  let out = [L, Rr];
  if (reverbAmount) out = reverb(out, reverbAmount);
  let pk = 1e-9;
  for (const c of out) for (const v of c) pk = Math.max(pk, Math.abs(v));
  return out.map((c) => Float32Array.from(c, (v) => (v * 0.9) / pk));
}

export async function build(outDir, sf2Path, names = null) {
  mkdirSync(outDir, { recursive: true });
  const sf2 = readFileSync(sf2Path);
  const made = [];
  for (const rec of RECIPES) {
    if (names && names.length && !names.includes(rec.name)) continue;
    const song = genSong(rec);
    const y = await render(song, rec, sf2);
    writeFileSync(join(outDir, rec.name + '.wav'), encodeWav(y, SR));
    writeFileSync(join(outDir, rec.name + '.json'), JSON.stringify({ ...song, genre: rec.genre, name: rec.name }));
    made.push(rec.name);
    console.log('made', rec.name);
  }
  return made;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const { values: a, positionals } = parseArgs({ allowPositionals: true, options: { out: { type: 'string', default: 'eval/data/synthetic' }, sf2: { type: 'string' }, only: { type: 'string', multiple: true } } });
  if (!a.sf2) { console.error('usage: node eval/synthsongs.js --sf2 GeneralUser-GS.sf2 [--out DIR] [--only NAME ...]'); process.exit(2); }
  await build(a.out, a.sf2, [...(a.only || []), ...positionals]);
}
