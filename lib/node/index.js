// Node host: ONNX Runtime for Node, model files, audio file reading/writing,
// and the stem cache.

import { readFileSync, writeFileSync, existsSync, mkdirSync, statSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { homedir } from 'node:os';
import { join, dirname, extname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setRuntime } from '../models/runtime.js';
import { encodeWav } from '../audio/wav.js';
import { decodeAudio } from '../audio/decode.js';
import { lameEncode } from '../audio/lame.js';
import { setMp3Encoder } from '../audio/mp3.js';
import { resample } from '../dsp/resample.js';

const HERE = dirname(fileURLToPath(import.meta.url));
export const PACKAGE_MODELS = resolve(HERE, '..', '..', 'models');

export function cacheDir() {
  const d = process.env.CHIPTUNE_CACHE || join(homedir(), '.cache', 'chiptune-converter');
  mkdirSync(d, { recursive: true });
  return d;
}

export function modelSearchPath() {
  return [process.env.CHIPTUNE_MODELS, PACKAGE_MODELS, modelCacheDir()].filter(Boolean);
}

/** Where a downloaded model is stored (the user cache). */
export function modelCacheDir() {
  return join(cacheDir(), 'models');
}

export function findModel(name) {
  for (const d of modelSearchPath()) {
    const p = join(d, name);
    if (existsSync(p)) return p;
  }
  return null;
}

let ready = false;
export async function setupNode() {
  if (ready) return;
  const ort = await import('onnxruntime-node');
  setRuntime({
    ort: ort.default || ort,
    loadModel: async (name) => {
      const p = findModel(name);
      if (!p) throw new Error(`model ${name} not found (looked in ${modelSearchPath().join(', ')})`);
      return readFileSync(p);
    },
    sessionOptions: { graphOptimizationLevel: 'all' },
  });
  ready = true;
}

export const hasFfmpeg = () => spawnSync('ffmpeg', ['-version'], { stdio: 'ignore' }).status === 0;

function toStereo44(sampleRate, chans) {
  let L = chans[0], R = chans[1] || chans[0];
  if (chans.length > 2) {
    // down-mix: average all channels
    L = new Float32Array(chans[0].length);
    for (const c of chans) for (let i = 0; i < L.length; i++) L[i] += c[i] / chans.length;
    R = L;
  }
  if (sampleRate !== 44100) {
    L = Float32Array.from(resample(L, sampleRate, 44100));
    R = R === chans[0] && chans.length === 1 ? L : Float32Array.from(resample(R, sampleRate, 44100));
  }
  return [L, R === L ? Float32Array.from(L) : R];
}

function ffmpegDecode(path, start, duration) {
  const args = ['-nostdin', '-v', 'error'];
  if (start) args.push('-ss', start.toFixed(3));
  if (duration) args.push('-t', duration.toFixed(3));
  args.push('-i', path, '-f', 'f32le', '-ac', '2', '-ar', '44100', '-');
  const r = spawnSync('ffmpeg', args, { maxBuffer: 2 ** 31 });
  if (r.status !== 0) throw new Error(`ffmpeg could not read ${path}: ${r.stderr}`);
  const f = new Float32Array(r.stdout.buffer, r.stdout.byteOffset, r.stdout.byteLength / 4);
  const n = f.length / 2;
  const st = [new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) { st[0][i] = f[2 * i]; st[1][i] = f[2 * i + 1]; }
  return st;
}

/**
 * Load an audio file as stereo 44.1 kHz [L, R] Float32Arrays.
 * WAV, MP3, FLAC, Ogg Vorbis and Opus are decoded in-process; other formats
 * (M4A/AAC, ...) need ffmpeg on the PATH.
 */
export async function loadAudio(path, { start = 0, duration = null, preferFfmpeg = false } = {}) {
  let st = null;
  if (preferFfmpeg && hasFfmpeg()) st = ffmpegDecode(path, start, duration);
  else {
    const dec = await decodeAudio(readFileSync(path));
    if (dec) {
      st = toStereo44(dec.sampleRate, dec.channels);
      const a = Math.round(start * 44100), b = duration ? a + Math.round(duration * 44100) : st[0].length;
      if (a > 0 || b < st[0].length) st = [st[0].slice(a, b), st[1].slice(a, b)];
    } else if (hasFfmpeg()) st = ffmpegDecode(path, start, duration);
    else throw new Error(`cannot read ${extname(path) || 'this'} files without ffmpeg; use WAV, MP3, FLAC or Ogg, or install ffmpeg`);
  }
  if (!st[0].length) throw new Error(`could not decode any audio from ${path}`);
  return st;
}

setMp3Encoder(lameEncode);

/** Write WAV or MP3 in-process; FLAC/OGG/M4A through ffmpeg. */
export async function saveAudio(path, audio, { sampleRate = 44100, bitrate = '192k' } = {}) {
  const ext = extname(path).toLowerCase();
  if (ext === '.mp3') { writeFileSync(path, await lameEncode(audio, sampleRate, parseInt(bitrate, 10))); return; }
  const wav = encodeWav(audio, sampleRate);
  if (ext === '.wav') { writeFileSync(path, wav); return; }
  if (!hasFfmpeg()) throw new Error(`writing ${ext} files needs ffmpeg; write a .wav instead`);
  const r = spawnSync('ffmpeg', ['-nostdin', '-v', 'error', '-y', '-f', 'wav', '-i', '-', '-b:a', bitrate, path], { input: Buffer.from(wav) });
  if (r.status !== 0) throw new Error(`ffmpeg could not write ${path}: ${r.stderr}`);
}

// ---- stem cache (16-bit PCM, like the Python version's float16 cache) ----

export function stemKey(mix, model = 'htdemucs') {
  const h = createHash('sha1');
  h.update(model);
  const step = Math.max(1, Math.floor(mix[0].length / 200000));
  const s = new Float32Array(Math.ceil(mix[0].length / step) * 2);
  for (let i = 0, k = 0; i < mix[0].length; i += step) { s[k++] = mix[0][i]; s[k++] = mix[1][i]; }
  h.update(Buffer.from(s.buffer));
  h.update(String(mix[0].length));
  return h.digest('hex').slice(0, 20);
}

const STEM_NAMES = ['drums', 'bass', 'other', 'vocals'];

export function loadCachedStems(key) {
  const p = join(cacheDir(), `stems-${key}.pcm`);
  if (!existsSync(p)) return null;
  const b = readFileSync(p);
  const i16 = new Int16Array(b.buffer, b.byteOffset, b.byteLength / 2);
  const n = i16.length / 8;
  const stems = {};
  STEM_NAMES.forEach((name, s) => {
    stems[name] = [0, 1].map((c) => { const a = new Float32Array(n); const o = (2 * s + c) * n; for (let i = 0; i < n; i++) a[i] = i16[o + i] / 32767; return a; });
  });
  return stems;
}

export function saveCachedStems(key, stems) {
  const n = stems.drums[0].length;
  const i16 = new Int16Array(8 * n);
  STEM_NAMES.forEach((name, s) => [0, 1].forEach((c) => {
    const a = stems[name][c], o = (2 * s + c) * n;
    for (let i = 0; i < n; i++) i16[o + i] = Math.round(Math.max(-1, Math.min(1, a[i])) * 32767);
  }));
  writeFileSync(join(cacheDir(), `stems-${key}.pcm`), Buffer.from(i16.buffer));
}

export function fileSize(p) {
  return statSync(p).size;
}
