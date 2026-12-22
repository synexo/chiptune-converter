// Download the real-recording test set (openly licensed songs) and cut excerpts
// (port of fetch_real.py; needs no ffmpeg).
//
//   node eval/fetch_real.js --out eval/data/real
//
// Every song in real_songs.json is Creative Commons Attribution (BY or BY-SA) or
// public domain; see eval/REAL_SONGS.md.  For archive.org items the licence
// recorded on the item is checked against the manifest before the file is used.

import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { join, extname, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { loadAudio } from '../lib/node/index.js';
import { encodeWav } from '../lib/audio/wav.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const UA = { 'User-Agent': 'chiptune-converter-testset/2.0' };
const LIBROSA_DATA = 'https://raw.githubusercontent.com/librosa/data/main/audio/';
const normLic = (u) => (u || '').replace('https://', '').replace('http://', '').replace(/\/$/, '');

async function get(url) {
  const r = await fetch(url, { headers: UA });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

async function fetchSong(song, outDir, cacheDir) {
  const dest = join(outDir, song.id + '.wav');
  if (existsSync(dest)) return dest;
  mkdirSync(cacheDir, { recursive: true });
  const raw = join(cacheDir, song.id + extname(song.file));
  if (!existsSync(raw)) {
    let url;
    if (song.source === 'archive.org') {
      const meta = JSON.parse(new TextDecoder().decode(await get(`https://archive.org/metadata/${song.item}`)));
      const lic = meta?.metadata?.licenseurl;
      if (normLic(lic) !== normLic(song.license_url)) throw new Error(`${song.id}: licence on archive.org is ${lic}, manifest says ${song.license_url}`);
      url = `https://archive.org/download/${song.item}/` + encodeURIComponent(song.file);
    } else if (song.source === 'librosa-data') url = LIBROSA_DATA + encodeURIComponent(song.file);
    else throw new Error(song.source);
    writeFileSync(raw, await get(url));
  }
  const audio = await loadAudio(raw, { start: song.start, duration: song.duration });
  writeFileSync(dest, encodeWav(audio, 44100));
  writeFileSync(join(outDir, song.id + '.json'), JSON.stringify(song, null, 1));
  return dest;
}

const { values: a } = parseArgs({ options: { out: { type: 'string', default: join(HERE, 'data', 'real') }, cache: { type: 'string' }, only: { type: 'string', multiple: true } } });
const songs = JSON.parse(readFileSync(join(HERE, 'real_songs.json')));
mkdirSync(a.out, { recursive: true });
let bad = 0;
for (const s of songs) {
  if (a.only && !a.only.includes(s.id)) continue;
  try { console.log('ok  ', await fetchSong(s, a.out, a.cache || join(HERE, 'data', 'downloads'))); } catch (e) { bad++; console.log('FAIL', s.id, e.message); }
}
process.exitCode = bad ? 1 : 0;
