// Page logic: pick a file -> decode -> convert in the worker -> play/download.
// Sound settings re-render from the cached analysis without separating again.

import { PRESETS } from '../../lib/synth/presets.js';
import { TUNABLE_DEFAULTS, TUNABLE_INFO } from '../../lib/tunables.js';

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

let songName = 'song';
let busy = false;
let lastBlobs = {};
let renderQueued = false;
let haveResult = false;
let currentId = 0;

// ---------- settings UI
for (const [key, p] of Object.entries(PRESETS)) {
  const o = document.createElement('option');
  o.value = key; o.textContent = p.label;
  $('preset').appendChild(o);
}
const DUTY = ['12.5 %', '25 %', '50 %', '75 %'];
const knobs = {};
for (const [key, info] of Object.entries(TUNABLE_INFO)) {
  const wrap = document.createElement('label');
  wrap.className = 'slider';
  const name = document.createElement('span');
  name.textContent = info.label;
  const val = document.createElement('span');
  let input;
  if (info.options) {
    input = document.createElement('select');
    for (const v of info.options) {
      const o = document.createElement('option');
      o.value = v === null ? '' : String(v);
      o.textContent = v === null ? 'preset' : DUTY[v];
      input.appendChild(o);
    }
    input.style.gridColumn = '1 / -1';
  } else {
    input = document.createElement('input');
    input.type = 'range';
    Object.assign(input, { min: info.min, max: info.max, step: info.step });
  }
  const show = () => { if (!info.options) val.textContent = Number(input.value).toFixed(info.step < 1 ? 2 : 0); };
  input.addEventListener('input', () => { show(); scheduleRender(); });
  wrap.append(name, val, input);
  $('knobs').appendChild(wrap);
  knobs[key] = { input, show, info };
}

function resetKnobs() {
  for (const [key, k] of Object.entries(knobs)) {
    const d = TUNABLE_DEFAULTS[key];
    k.input.value = d === null ? '' : String(d);
    k.show();
  }
  $('preset').value = 'nes';
  $('harmony').value = 'auto';
  $('arpRhythm').value = 'beat';
  $('grid').value = '4';
  $('drums').checked = true;
}
resetKnobs();

function settings() {
  const tunables = {};
  for (const [key, k] of Object.entries(knobs)) tunables[key] = k.info.options ? (k.input.value === '' ? null : Number(k.input.value)) : Number(k.input.value);
  return {
    preset: $('preset').value,
    arrange: { harmony: $('harmony').value, arpRhythm: $('arpRhythm').value, subdivisions: Number($('grid').value), drums: $('drums').checked },
    tunables,
    debug: new URLSearchParams(location.search).has('test'),
  };
}

for (const id of ['preset', 'harmony', 'arpRhythm', 'grid', 'drums']) $(id).addEventListener('change', scheduleRender);
$('reset').addEventListener('click', () => { resetKnobs(); scheduleRender(); });
$('reanalyze').addEventListener('click', () => {
  if (!haveResult || busy) return;
  busy = true;
  showWork('Re-analysing with the new tempo…');
  worker.postMessage({ type: 'reanalyze', tempo: Number($('tempo').value) || null, settings: settings() });
});

let timer = null;
function scheduleRender() {
  if (!haveResult) return;
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (busy) { renderQueued = true; return; }
    busy = true;
    $('renderNote').textContent = 'Updating the sound…';
    worker.postMessage({ type: 'render', settings: settings() });
  }, 250);
}

// ---------- file input
$('pick').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', () => { if ($('file').files[0]) start($('file').files[0]); });
const drop = $('drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  const f = e.dataTransfer.files[0];
  if (f) start(f);
});

function decodeInWorker(bytes) {
  return new Promise((resolve, reject) => {
    pendingDecode = { resolve, reject };
    worker.postMessage({ type: 'decode', bytes }, [bytes]);
  });
}
let pendingDecode = null;

async function decode(file) {
  const bytes = await file.arrayBuffer();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  let buf;
  try {
    buf = await ctx.decodeAudioData(bytes.slice(0));
  } catch {
    // the browser cannot read this format: try the bundled decoders
    const d = await decodeInWorker(bytes);
    buf = ctx.createBuffer(d.channels.length, d.channels[0].length, d.sampleRate);
    d.channels.forEach((c, i) => buf.copyToChannel(c, i));
  }
  ctx.close();
  let seconds = buf.duration;
  if ($('quick').checked) seconds = Math.min(seconds, Number($('quickSecs').value) || 45);
  const n = Math.round(seconds * 44100);
  // resample to 44.1 kHz stereo
  const off = new OfflineAudioContext(2, n, 44100);
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  const out = await off.startRendering();
  return [out.getChannelData(0).slice(), out.getChannelData(1).slice()];
}

function showWork(text) {
  $('work').hidden = false;
  $('status').textContent = text;
}

async function start(file) {
  if (busy) return;
  busy = true;
  haveResult = false;
  songName = file.name.replace(/\.[^.]+$/, '') || 'song';
  $('songName').textContent = file.name;
  $('info').textContent = '';
  $('result').hidden = true;
  $('bar').style.width = '0%';
  showWork('Reading the audio file…');
  try {
    const mix = await decode(file);
    showWork('Starting…');
    worker.postMessage({ type: 'prepare', mix, separation: $('fast').checked ? 'hpss' : 'demucs', tempo: Number($('tempo').value) || null, settings: settings() }, [mix[0].buffer, mix[1].buffer]);
  } catch (e) {
    busy = false;
    showWork(`This file could not be decoded by your browser (${e.message}). Try an MP3 or WAV.`);
  }
}

const STAGES = {
  download: ['Downloading the separation model', 0, 0.15],
  separate: ['Separating vocals, bass, drums and the rest', 0.15, 0.75],
  analyze: ['Finding tempo, key and chords', 0.75, 0.8],
  'transcribe': ['Transcribing', 0.8, 0.82],
  'transcribe:melody': ['Transcribing the vocal melody', 0.82, 0.88],
  'transcribe:accompaniment': ['Transcribing the accompaniment', 0.88, 0.93],
  'transcribe:bass': ['Transcribing the bass line', 0.93, 0.97],
  'transcribe:drums': ['Transcribing the drums', 0.97, 0.98],
};

worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'ready') { window.__chiptuneReady = m; return; }
  if (m.type === 'decoded') { pendingDecode?.resolve(m); pendingDecode = null; return; }
  if (m.type === 'error' && pendingDecode) { pendingDecode.reject(new Error(m.message)); pendingDecode = null; return; }
  if (m.type === 'device') { $('device').textContent = m.text; return; }
  if (m.type === 'status') $('status').textContent = m.text;
  else if (m.type === 'progress') {
    const s = STAGES[m.stage];
    if (!s) return;
    $('status').textContent = s[0] + (m.stage === 'separate' || m.stage === 'download' ? ` (${Math.round(m.progress * 100)} %)` : '…');
    $('bar').style.width = `${(100 * (s[1] + (s[2] - s[1]) * m.progress)).toFixed(1)}%`;
  } else if (m.type === 'prepared') {
    $('info').textContent = m.summary.text;
    $('bar').style.width = '99%';
    $('status').textContent = 'Playing it on the NES sound chip…';
  } else if (m.type === 'rendered') {
    for (const u of Object.values(lastBlobs)) URL.revokeObjectURL(u);
    lastBlobs = {
      wav: URL.createObjectURL(new Blob([m.wav], { type: 'audio/wav' })),
      midi: URL.createObjectURL(new Blob([m.midi], { type: 'audio/midi' })),
    };
    currentId = m.id;
    const player = $('player');
    const t = player.currentTime, playing = !player.paused;
    player.src = lastBlobs.wav;
    if (haveResult) { player.currentTime = t; if (playing) player.play(); }
    $('dlMp3').disabled = true;
    $('dlMp3').textContent = 'Preparing MP3…';
    $('bar').style.width = '100%';
    $('status').textContent = 'Done.';
    $('result').hidden = false;
    $('renderNote').textContent = `Notes: ${Object.entries(m.counts).map(([k, v]) => `${k} ${v}`).join(', ')}. Sound settings update in about ${Math.max(1, Math.round(m.ms / 1000))} s.`;
    if (m.arrangement) window.__chiptuneResult = { arrangement: JSON.parse(m.arrangement), counts: m.counts };
    haveResult = true;
    busy = false;
    if (renderQueued) { renderQueued = false; scheduleRender(); }
  } else if (m.type === 'mp3') {
    if (m.id !== currentId) return;
    lastBlobs.mp3 = URL.createObjectURL(new Blob([m.mp3], { type: 'audio/mpeg' }));
    $('dlMp3').disabled = false;
    $('dlMp3').textContent = 'Download MP3';
  } else if (m.type === 'error') {
    busy = false;
    showWork(`Something went wrong: ${m.message}`);
  }
};

function download(kind, ext) {
  if (!lastBlobs[kind]) return;
  const a = document.createElement('a');
  a.href = lastBlobs[kind];
  a.download = `${songName}_chiptune.${ext}`;
  a.click();
}
$('dlMp3').addEventListener('click', () => download('mp3', 'mp3'));
$('dlMidi').addEventListener('click', () => download('midi', 'mid'));
$('dlWav').addEventListener('click', () => download('wav', 'wav'));

// ---------- examples (covers of openly licensed songs, with credits)
(async () => {
  try {
    const r = await fetch('samples/samples.json');
    if (!r.ok) return;
    const list = await r.json();
    for (const x of list) {
      const li = document.createElement('li');
      const head = document.createElement('div');
      head.className = 'small';
      const b = document.createElement('strong');
      b.textContent = `${x.title}`;
      head.append(b, ` by ${x.artist} (${x.genre}), ${x.excerpt}. `);
      const src = document.createElement('a');
      src.href = x.source_url; src.textContent = 'Original'; src.rel = 'noopener';
      const lic = document.createElement('a');
      lic.href = x.license_url; lic.textContent = x.license; lic.rel = 'noopener';
      head.append(src, ', ', lic, '.');
      const audio = document.createElement('audio');
      audio.controls = true; audio.preload = 'none'; audio.src = `samples/${x.file}`;
      li.append(head, audio);
      $('exampleList').appendChild(li);
    }
    if (list.length) $('examples').hidden = false;
  } catch { /* no examples on this build */ }
})();
