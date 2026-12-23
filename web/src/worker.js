// The converter runs here, off the page's main thread. The separated stems,
// analysis and transcriptions stay in memory, so new sound settings only
// re-arrange and re-synthesise (a few seconds).

import * as ort from 'onnxruntime-web/webgpu';
import basicPitchUrl from '../../models/basic_pitch_nmp.onnx?url';
import { setRuntime } from '../../lib/models/runtime.js';
import { prepare, render, describe, arrangementToJson } from '../../lib/pipeline.js';
import { encodeWav } from '../../lib/audio/wav.js';
import { lameEncode } from '../../lib/audio/lame.js';
import { decodeAudio } from '../../lib/audio/decode.js';
import { DEMUCS_MODEL } from '../../lib/separation/demucs.js';
import { loadModel } from './models.js';

const MODEL_BASE = new URL('../models/', import.meta.url).href;
let prep = null;
let backend = 'wasm';

async function setup() {
  ort.env.wasm.wasmPaths = new URL('../ort/', import.meta.url).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
  let gpu = false;
  try { gpu = !!(navigator.gpu && (await navigator.gpu.requestAdapter())); } catch { gpu = false; }
  backend = gpu ? 'webgpu' : 'wasm';
  setRuntime({
    ort,
    loadModel: async (name) => {
      if (name === 'basic_pitch_nmp.onnx') return new Uint8Array(await (await fetch(basicPitchUrl)).arrayBuffer());
      post({ type: 'status', text: 'Loading the separation model (about 170 MB, only the first time)…' });
      return loadModel(MODEL_BASE, name, (f) => post({ type: 'progress', stage: 'download', progress: f }));
    },
    sessionOptions: (name) => ({
      // Demucs has fixed input shapes, so exact-size buffer reuse ('simple') needs
      // less GPU memory than ONNX Runtime's default size buckets.
      executionProviders: name === DEMUCS_MODEL && backend === 'webgpu' ? [{ name: 'webgpu', storageBufferCacheMode: 'simple' }, 'wasm'] : ['wasm'],
      graphOptimizationLevel: 'all',
    }),
    // The GPU can drop out mid-song (out of memory, or the system resets a GPU
    // that takes too long). Then carry on with the CPU from the same segment.
    onRunError: async (name, err) => {
      if (backend !== 'webgpu' || name !== DEMUCS_MODEL) return false;
      console.warn('WebGPU run failed, switching to the CPU:', err);
      backend = 'wasm';
      post({ type: 'status', text: `The GPU stopped responding; continuing on the CPU (${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? 's' : ''}), which is slower.` });
      return true;
    },
  });
}
// ONNX Runtime's worker threads load this same bundled script (named
// "em-pthread"). They must run only ONNX Runtime's own code, so the
// converter's setup and message handler are skipped there.
const IS_ORT_THREAD = typeof self.name === 'string' && self.name.startsWith('em-pthread');
const ready = IS_ORT_THREAD ? null : setup().then(() => post({ type: 'ready', backend, threads: ort.env.wasm.numThreads, isolated: self.crossOriginIsolated }));

function post(msg, transfer = []) { self.postMessage(msg, transfer); }

function summary(p) {
  const a = p.analysis;
  return { text: describe(a), tempo: a.tempo, duration: a.duration, lines: Object.fromEntries(Object.entries(p.lines).map(([k, v]) => [k, v.length])) };
}

let renderId = 0;
async function doRender(settings) {
  const id = ++renderId;
  const t0 = performance.now();
  const res = render(prep, settings);
  const wav = encodeWav(res.audio, res.sampleRate);
  const out = { type: 'rendered', id, wav: wav.buffer, midi: res.midi.buffer, ms: performance.now() - t0, counts: Object.fromEntries(Object.entries(res.arrangement.channels).map(([k, v]) => [k, v.length])) };
  if (settings.debug) out.arrangement = arrangementToJson(res.arrangement);
  post(out, [out.wav, out.midi]);
  // MP3 right after, unless a newer render has started in the meantime
  await new Promise((r) => setTimeout(r, 0));
  if (id !== renderId) return;
  const mp3 = await lameEncode(res.audio, res.sampleRate, 192);
  if (id === renderId) post({ type: 'mp3', id, mp3: mp3.buffer }, [mp3.buffer]);
}

const onMessage = async (ev) => {
  const m = ev.data;
  try {
    await ready;
    if (m.type === 'decode') {
      // formats the browser's own decoder could not read
      const d = await decodeAudio(new Uint8Array(m.bytes));
      if (!d) throw new Error('unsupported audio format');
      post({ type: 'decoded', sampleRate: d.sampleRate, channels: d.channels }, d.channels.map((c) => c.buffer));
      return;
    }
    if (m.type === 'prepare') {
      prep = null;
      post({ type: 'status', text: `Using ${backend === 'webgpu' ? 'the GPU (WebGPU)' : `the CPU (${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? 's' : ''})`}` });
      prep = await prepare(m.mix, {
        separation: m.separation || 'demucs',
        tempo: m.tempo || null,
        onProgress: ({ stage, progress }) => post({ type: 'progress', stage, progress }),
      });
      post({ type: 'prepared', summary: summary(prep), timings: prep.timings });
      await doRender(m.settings);
    } else if (m.type === 'reanalyze') {
      if (!prep) return;
      prep = await prepare(prep.mix, { stems: prep.stems, tempo: m.tempo || null, onProgress: ({ stage, progress }) => post({ type: 'progress', stage, progress }) });
      post({ type: 'prepared', summary: summary(prep), timings: prep.timings });
      await doRender(m.settings);
    } else if (m.type === 'render') {
      if (prep) await doRender(m.settings);
    }
  } catch (e) {
    post({ type: 'error', message: String(e && e.message ? e.message : e) });
  }
};
if (!IS_ORT_THREAD) self.onmessage = onMessage;
