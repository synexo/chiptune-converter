// The converter runs here, off the page's main thread. The separated stems,
// analysis and transcriptions stay in memory, so new sound settings only
// re-arrange and re-synthesise (a few seconds).

import * as ort from 'onnxruntime-web/webgpu';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url';
import basicPitchUrl from '../../models/basic_pitch_nmp.onnx?url';
import { setRuntime } from '../../lib/models/runtime.js';
import { prepare, render, describe } from '../../lib/pipeline.js';
import { encodeWav } from '../../lib/audio/wav.js';
import { encodeMp3, mp3Available } from '../../lib/audio/mp3.js';
import { DEMUCS_MODEL } from '../../lib/separation/demucs.js';
import { loadModel } from './models.js';

const MODEL_BASE = new URL('../models/', import.meta.url).href;
let prep = null;
let backend = 'wasm';

async function setup() {
  ort.env.wasm.wasmPaths = { wasm: wasmUrl };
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
      executionProviders: name === DEMUCS_MODEL && backend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
      graphOptimizationLevel: 'all',
    }),
  });
}
const ready = setup();

function post(msg, transfer = []) { self.postMessage(msg, transfer); }

function summary(p) {
  const a = p.analysis;
  return { text: describe(a), tempo: a.tempo, duration: a.duration, lines: Object.fromEntries(Object.entries(p.lines).map(([k, v]) => [k, v.length])) };
}

async function doRender(settings) {
  const t0 = performance.now();
  const res = render(prep, settings);
  const wav = encodeWav(res.audio, res.sampleRate);
  const out = { type: 'rendered', wav: wav.buffer, midi: res.midi.buffer, ms: performance.now() - t0, counts: Object.fromEntries(Object.entries(res.arrangement.channels).map(([k, v]) => [k, v.length])) };
  if (settings.mp3 && mp3Available()) out.mp3 = (await encodeMp3(res.audio, res.sampleRate)).buffer;
  post(out, [out.wav, out.midi, ...(out.mp3 ? [out.mp3] : [])]);
}

self.onmessage = async (ev) => {
  const m = ev.data;
  try {
    await ready;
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
