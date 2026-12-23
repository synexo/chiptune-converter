// Run the pipeline with onnxruntime-web's WebAssembly backend (the browser's
// inference path) in Node and compare with onnxruntime-node.
//   node tools/compare/web_runtime_node.mjs mix.wav seconds models_dir
import { readFileSync } from 'node:fs';
import * as ortNode from 'onnxruntime-node';
import * as ortWeb from 'onnxruntime-web';
import { decodeWav } from '../../lib/audio/wav.js';
import { setRuntime } from '../../lib/models/runtime.js';
import { prepare, render } from '../../lib/pipeline.js';

const [inp, secs, dir] = process.argv.slice(2);
const { channels } = decodeWav(readFileSync(inp));
const n = Math.round(Number(secs) * 44100);
const mix = () => [channels[0].slice(0, n), (channels[1] || channels[0]).slice(0, n)];
const loadModel = async (name) => readFileSync(`${dir}/${name}`);
const out = {};
for (const [label, ort] of [['node', ortNode], ['web-wasm', ortWeb]]) {
  setRuntime({ ort: ort.default || ort, loadModel, sessionOptions: label === 'web-wasm' ? { executionProviders: ['wasm'] } : {} });
  const t0 = Date.now();
  const prep = await prepare(mix(), {});
  const res = render(prep, {});
  out[label] = res;
  console.log(label, ((Date.now() - t0) / 1000).toFixed(1), 's', Object.entries(res.arrangement.channels).map(([k, v]) => `${k} ${v.length}`).join(', '));
}
// Small float differences between the two runtimes can flip borderline decisions,
// and a single changed note shifts the oscillator phase for the rest of the song,
// so compare notes (onset within 50 ms, same pitch), not samples.
function noteF(ref, est, tol = 0.05) {
  const used = new Set();
  let hit = 0;
  for (const r of ref) {
    const k = est.findIndex((e, i) => !used.has(i) && Math.abs(e.start - r.start) <= tol && e.pitch === r.pitch);
    if (k >= 0) { used.add(k); hit++; }
  }
  return ref.length + est.length ? (2 * hit) / (ref.length + est.length) : 1;
}
for (const k of Object.keys(out.node.arrangement.channels)) {
  console.log(k, 'note F', (100 * noteF(out.node.arrangement.channels[k], out['web-wasm'].arrangement.channels[k])).toFixed(1) + '%');
}
