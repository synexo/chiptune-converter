// node tools/compare/separate_js.mjs in.wav out_dir seconds models_dir -> stems as interleaved .f32, plus SDR vs Python stems in out_dir_py
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import * as ort from 'onnxruntime-node';
import { decodeWav } from '../../lib/audio/wav.js';
import { setRuntime } from '../../lib/models/runtime.js';
import { separateDemucs } from '../../lib/separation/demucs.js';

const [inp, outDir, secs, modelsDir, pyDir] = process.argv.slice(2);
setRuntime({ ort, loadModel: async (n) => readFileSync(`${modelsDir}/${n}`) });
const { channels } = decodeWav(readFileSync(inp));
const n = Math.round(Number(secs) * 44100);
const mix = [channels[0].subarray(0, n), (channels[1] || channels[0]).subarray(0, n)];
const t0 = Date.now();
const stems = await separateDemucs(mix, { onProgress: (p) => process.stderr.write(`\r${(p * 100).toFixed(0)}%`) });
console.log(`\nseparated ${secs}s in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
mkdirSync(outDir, { recursive: true });
for (const [k, [L, R]] of Object.entries(stems)) {
  const il = new Float32Array(2 * L.length);
  for (let i = 0; i < L.length; i++) { il[2 * i] = L[i]; il[2 * i + 1] = R[i]; }
  writeFileSync(`${outDir}/${k}.f32`, Buffer.from(il.buffer));
  if (pyDir && existsSync(`${pyDir}/${k}.f32`)) {
    const b = readFileSync(`${pyDir}/${k}.f32`);
    const p = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
    let sig = 0, err = 0;
    for (let i = 0; i < il.length; i++) { sig += p[i] * p[i]; err += (p[i] - il[i]) ** 2; }
    console.log(k, 'SDR vs Python', (10 * Math.log10(sig / (err + 1e-20))).toFixed(1), 'dB');
  }
}
