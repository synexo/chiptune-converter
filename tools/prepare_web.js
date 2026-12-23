// Copy what the web build serves as plain files into web/public:
//   - coi-serviceworker.js (cross-origin isolation on static hosts, MIT)
//   - samples/: the sample covers and their credits from docs/samples
//   - ort/: ONNX Runtime's WebAssembly files, served on their own so its
//     worker threads load ONNX Runtime and not the app's bundled worker
//   - models/htdemucs.onnx in pieces under 100 MB + models/htdemucs.onnx.json,
//     when the model file is found (CHIPTUNE_MODELS, ./models or the cache)
import { copyFileSync, mkdirSync, existsSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createHash } from 'node:crypto';
import { join, dirname } from 'node:path';
import { findModel } from '../lib/node/index.js';

const require = createRequire(import.meta.url);
const pub = new URL('../web/public/', import.meta.url).pathname;
mkdirSync(pub, { recursive: true });
copyFileSync(join(dirname(require.resolve('coi-serviceworker/package.json')), 'coi-serviceworker.min.js'), join(pub, 'coi-serviceworker.js'));
const ortDist = dirname(require.resolve('onnxruntime-web'));
rmSync(join(pub, 'ort'), { recursive: true, force: true });
mkdirSync(join(pub, 'ort'), { recursive: true });
for (const f of ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']) copyFileSync(join(ortDist, f), join(pub, 'ort', f));

// sample covers with their credits (docs/samples)
const samplesSrc = new URL('../docs/samples/', import.meta.url).pathname;
rmSync(join(pub, 'samples'), { recursive: true, force: true });
if (existsSync(join(samplesSrc, 'samples.json'))) {
  mkdirSync(join(pub, 'samples'), { recursive: true });
  const list = JSON.parse(readFileSync(join(samplesSrc, 'samples.json')));
  for (const f of ['samples.json', ...list.map((x) => x.file)]) copyFileSync(join(samplesSrc, f), join(pub, 'samples', f));
}

const name = 'htdemucs.onnx';
const src = findModel(name);
const dst = join(pub, 'models');
if (src) {
  mkdirSync(dst, { recursive: true });
  const bytes = readFileSync(src);
  const part = 90 * 1024 * 1024;
  const parts = [];
  for (let o = 0, i = 0; o < bytes.length; o += part, i++) {
    const p = `${name}.part${i}`;
    writeFileSync(join(dst, p), bytes.subarray(o, o + part));
    parts.push(p);
  }
  if (existsSync(join(dst, name))) rmSync(join(dst, name));
  writeFileSync(join(dst, name + '.json'), JSON.stringify({ parts, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }));
  console.log(`model: ${src} -> ${parts.length} parts`);
} else console.log(`note: ${name} not found; the web app will not be able to separate stems`);
