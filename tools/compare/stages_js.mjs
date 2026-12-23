// node tools/compare/stages_js.mjs mix.wav stems_dir out.json
// Runs analysis + transcription + arrangement on given stems (interleaved .f32) and writes JSON.
import { readFileSync, writeFileSync } from 'node:fs';
import { setupNode } from '../../lib/node/index.js';
import { decodeWav } from '../../lib/audio/wav.js';
import { prepare, render, arrangementToJson } from '../../lib/pipeline.js';

const [mixPath, stemsDir, outPath] = process.argv.slice(2);
await setupNode();
const { channels } = decodeWav(readFileSync(mixPath));
const mix = [channels[0], channels[1] || channels[0]];
const stems = {};
for (const k of ['drums', 'bass', 'other', 'vocals']) {
  const b = readFileSync(`${stemsDir}/${k}.f32`);
  const f = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const n = f.length / 2;
  const L = new Float32Array(n), R = new Float32Array(n);
  for (let i = 0; i < n; i++) { L[i] = f[2 * i]; R[i] = f[2 * i + 1]; }
  stems[k] = [L, R];
}
const prep = await prepare(mix, { stems });
const res = render(prep, {});
const lines = Object.fromEntries(Object.entries(prep.lines).filter(([k]) => k !== 'other_poly'));
writeFileSync(outPath, JSON.stringify({ arrangement: JSON.parse(arrangementToJson(res.arrangement)), lines }));
console.log('ok', prep.timings);
