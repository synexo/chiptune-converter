// First-use model download: parts are joined, size and checksum are checked,
// and nothing is left behind when a check fails.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, existsSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { downloadModel } from '../lib/node/download.js';

function serve(files) {
  return new Promise((ok) => {
    const s = createServer((q, r) => {
      const f = files[q.url.slice(1)];
      if (f === undefined) { r.statusCode = 404; return r.end(); }
      r.end(f);
    }).listen(0, '127.0.0.1', () => ok(s));
  });
}

const whole = Buffer.from(Array.from({ length: 1000 }, (_, i) => i % 251));
const sha = createHash('sha256').update(whole).digest('hex');
const parts = { 'm.onnx.part0': whole.subarray(0, 600), 'm.onnx.part1': whole.subarray(600) };

test('joins the parts and checks size and checksum', async () => {
  const s = await serve({ ...parts, 'm.onnx.json': JSON.stringify({ parts: Object.keys(parts), bytes: whole.length, sha256: sha }) });
  const dir = mkdtempSync(join(tmpdir(), 'dl-'));
  const p = await downloadModel('m.onnx', dir, { baseUrl: `http://127.0.0.1:${s.address().port}/` });
  s.close();
  assert.deepEqual(readFileSync(p), whole);
});

test('a wrong checksum leaves no file', async () => {
  const s = await serve({ ...parts, 'm.onnx.json': JSON.stringify({ parts: Object.keys(parts), bytes: whole.length, sha256: '0'.repeat(64) }) });
  const dir = mkdtempSync(join(tmpdir(), 'dl-'));
  await assert.rejects(downloadModel('m.onnx', dir, { baseUrl: `http://127.0.0.1:${s.address().port}/` }), /checksum/);
  s.close();
  assert.equal(existsSync(join(dir, 'm.onnx')), false);
  assert.deepEqual(readdirSync(dir), []);
});

test('part names cannot point outside the model folder', async () => {
  const s = await serve({ 'm.onnx.json': JSON.stringify({ parts: ['../x'], bytes: 1 }) });
  const dir = mkdtempSync(join(tmpdir(), 'dl-'));
  await assert.rejects(downloadModel('m.onnx', dir, { baseUrl: `http://127.0.0.1:${s.address().port}/` }), /bad part name/);
  s.close();
});
