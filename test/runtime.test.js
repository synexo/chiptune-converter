// The model runner retries once on a rebuilt session when the host asks for it
// (the browser uses this to move Demucs from a lost GPU to the CPU).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { setRuntime, runSession } from '../lib/models/runtime.js';

function fakeOrt(log) {
  return {
    InferenceSession: {
      create: async (_bytes, opts) => {
        const ep = opts.executionProviders[0];
        log.push(`create ${ep}`);
        return {
          run: async (feeds) => {
            log.push(`run ${ep}`);
            if (ep === 'webgpu') throw new Error('Mapping WebGPU buffer failed: Context lost');
            return { y: feeds.x * 2 };
          },
          release: async () => { log.push(`release ${ep}`); },
        };
      },
    },
  };
}

test('a failed run is retried on the session the host switches to', async () => {
  const log = [];
  let ep = 'webgpu';
  setRuntime({
    ort: fakeOrt(log),
    loadModel: async () => new Uint8Array(1),
    sessionOptions: () => ({ executionProviders: [ep] }),
    onRunError: async () => { if (ep !== 'webgpu') return false; ep = 'wasm'; return true; },
  });
  assert.deepEqual(await runSession('m', { x: 21 }), { y: 42 });
  assert.deepEqual(await runSession('m', { x: 1 }), { y: 2 });
  assert.deepEqual(log, ['create webgpu', 'run webgpu', 'release webgpu', 'create wasm', 'run wasm', 'run wasm']);
});

test('without a host handler the error is passed on', async () => {
  setRuntime({ ort: fakeOrt([]), loadModel: async () => new Uint8Array(1), sessionOptions: { executionProviders: ['webgpu'] } });
  await assert.rejects(runSession('m', { x: 1 }), /Context lost/);
});
