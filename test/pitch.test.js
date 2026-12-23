import test from 'node:test';
import assert from 'node:assert/strict';
import { ref, close } from './helpers.js';
import { bandSignal, voiceSignal } from './fixtures/signals.js';
import { pyin } from '../lib/dsp/pyin.js';
import { estimateTuning } from '../lib/dsp/tuning.js';
import { chromaCqt, decimate2 } from '../lib/dsp/cqt.js';
import { viterbi, transitionLoop } from '../lib/dsp/sequence.js';

const SR = 22050;

test('pyin matches librosa', () => {
  const { f0, voicedProb } = pyin(voiceSignal(), { fmin: 70, fmax: 1100, sr: SR, frameLength: 2048, hop: 256, maxTransitionRate: 36, switchProb: 0.02, noTroughProb: 0.01 });
  const r = ref.pyin_f0;
  assert.equal(f0.length, r.length);
  let agree = 0, both = 0;
  for (let i = 0; i < r.length; i++) {
    const a = Number.isNaN(f0[i]), b = r[i] === null;
    if (a === b) agree++;
    if (!a && !b) { both++; assert.ok(Math.abs(1200 * Math.log2(f0[i] / r[i])) < 11, `frame ${i}: ${f0[i]} vs ${r[i]}`); }
  }
  assert.ok(agree / r.length > 0.99, `voicing agreement ${agree}/${r.length}`);
  close(voicedProb, ref.pyin_voiced_prob, 1e-3, 'voiced prob');
});

test('tuning estimate matches librosa', () => {
  assert.ok(Math.abs(estimateTuning(bandSignal(), { sr: SR, binsPerOctave: 36 }) - ref.tuning_band_36) < 0.011);
  const n = SR * 3, d = new Float32Array(n);
  for (let i = 0; i < n; i++) d[i] = 0.5 * Math.sin((2 * Math.PI * 442.5 * i) / SR) + 0.3 * Math.sin((2 * Math.PI * 663.0 * i) / SR);
  assert.ok(Math.abs(estimateTuning(d, { sr: SR, binsPerOctave: 36 }) - ref.tuning_detuned_36) < 0.011);
});

test('half-rate decimation is close to soxr', () => {
  const y = decimate2(bandSignal());
  close(y.subarray(1000, 3000), ref.soxr_down2, 4e-3, 'decimate');
});

test('chroma_cqt is close to librosa', () => {
  const C = chromaCqt(bandSignal(), { sr: SR, hop: 512, tuning: 0.1, binsPerOctave: 36 });
  const r = ref.chroma_cqt;
  assert.equal(C.nFrames, r.length);
  let worst = 0, sumErr = 0;
  for (let t = 0; t < r.length; t++) for (let c = 0; c < 12; c++) {
    const e = Math.abs(C.data[t * 12 + c] - r[t][c]);
    worst = Math.max(worst, e); sumErr += e;
  }
  const meanErr = sumErr / (r.length * 12);
  assert.ok(meanErr < 0.01 && worst < 0.08, `chroma mean error ${meanErr}, worst ${worst}`);
});

test('viterbi matches librosa', () => {
  assert.deepEqual(Array.from(viterbi(ref.viterbi_in, transitionLoop(6, 0.7))), ref.viterbi_out);
});
