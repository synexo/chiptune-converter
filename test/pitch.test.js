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

test('pullBackToOnsets moves a late start back to the attack, only across silence', async () => {
  const { pullBackToOnsets } = await import('../lib/transcribe/pitch.js');
  const { note } = await import('../lib/arrange.js');
  const notes = [note(1.0, 1.4, 40, 0.8), note(1.55, 2.0, 43, 0.8), note(3.0, 3.5, 45, 0.8)];
  // an attack 0.15 s before the first note; one while the first note still sounds; one 0.3 s before the third
  const out = pullBackToOnsets(notes, [0.85, 1.38, 2.7], 0.2);
  assert.ok(Math.abs(out[0].start - 0.85) < 1e-9, 'first note starts at its attack');
  assert.ok(Math.abs(out[1].start - 1.55) < 1e-9, 'an onset while the previous note still sounds is not used');
  assert.ok(Math.abs(out[2].start - 3.0) < 1e-9, 'onsets further back than the limit are ignored');
  assert.equal(out[0].end, 1.4);
});
