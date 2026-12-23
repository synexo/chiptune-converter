import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { close } from './helpers.js';
import { sequence, getPreset, synthesize } from '../lib/synth/index.js';

const spec = JSON.parse(readFileSync(new URL('./fixtures/notes.json', import.meta.url)));
const ref = JSON.parse(readFileSync(new URL('./fixtures/reference_synth.json', import.meta.url)));
const map = { p1_period: 'p1Period', p1_vol: 'p1Vol', p1_duty: 'p1Duty', p2_period: 'p2Period', p2_vol: 'p2Vol', p2_duty: 'p2Duty',
  tri_period: 'triPeriod', tri_on: 'triOn', noise_period: 'noisePeriod', noise_vol: 'noiseVol', noise_mode: 'noiseMode' };

for (const preset of ['nes', 'nes-stereo']) {
  test(`${preset}: registers identical to the Python driver`, () => {
    const regs = sequence(spec.channels, getPreset(preset).channels, spec.duration);
    for (const [py, js] of Object.entries(map)) assert.deepEqual(Array.from(regs[js]), ref[preset].regs[py], py);
  });
  test(`${preset}: audio matches the Python APU`, () => {
    const [L, R] = synthesize({ channels: spec.channels, analysis: { duration: spec.duration } }, preset);
    assert.equal(L.length, ref[preset].n);
    close(L.filter((_, i) => i % 37 === 0), ref[preset].left, 2e-5, 'left');
    close(R.filter((_, i) => i % 37 === 0), ref[preset].right, 2e-5, 'right');
  });
}

import { toMidi } from '../lib/export/midi.js';
test('MIDI file is byte-identical to the Python export', () => {
  const mid = toMidi({ channels: spec.channels, analysis: { tempo: 117.3 } });
  assert.deepEqual(Buffer.from(mid), readFileSync(new URL('./fixtures/notes.mid', import.meta.url)));
});

import { PRESETS } from '../lib/synth/presets.js';
import { applyTunables } from '../lib/tunables.js';
test('every preset renders clean, non-silent audio', () => {
  for (const name of Object.keys(PRESETS)) {
    const [L, R] = synthesize({ channels: spec.channels, analysis: { duration: spec.duration } }, name);
    let s = 0, pk = 0;
    for (let i = 0; i < L.length; i++) { s += L[i] * L[i] + R[i] * R[i]; pk = Math.max(pk, Math.abs(L[i]), Math.abs(R[i])); }
    const rms = Math.sqrt(s / (2 * L.length));
    assert.ok(rms > 0.1 && pk <= 0.95 + 1e-6 && Number.isFinite(rms), `${name}: rms ${rms}, peak ${pk}`);
  }
});
test('default tunables leave the preset unchanged', () => {
  const a = synthesize({ channels: spec.channels, analysis: { duration: spec.duration } }, 'nes');
  const b = synthesize({ channels: spec.channels, analysis: { duration: spec.duration } }, applyTunables(getPreset('nes'), {}));
  assert.deepEqual(Array.from(a[0].subarray(0, 5000)), Array.from(b[0].subarray(0, 5000)));
});
