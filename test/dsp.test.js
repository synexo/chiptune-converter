import test from 'node:test';
import assert from 'node:assert/strict';
import { ref, close, overlap } from './helpers.js';
import { bandSignal, voiceSignal } from './fixtures/signals.js';
import { stft, rmsFrames, amplitudeToDbRefMax, selectBins, fftFrequencies } from '../lib/dsp/spectral.js';
import { onsetStrength, onsetDetect } from '../lib/dsp/onset.js';
import { beatTrack, tempoPerFrame } from '../lib/dsp/beat.js';
import { resamplePoly } from '../lib/dsp/resample.js';
import { findPeaks } from '../lib/dsp/util.js';

const band = bandSignal();
const voice = voiceSignal();
const SR = 22050;

test('stft magnitude matches librosa', () => {
  const S = stft(band, 2048, 512).magnitude();
  assert.equal(S.nFrames, ref.stft_mag_frames.n_frames);
  ref.stft_mag_frames.frames.forEach((t, k) => {
    close(S.data.subarray(t * S.nBins, (t + 1) * S.nBins), ref.stft_mag_frames.values[k], 1e-5, `frame ${t}`);
  });
});

test('onset strength matches librosa', () => {
  close(onsetStrength({ y: band, sr: SR, hop: 512 }), ref.onset_strength, 1e-4, 'mel flux');
  close(onsetStrength({ y: band, sr: SR, hop: 512, fmax: 200, nMels: 32 }), ref.onset_strength_low, 1e-4, 'low band');
  const S = stft(voice, 2048, 256).magnitude();
  const fr = fftFrequencies(SR, 2048);
  let hi = 0;
  while (hi < fr.length && fr[hi] <= 300) hi++;
  const D = amplitudeToDbRefMax(selectBins(S, 0, hi));
  close(onsetStrength({ S: D, sr: SR, hop: 256 }), ref.band_onset_env, 1e-4, 'band onsets');
});

test('onset detection matches librosa', () => {
  const env = onsetStrength({ y: band, sr: SR, hop: 512 });
  assert.deepEqual(onsetDetect(env, { sr: SR, hop: 512, delta: 0.1 }), ref.onset_detect);
  const env2 = onsetStrength({ y: voice, sr: SR, hop: 256 });
  assert.deepEqual(onsetDetect(env2, { sr: SR, hop: 256, delta: 0.12, wait: 3 }), ref.onset_detect_voice);
});

test('tempo and beat tracking match librosa', () => {
  const env = onsetStrength({ y: band, sr: SR, hop: 512 });
  const tg = tempoPerFrame(env, { sr: SR, hop: 512, startBpm: 110 });
  let same = 0;
  tg.forEach((v, i) => { if (Math.abs(v - ref.tempo_per_frame[i]) < 1e-3) same++; });
  assert.ok(same / tg.length > 0.98, `tempo frames agree ${same}/${tg.length}`);
  for (const bpm of [117, 90]) {
    for (const trim of [false, true]) {
      const b = beatTrack(env, { sr: SR, hop: 512, bpm, tightness: 300, trim });
      const r = ref[`beats_${bpm}_${trim ? 'trim' : 'notrim'}`];
      assert.ok(overlap(b, r, 0) > 0.97 && Math.abs(b.length - r.length) <= 1, `beats ${bpm} ${trim}: ${b.length} vs ${r.length}`);
    }
  }
});

test('rms and resampling match', () => {
  close(rmsFrames(voice, 2048, 256), ref.rms_voice, 1e-5, 'rms');
  const up = resamplePoly(band, 2, 1);
  close(up.subarray(0, 2000), ref.resample_poly_up2_head, 1e-6, 'up2');
  const down = resamplePoly(band.subarray(0, 20000), 1, 2).filter((_, i) => i % 7 === 0);
  close(down, ref.resample_poly_down2, 1e-6, 'down2');
});

test('find_peaks matches scipy', () => {
  const env = onsetStrength({ y: band, sr: SR, hop: 512 });
  assert.deepEqual(findPeaks(env, { height: 0.5, distance: 3 }), ref.find_peaks);
});

test('beatSyncChroma keeps one column per beat interval when the first beat is at 0 s', async () => {
  const { beatSyncChroma } = await import('../lib/analysis.js');
  const sr = 22050, n = 4 * sr, y = new Float32Array(n);
  const hz = (m) => 440 * 2 ** ((m - 69) / 12);
  for (let i = 0; i < n; i++) {
    const t = i / sr, notes = t < 2 ? [60, 64, 67] : [67, 71, 74]; // C major, then G major
    for (const m of notes) y[i] += 0.2 * Math.sin(2 * Math.PI * hz(m) * t);
  }
  const beats = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5];
  const cols = beatSyncChroma(y, beats, 0);
  assert.equal(cols.length, beats.length + 1);
  // edges are [0, ...beats, end]: column i + 1 covers beats[i]..beats[i+1]
  const top = (c) => Array.from(c).indexOf(Math.max(...c));
  assert.equal(top(cols[1 + 1]), 0, 'beat 1.0-1.5 s is C major (root C strongest or tied)');
  const g = cols[1 + 5];
  assert.ok(g[7] > g[0] && g[11] > g[4], 'beat 2.5-3.0 s is G major');
});

test('beatGrid puts the beats on the attacks, not a frame after them', async () => {
  const { beatGrid } = await import('../lib/analysis.js');
  const sr = 22050, dur = 10, y = new Float32Array(dur * sr);
  const clicks = [];
  for (let t = 0.25; t < dur - 0.5; t += 0.5) clicks.push(t);
  for (const c of clicks) { const i0 = Math.round(c * sr); for (let k = 0; k < 1500; k++) y[i0 + k] += Math.exp(-k / 250) * Math.sin(k * 0.9); }
  const { beats } = beatGrid(y, y, dur);
  const off = beats.filter((b) => b > 1 && b < dur - 1).map((b) => clicks.reduce((m, c) => (Math.abs(b - c) < Math.abs(m) ? b - c : m), Infinity));
  off.sort((a, b) => a - b);
  const med = off[Math.floor(off.length / 2)];
  assert.ok(Math.abs(med) < 0.015, `median beat offset ${Math.round(1000 * med)} ms`);
});
