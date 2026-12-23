import test from 'node:test';
import { ref, close } from './helpers.js';
import { bandSignal } from './fixtures/signals.js';
import { butterLowpassSos, sosfiltfilt } from '../lib/dsp/filters.js';
import { hpss } from '../lib/separation/hpss.js';
import { resamplePoly } from '../lib/dsp/resample.js';

test('Butterworth sections and sosfiltfilt match SciPy', () => {
  const sos = butterLowpassSos(4, 180 / 22050);
  // compare the overall response through filtering rather than section order
  const y = sosfiltfilt(sos, bandSignal().subarray(0, 30000)).filter((_, i) => i % 11 === 0);
  close(y, ref.sosfiltfilt, 3e-6, 'sosfiltfilt');
});

test('HPSS fallback matches the Python version', () => {
  const b = Float32Array.from(resamplePoly(bandSignal(), 2, 1));
  const st = hpss([b, Float32Array.from(b)]);
  for (const [k, v] of Object.entries(ref.hpss_stems_head)) {
    const got = st[k][0].subarray(20000, 24000).filter((_, i) => i % 3 === 0);
    close(got, v, 2e-3, k);
  }
});
