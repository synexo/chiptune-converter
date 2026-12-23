// Compare the in-process decoders with ffmpeg on one file: alignment and error.
import { loadAudio } from '../../lib/node/index.js';
const p = process.argv[2];
const a = await loadAudio(p), b = await loadAudio(p, { preferFfmpeg: true });
console.log('lengths', a[0].length, b[0].length);
let best = [0, -Infinity];
for (let lag = -2000; lag <= 2000; lag++) {
  let s = 0;
  for (let i = 44100; i < 44100 * 3; i += 3) s += a[0][i + lag] * b[0][i];
  if (s > best[1]) best = [lag, s];
}
let sig = 0, err = 0;
for (let i = 44100; i < b[0].length - 44100; i++) { sig += b[0][i] ** 2; err += (a[0][i + best[0]] - b[0][i]) ** 2; }
console.log('offset (in-process minus ffmpeg)', best[0], 'samples; SNR', (10 * Math.log10(sig / err)).toFixed(1), 'dB');
