// node test/fixtures/make_tone.js tone.wav : 6 s pulsed 440 Hz tone for the CLI smoke test
import { writeFileSync } from 'node:fs';
import { encodeWav } from '../../lib/audio/wav.js';
const sr = 44100, n = sr * 6, y = new Float32Array(n);
for (let i = 0; i < n; i++) y[i] = 0.3 * Math.sin((2 * Math.PI * 440 * i) / sr) * (Math.sin((2 * Math.PI * 2 * i) / sr) > 0 ? 1 : 0);
writeFileSync(process.argv[2] || 'tone.wav', encodeWav([y, y], sr));
