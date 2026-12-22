// node test/fixtures/make_band.js band.wav : the 12 s band test signal as a 44.1 kHz stereo WAV
import { writeFileSync } from 'node:fs';
import { encodeWav } from '../../lib/audio/wav.js';
import { bandSignal } from './signals.js';
const y = bandSignal(44100, 12);
writeFileSync(process.argv[2] || 'band.wav', encodeWav([y, y], 44100));
