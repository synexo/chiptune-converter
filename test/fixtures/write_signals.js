// node test/fixtures/write_signals.js DIR  -> DIR/band.f32, DIR/voice.f32 (raw float32)
import { writeFileSync, mkdirSync } from 'node:fs';
import { bandSignal, voiceSignal } from './signals.js';
const dir = process.argv[2] || 'test/fixtures/tmp';
mkdirSync(dir, { recursive: true });
writeFileSync(`${dir}/band.f32`, Buffer.from(bandSignal().buffer));
writeFileSync(`${dir}/voice.f32`, Buffer.from(voiceSignal().buffer));
