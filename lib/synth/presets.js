// Sound presets: the instruments every channel plays with.  The arranger
// names instruments ('lead', 'arp', 'counter', 'kick', ...); a preset decides
// what they sound like.

import { instrument as I, channelSpec } from './driver.js';

function nes() {
  const lead = I({ attack: [1.0, 0.95, 0.9], decay: 0.006, sustain: 0.62, releaseFrames: 4, duty: [1, 1, 2], vibratoDelay: 22, vibratoDepth: 0.12, vibratoRate: 5.5 });
  const leadShort = I({ attack: [1.0, 0.85, 0.75], decay: 0.02, sustain: 0.45, releaseFrames: 3, duty: [1, 2] });
  const arp = I({ attack: [0.8, 0.7], decay: 0.012, sustain: 0.42, releaseFrames: 3, duty: [1], arpFrames: 2 });
  const pad = I({ attack: [0.6, 0.55], decay: 0.004, sustain: 0.4, releaseFrames: 4, duty: [0], vibratoDelay: 30, vibratoDepth: 0.08 });
  const echo = I({ attack: [0.42, 0.4], decay: 0.006, sustain: 0.26, releaseFrames: 4, duty: [1, 1, 2], vibratoDelay: 22, vibratoDepth: 0.12 });
  const counter = I({ attack: [0.85, 0.8, 0.75], decay: 0.008, sustain: 0.5, releaseFrames: 4, duty: [0, 0, 1], vibratoDelay: 26, vibratoDepth: 0.1 });
  const bass = I({ attack: [1.0], releaseFrames: 1 });
  const bassKick = I({ attack: [1.0], releaseFrames: 0, slide: -2.4, maxFrames: 3 });
  const kick = I({ attack: [1.0, 0.85, 0.65, 0.45, 0.28, 0.14, 0.05], releaseFrames: 1, noisePeriods: [11, 12, 13, 14, 15], maxFrames: 7 });
  const snare = I({ attack: [1.0, 0.92, 0.8, 0.68, 0.56, 0.45, 0.35, 0.26, 0.18, 0.11, 0.05], releaseFrames: 1, noisePeriods: [5, 6, 7], maxFrames: 11 });
  const hat = I({ attack: [0.55, 0.32, 0.15], releaseFrames: 1, noisePeriods: [0], maxFrames: 3 });
  const openHat = I({ attack: [0.55, 0.45, 0.38, 0.3, 0.24, 0.18, 0.13, 0.08, 0.04], releaseFrames: 1, noisePeriods: [1], maxFrames: 9 });
  const crash = I({ attack: Array.from({ length: 40 }, (_, i) => Math.max(0, 0.8 * 0.9 ** i)), releaseFrames: 1, noisePeriods: [3], maxFrames: 40 });
  return {
    pulse1: channelSpec({ default: lead, lead, short: leadShort }, { volume: 0.92 }),
    pulse2: channelSpec({ default: arp, arp, pad, echo, counter, lead }, { volume: 0.8 }),
    triangle: channelSpec({ default: bass, bass, kick: bassKick }),
    noise: channelSpec({ default: snare, kick, snare, hat, open_hat: openHat, crash }, { volume: 0.85 }),
  };
}

export const PRESETS = {
  nes: { label: 'NES', chip: 'nes', channels: nes, pan: null },
  'nes-stereo': { label: 'NES (stereo)', chip: 'nes', channels: nes, pan: { p1: -0.25, p2: 0.3, tri: 0.0, noise: 0.1 } },
};

export function getPreset(name = 'nes') {
  const p = PRESETS[name];
  if (!p) throw new Error(`unknown preset '${name}'; choose from ${Object.keys(PRESETS).sort().join(', ')}`);
  return { name, label: p.label, chip: p.chip, channels: p.channels(), pan: p.pan };
}
