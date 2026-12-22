// Standard MIDI File export: one track per chiptune channel (byte-compatible
// with what pretty_midi wrote in the Python version).

import { roundHalfEven } from '../dsp/util.js';

export const GM_DRUMS = { kick: 36, snare: 38, hat: 42, open_hat: 46, crash: 49 };
export const TRACKS = [
  ['pulse1', 'Pulse 1 (lead)', 80, 0],
  ['pulse2', 'Pulse 2 (harmony)', 81, 1],
  ['triangle', 'Triangle (bass)', 38, 2],
  ['noise', 'Noise (drums)', 0, 9],
];
const RES = 220;

function vlq(n) {
  const bytes = [n & 0x7f];
  n >>>= 7;
  while (n > 0) { bytes.unshift((n & 0x7f) | 0x80); n >>>= 7; }
  return bytes;
}

function text(s) {
  return Array.from(new TextEncoder().encode(s));
}

// pretty_midi's ordering of events that share a tick
const ORDER = { set_tempo: 1, time_signature: 2, program_change: 6, note_on: 10, end_of_track: 11, track_name: -1 };

function sortEvents(evs) {
  const key = (e) => (ORDER[e.type] ?? 0) * 65536 + (e.type === 'note_on' ? e.note * 256 + e.velocity : 0);
  return evs
    .map((e, i) => ({ e, i }))
    .sort((a, b) => {
      if (a.e.tick === b.e.tick && ORDER[a.e.type] !== undefined && ORDER[b.e.type] !== undefined && a.e.type !== 'track_name' && b.e.type !== 'track_name')
        return key(a.e) - key(b.e) || a.i - b.i;
      return a.e.tick - b.e.tick || a.i - b.i;
    })
    .map((x) => x.e);
}

function encodeTrack(events) {
  const out = [];
  let last = 0, running = null;
  const status = (b) => { if (b !== running) out.push(b); running = b; };
  for (const e of events) {
    out.push(...vlq(e.tick - last));
    last = e.tick;
    switch (e.type) {
      case 'time_signature': out.push(0xff, 0x58, 4, 4, 2, 24, 8); break;
      case 'set_tempo': out.push(0xff, 0x51, 3, (e.tempo >> 16) & 255, (e.tempo >> 8) & 255, e.tempo & 255); break;
      case 'track_name': { const t = text(e.name); out.push(0xff, 0x03, ...vlq(t.length), ...t); break; }
      case 'program_change': status(0xc0 | e.channel); out.push(e.program); break;
      case 'note_on': status(0x90 | e.channel); out.push(e.note, e.velocity); break;
      case 'end_of_track': out.push(0xff, 0x2f, 0); break;
      default: throw new Error(e.type);
    }
    if (e.type !== 'program_change' && e.type !== 'note_on') running = null;
  }
  const len = out.length;
  return [0x4d, 0x54, 0x72, 0x6b, (len >>> 24) & 255, (len >>> 16) & 255, (len >>> 8) & 255, len & 255, ...out];
}

/** Arrangement -> Uint8Array (.mid). expandArpeggios writes chord notes instead of the arpeggio root. */
export function toMidi(arr, { expandArpeggios = true } = {}) {
  const tempo = arr.analysis.tempo;
  const tickScale = 60.0 / (tempo * RES);
  const tick = (t) => roundHalfEven(t / tickScale);
  const timing = [
    { type: 'time_signature', tick: 0 },
    { type: 'set_tempo', tick: 0, tempo: Math.trunc(6e7 / (60.0 / (tickScale * RES))) },
  ];
  const tracks = [sortEvents(timing)];
  tracks[0].push({ type: 'end_of_track', tick: tracks[0][tracks[0].length - 1].tick + 1 });
  for (const [key, name, program, channel] of TRACKS) {
    const ev = [{ type: 'track_name', tick: 0, name }, { type: 'program_change', tick: 0, program, channel }];
    const add = (vel, p, s, e) => {
      ev.push({ type: 'note_on', tick: tick(s), channel, note: p, velocity: vel });
      ev.push({ type: 'note_on', tick: tick(e), channel, note: p, velocity: 0 });
    };
    for (const n of arr.channels[key] || []) {
      const vel = Math.max(1, Math.min(127, roundHalfEven(n.velocity * 110)));
      if (key === 'noise') add(vel, GM_DRUMS[n.drum || 'snare'] ?? 38, n.start, n.start + 0.1);
      else if (n.chord && n.chord.length && expandArpeggios) for (const off of n.chord) add(Math.trunc(vel * 0.8), roundHalfEven(n.pitch + off), n.start, n.end);
      else add(vel, roundHalfEven(n.pitch), n.start, n.end);
    }
    const sorted = sortEvents(ev);
    for (let i = 0; i < sorted.length - 1; i++) {
      const a = sorted[i], b = sorted[i + 1];
      if (a.tick === b.tick && a.type === 'note_on' && b.type === 'note_on' && a.note === b.note && a.velocity !== 0 && b.velocity === 0) {
        sorted[i] = b; sorted[i + 1] = a;
      }
    }
    sorted.push({ type: 'end_of_track', tick: sorted[sorted.length - 1].tick + 1 });
    tracks.push(sorted);
  }
  const header = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 1, 0, tracks.length, (RES >> 8) & 255, RES & 255];
  const bytes = [...header];
  for (const t of tracks) bytes.push(...encodeTrack(t));
  return Uint8Array.from(bytes);
}
