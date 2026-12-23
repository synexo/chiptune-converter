// A small NES "sound driver": note lists -> per-frame APU registers.
// Instruments are FamiTracker-style envelopes (volume, duty, arpeggio,
// vibrato, pitch slide, noise period sequence).

import { FRAME_HZ, FrameRegisters, midiToHz, pulseTimer, triangleTimer } from './apu.js';
import { roundHalfEven } from '../dsp/util.js';

export const INSTRUMENT_DEFAULTS = {
  attack: [1.0], decay: 0.0, sustain: 1.0, releaseFrames: 3, duty: [2], arpFrames: 2,
  vibratoDelay: 18, vibratoDepth: 0.0, vibratoRate: 5.5, slide: 0.0, noisePeriods: [],
  noiseMode: 0, maxFrames: null,
};

export function instrument(opts = {}) {
  return { ...INSTRUMENT_DEFAULTS, ...opts };
}

export function channelSpec(instruments, { defaultName = 'default', volume = 1.0, maxLevel = 15, minAudible = 1 } = {}) {
  return { instruments, default: defaultName, volume, maxLevel, minAudible };
}

/** Volume envelope (0-1) for a note held nOn frames, sounding nTotal. */
export function volumeEnvelope(inst, nOn, nTotal) {
  const att = inst.attack;
  const v = new Float64Array(nTotal);
  const k = Math.min(att.length, nTotal);
  for (let i = 0; i < k; i++) v[i] = att[i];
  if (nTotal > k) {
    const start = att[att.length - 1];
    const floor = Math.min(inst.sustain, start);
    for (let t = k; t < nTotal; t++) v[t] = Math.max(start - inst.decay * (t - k + 1), floor);
  }
  if (nTotal > nOn) {
    const relStart = nOn > 0 ? v[nOn - 1] : v[0];
    const r = Math.max(1, inst.releaseFrames);
    for (let t = nOn; t < nTotal; t++) v[t] = Math.max(0, relStart * (1 - (t - nOn + 1) / r));
  }
  if (inst.maxFrames !== null && inst.maxFrames !== undefined) for (let t = inst.maxFrames; t < nTotal; t++) v[t] = 0;
  for (let t = 0; t < nTotal; t++) v[t] = Math.min(1, Math.max(0, v[t]));
  return v;
}

function seqHold(seq, n, fallback) {
  const out = new Int32Array(n);
  if (!seq || !seq.length) { out.fill(fallback); return out; }
  for (let i = 0; i < n; i++) out[i] = seq[Math.min(i, seq.length - 1)];
  return out;
}

export function pitchOffsets(inst, n, chord) {
  const off = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    let o = inst.slide * t;
    if (chord && chord.length) o += chord[Math.floor(t / Math.max(1, inst.arpFrames)) % chord.length];
    if (inst.vibratoDepth > 0) {
      const tv = Math.max(0, t - inst.vibratoDelay);
      const ramp = Math.min(1, tv / 12.0);
      o += inst.vibratoDepth * ramp * Math.sin((2 * Math.PI * inst.vibratoRate * tv) / FRAME_HZ);
    }
    off[t] = o;
  }
  return off;
}

function noteFrames(n) {
  const f0 = roundHalfEven(n.start * FRAME_HZ);
  const f1 = roundHalfEven(n.end * FRAME_HZ);
  return [f0, Math.max(f0 + 1, f1)];
}

function renderChannel(notes, spec, nFrames, kind) {
  const pitch = new Float64Array(nFrames).fill(NaN);
  const vol = new Int32Array(nFrames);
  const duty = new Int32Array(nFrames).fill(2);
  const nper = new Int32Array(nFrames).fill(8);
  const nmode = new Int32Array(nFrames);
  const sorted = [...notes].sort((a, b) => a.start - b.start || b.pitch - a.pitch);
  for (let i = 0; i < sorted.length; i++) {
    const note = sorted[i];
    const [f0, fOff] = noteFrames(note);
    if (f0 >= nFrames) continue;
    const inst = spec.instruments[note.instrument || spec.default] || spec.instruments[spec.default];
    let nxt = i + 1 < sorted.length ? noteFrames(sorted[i + 1])[0] : nFrames;
    nxt = Math.max(nxt, f0 + 1);
    let fEnd = Math.min(nxt, fOff + inst.releaseFrames, nFrames);
    if (inst.maxFrames !== null && inst.maxFrames !== undefined) fEnd = Math.min(fEnd, f0 + inst.maxFrames);
    if (fEnd <= f0) continue;
    const nTotal = fEnd - f0;
    const nOn = Math.min(fOff - f0, nTotal);
    const env = volumeEnvelope(inst, nOn, nTotal);
    const vel = Math.min(1, Math.max(0, note.velocity));
    const offs = pitchOffsets(inst, nTotal, note.chord);
    const dseq = seqHold(inst.duty, nTotal, 2);
    const nseq = kind === 'noise' ? seqHold(inst.noisePeriods, nTotal, Math.trunc(note.pitch) & 15) : null;
    for (let t = 0; t < nTotal; t++) {
      const v = env[t] * spec.volume * vel;
      let lv = roundHalfEven(v * spec.maxLevel);
      lv = v > 0.02 ? Math.max(lv, spec.minAudible) : 0;
      const f = f0 + t;
      vol[f] = lv;
      pitch[f] = note.pitch + offs[t];
      duty[f] = dseq[t];
      if (nseq) { nper[f] = nseq[t]; nmode[f] = inst.noiseMode; }
    }
  }
  return { pitch, vol, duty, nper, nmode };
}

function hold(values, valid) {
  const out = new Int32Array(values.length);
  let last = 0;
  for (let i = 0; i < values.length; i++) {
    if (valid[i]) last = i;
    out[i] = values[last];
  }
  return out;
}

/** Per-frame pitch (semitones, NaN = silent), volume 0-15, duty and noise settings for every channel. */
export function sequenceFrames(channels, specs, duration) {
  const nFrames = Math.ceil(duration * FRAME_HZ) + 30;
  const out = { nFrames };
  for (const [name, kind] of [['pulse1', 'pulse'], ['pulse2', 'pulse'], ['triangle', 'triangle'], ['noise', 'noise']]) {
    if (specs[name]) out[name] = renderChannel(channels[name] || [], specs[name], nFrames, kind);
  }
  return out;
}

/** Build NES APU registers from {pulse1:[Note], pulse2, triangle, noise}. */
export function sequence(channels, specs, duration) {
  const nFrames = Math.ceil(duration * FRAME_HZ) + 30;
  const regs = new FrameRegisters(nFrames);
  for (const [name, pre] of [['pulse1', 'p1'], ['pulse2', 'p2']]) {
    if (!specs[name]) continue;
    const r = renderChannel(channels[name] || [], specs[name], nFrames, 'pulse');
    const ok = r.pitch.map((p) => (Number.isNaN(p) ? 0 : 1));
    const period = new Int32Array(nFrames).fill(400);
    for (let i = 0; i < nFrames; i++) if (ok[i]) period[i] = pulseTimer(midiToHz(r.pitch[i]));
    regs[pre + 'Period'] = hold(period, ok);
    regs[pre + 'Vol'] = r.vol.map((v, i) => (ok[i] ? v : 0));
    regs[pre + 'Duty'] = r.duty;
  }
  if (specs.triangle) {
    const r = renderChannel(channels.triangle || [], specs.triangle, nFrames, 'triangle');
    const ok = r.pitch.map((p) => (Number.isNaN(p) ? 0 : 1));
    const period = new Int32Array(nFrames).fill(400);
    for (let i = 0; i < nFrames; i++) if (ok[i]) period[i] = triangleTimer(midiToHz(r.pitch[i]));
    regs.triPeriod = hold(period, ok);
    regs.triOn = r.vol.map((v, i) => (ok[i] && v > 0 ? 1 : 0));
  }
  if (specs.noise) {
    const r = renderChannel(channels.noise || [], specs.noise, nFrames, 'noise');
    regs.noiseVol = r.vol; regs.noisePeriod = r.nper; regs.noiseMode = r.nmode;
  }
  return regs;
}
