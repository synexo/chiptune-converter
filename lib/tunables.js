// Tunable sound settings applied on top of a preset. The defaults leave the
// preset exactly as it is, so a default render matches the Python version.

export const TUNABLE_DEFAULTS = {
  leadVolume: 1.0, // channel level multipliers (0 = muted)
  harmonyVolume: 1.0,
  bassVolume: 1.0,
  drumsVolume: 1.0,
  vibrato: 1.0, // vibrato depth multiplier for the pulse channels
  arpSpeed: 2, // frames (1/60 s) per arpeggio note: 1 = fastest
  leadDuty: null, // null = preset; 0..3 = 12.5 %, 25 %, 50 %, 75 %
  harmonyDuty: null,
  stereoWidth: 1.0, // scales the preset's panning (0 = mono)
};

export const TUNABLE_INFO = {
  leadVolume: { label: 'Lead', min: 0, max: 1.5, step: 0.05 },
  harmonyVolume: { label: 'Harmony', min: 0, max: 1.5, step: 0.05 },
  bassVolume: { label: 'Bass', min: 0, max: 1.5, step: 0.05 },
  drumsVolume: { label: 'Drums', min: 0, max: 1.5, step: 0.05 },
  vibrato: { label: 'Vibrato', min: 0, max: 3, step: 0.1 },
  arpSpeed: { label: 'Arpeggio speed (frames per note)', min: 1, max: 6, step: 1 },
  leadDuty: { label: 'Lead duty cycle', options: [null, 0, 1, 2, 3] },
  harmonyDuty: { label: 'Harmony duty cycle', options: [null, 0, 1, 2, 3] },
  stereoWidth: { label: 'Stereo width', min: 0, max: 2, step: 0.1 },
};

function cloneChannels(ch) {
  const out = {};
  for (const [k, spec] of Object.entries(ch)) {
    out[k] = { ...spec, instruments: {} };
    const seen = new Map();
    for (const [name, inst] of Object.entries(spec.instruments)) {
      // keep shared instrument objects shared ('default' and 'lead' are the same instrument)
      if (!seen.has(inst)) seen.set(inst, { ...inst });
      out[k].instruments[name] = seen.get(inst);
    }
  }
  return out;
}

const uniqueInstruments = (spec) => [...new Set(Object.values(spec.instruments))];

/** New preset object with the tunables applied (the input is not modified). */
export function applyTunables(preset, t = {}) {
  t = { ...TUNABLE_DEFAULTS, ...t };
  const channels = cloneChannels(preset.channels);
  const vol = { pulse1: t.leadVolume, pulse2: t.harmonyVolume, triangle: t.bassVolume, noise: t.drumsVolume };
  for (const [k, m] of Object.entries(vol)) if (channels[k] && m !== 1) channels[k].volume *= m;
  for (const k of ['pulse1', 'pulse2']) {
    if (!channels[k]) continue;
    for (const inst of uniqueInstruments(channels[k])) {
      if (t.vibrato !== 1) inst.vibratoDepth *= t.vibrato;
      if (inst.arpFrames !== undefined && t.arpSpeed !== 2) inst.arpFrames = Math.max(1, Math.round(t.arpSpeed));
    }
  }
  if (t.leadDuty !== null && channels.pulse1) for (const inst of uniqueInstruments(channels.pulse1)) inst.duty = [t.leadDuty];
  if (t.harmonyDuty !== null && channels.pulse2) for (const inst of uniqueInstruments(channels.pulse2)) inst.duty = [t.harmonyDuty];
  let pan = preset.pan;
  if (pan && t.stereoWidth !== 1) pan = Object.fromEntries(Object.entries(pan).map(([k, v]) => [k, Math.max(-1, Math.min(1, v * t.stereoWidth))]));
  return { ...preset, channels, pan };
}
