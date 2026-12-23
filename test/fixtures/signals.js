// Deterministic test signals shared by the JavaScript tests and the Python
// script that produces the reference values (test/python/make_reference.py).

export function prng(seed = 1) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const hz = (m) => 440 * 2 ** ((m - 69) / 12);

/** A band-like mix: kick/snare/hat, chord pads, bass and a vibrato melody. */
export function bandSignal(sr = 22050, seconds = 12, bpm = 117) {
  const n = Math.round(sr * seconds);
  const y = new Float32Array(n);
  const rnd = prng(7);
  const beat = 60 / bpm;
  const chords = [[60, 64, 67], [57, 60, 64], [65, 69, 72], [67, 71, 74]];
  const bassNotes = [36, 33, 41, 43];
  const melody = [72, 74, 76, 79, 76, 74, 72, 71, 69, 71, 72, 74, 76, 74, 72, 67];
  for (let b = 0; b * beat < seconds; b++) {
    const t0 = b * beat;
    const i0 = Math.round(t0 * sr);
    // kick on every beat, snare on 2 and 4, hats on 8ths
    for (let i = 0; i < 0.15 * sr && i0 + i < n; i++) {
      const t = i / sr;
      const f = 50 + 90 * Math.exp(-t * 40);
      y[i0 + i] += 0.5 * Math.exp(-t * 18) * Math.sin(2 * Math.PI * f * t);
    }
    if (b % 2 === 1) for (let i = 0; i < 0.12 * sr && i0 + i < n; i++) y[i0 + i] += 0.25 * Math.exp(-i / sr * 25) * (rnd() * 2 - 1);
    for (const off of [0, 0.5]) {
      const j0 = Math.round((t0 + off * beat) * sr);
      for (let i = 0; i < 0.03 * sr && j0 + i < n; i++) y[j0 + i] += 0.08 * Math.exp(-i / sr * 120) * (rnd() * 2 - 1);
    }
  }
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const bar = Math.floor(t / (4 * beat)) % 4;
    let v = 0;
    for (const m of chords[bar]) for (let h = 1; h <= 3; h++) v += (0.05 / h) * Math.sin(2 * Math.PI * hz(m) * h * t);
    v += 0.18 * Math.sin(2 * Math.PI * hz(bassNotes[bar]) * t) + 0.06 * Math.sin(2 * Math.PI * hz(bassNotes[bar]) * 2 * t);
    const k = Math.floor(t / beat);
    const m = melody[k % melody.length];
    const tin = t - k * beat;
    const vib = 0.3 * Math.sin(2 * Math.PI * 5.5 * t);
    const env = Math.min(1, tin / 0.01) * Math.exp(-tin * 1.5);
    let mel = 0;
    for (let h = 1; h <= 4; h++) mel += (0.12 / h) * Math.sin(2 * Math.PI * hz(m + vib) * h * t);
    v += env * mel;
    y[i] += v;
  }
  return y;
}

/** A sung-like monophonic line with vibrato, glides and rests. */
export function voiceSignal(sr = 22050, seconds = 6) {
  const n = Math.round(sr * seconds);
  const y = new Float32Array(n);
  const notes = [[0.2, 0.7, 67], [0.75, 1.2, 69], [1.25, 2.0, 71], [2.3, 2.6, 74], [2.65, 3.4, 72], [3.8, 4.6, 64], [4.7, 5.6, 62]];
  let ph = 0;
  const rnd = prng(3);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    let f = 0, a = 0;
    for (const [s, e, m] of notes) if (t >= s && t < e) {
      const scoop = Math.max(0, 1 - (t - s) / 0.06) * -0.8;
      f = hz(m + scoop + 0.25 * Math.sin(2 * Math.PI * 5.2 * t));
      a = Math.min(1, (t - s) / 0.02, (e - t) / 0.02);
    }
    if (f > 0) ph += (2 * Math.PI * f) / sr;
    let v = 0;
    for (let h = 1; h <= 6; h++) v += Math.sin(h * ph) / (h * 1.3);
    y[i] = 0.3 * a * v + 0.002 * (rnd() * 2 - 1);
  }
  return y;
}
