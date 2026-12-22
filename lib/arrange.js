// Arrangement: decide what each chiptune channel plays.
//
// * pulse 1 (lead)    - the vocal melody, or the main instrumental line when nobody sings
// * pulse 2 (harmony) - the song's own accompaniment line or chord arpeggios, section by section
// * triangle (bass)   - the bass line
// * noise (drums)     - kick, snare, hi-hat and crash hits
//
// Everything is snapped to a beat-synchronous grid. Ported from arrange.py.

import { CHORD_QUALITIES, POWER } from './analysis.js';
import { median, roundHalfEven, searchsorted } from './dsp/util.js';

export const ARRANGE_DEFAULTS = {
  subdivisions: 4,
  leadRange: [60, 86],
  leadTarget: 72.0,
  harmonyRange: [52, 74],
  bassRange: [31, 62],
  bassTarget: 43.0,
  harmony: 'auto', // 'auto' | 'arp' | 'counter' | 'echo' | 'off'
  arpRhythm: 'beat', // 'beat' | 'bar' | 'chord'
  arpSevenths: false,
  fillLeadFromOther: true,
  minGapForFill: 1.5,
  echoDelaySteps: 3,
  drums: true,
};

export const note = (start, end, pitch, velocity = 1.0, chord = null, instrument = null, drum = null) =>
  ({ start, end, pitch, velocity, chord, instrument, drum });

const copy = (n, over = {}) => ({ ...n, ...over });

/** NumPy's np.round(x, 3) (half to even on x*1000). */
const round3 = (x) => roundHalfEven(x * 1000) / 1000;

export class Grid {
  constructor(beats, subdiv, duration) {
    const pts = [];
    for (let i = 0; i + 1 < beats.length; i++) {
      const a = beats[i], b = beats[i + 1];
      for (let k = 0; k < subdiv; k++) pts.push(a + ((b - a) * k) / subdiv);
    }
    pts.push(beats[beats.length - 1]);
    this.t = Float64Array.from(pts.filter((g) => g > -0.5 && g < duration + 2.0));
    this.subdiv = subdiv;
    this.beats = beats;
    const d = [];
    for (let i = 1; i < this.t.length; i++) d.push(this.t[i] - this.t[i - 1]);
    this.step = median(d);
  }

  idx(t) {
    const n = this.t.length;
    let i = searchsorted(this.t, t, 'left');
    i = Math.min(Math.max(i, 1), n - 1);
    const left = this.t[i - 1], right = this.t[i];
    return Math.abs(t - left) <= Math.abs(right - t) ? i - 1 : i;
  }

  time(i) {
    return this.t[Math.min(Math.max(i, 0), this.t.length - 1)];
  }
}

export function quantize(notes, grid, { minSteps = 1, monophonic = true, maxSteps = null } = {}) {
  if (!notes.length) return [];
  let q = notes.map((n) => {
    const s = grid.idx(n.start);
    let e = Math.max(grid.idx(n.end), s + minSteps);
    if (maxSteps) e = Math.min(e, s + maxSteps);
    return [s, e, n];
  });
  if (monophonic) {
    const best = new Map();
    for (const [s, e, n] of q) {
      const sal = n.velocity * Math.sqrt(e - s);
      if (!best.has(s) || sal > best.get(s)[3]) best.set(s, [s, e, n, sal]);
    }
    q = [...best.values()].map(([s, e, n]) => [s, e, n]).sort((a, b) => a[0] - b[0]);
    for (let i = 0; i < q.length - 1; i++) if (q[i][1] > q[i + 1][0]) q[i] = [q[i][0], q[i + 1][0], q[i][2]];
  }
  const out = [];
  for (const [s, e, n] of q) {
    if (e <= s) continue;
    out.push(note(grid.time(s), grid.time(e), n.pitch, n.velocity, n.chord, n.instrument, n.drum));
  }
  return out;
}

export function phraseOctaveFit(notes, lo, hi, target, gap = 2.0) {
  if (!notes.length) return notes;
  notes = [...notes].sort((a, b) => a.start - b.start);
  const phrases = [];
  let cur = [notes[0]];
  for (const n of notes.slice(1)) {
    if (n.start - cur[cur.length - 1].end > gap) { phrases.push(cur); cur = [n]; } else cur.push(n);
  }
  phrases.push(cur);
  const globalMed = median(notes.map((n) => n.pitch));
  const shift = 12 * roundHalfEven((target - globalMed) / 12.0);
  const out = [];
  for (const ph of phrases) {
    const med = median(ph.map((n) => n.pitch)) + shift;
    let extra = 0;
    if (med < lo + 4) extra = 12;
    else if (med > hi - 4) extra = -12;
    for (const n of ph) {
      let p = n.pitch + shift + extra;
      while (p < lo) p += 12;
      while (p > hi) p -= 12;
      out.push(note(n.start, n.end, p, n.velocity, n.chord, n.instrument, n.drum));
    }
  }
  return out;
}

const OVERTONES = new Set([12, 19, 24, 28, 31, 36]);

/** Remove notes that are only overtones of a simultaneous lower note. */
export function dropOvertones(notes, onsetTol = 0.06) {
  if (!notes.length) return notes;
  const srt = [...notes].sort((a, b) => a.start - b.start);
  const starts = Float64Array.from(srt.map((n) => n.start));
  const keep = [];
  for (const n of srt) {
    const lo = searchsorted(starts, n.start - onsetTol, 'left');
    const hi = searchsorted(starts, n.start + onsetTol, 'right');
    let harmonic = false;
    for (let k = lo; k < hi; k++) {
      const m = srt[k];
      if (OVERTONES.has(n.pitch - m.pitch) && n.velocity < 0.9 * m.velocity && m.end > n.start) { harmonic = true; break; }
    }
    if (!harmonic) keep.push(n);
  }
  return keep;
}

/** Monophonic top line from polyphonic notes (highest new note wins). */
export function skyline(notes, { minAmp = 0.0, continuations = false } = {}) {
  let ns = dropOvertones(notes.filter((n) => n.velocity >= minAmp));
  ns = [...ns].sort((a, b) => a.start - b.start || b.pitch - a.pitch);
  const out = [];
  for (const n of ns) {
    if (out.length && n.start < out[out.length - 1].end) {
      const prev = out[out.length - 1];
      if (n.pitch > prev.pitch) {
        if (n.start - prev.start < 0.03) out[out.length - 1] = n;
        else { prev.end = n.start; out.push(note(n.start, n.end, n.pitch, n.velocity)); }
      } else if (continuations && n.end > prev.end && n.end - prev.end > 0.1) {
        out.push(note(prev.end, n.end, n.pitch, n.velocity));
      }
      continue;
    }
    out.push(note(n.start, n.end, n.pitch, n.velocity));
  }
  return out.filter((n) => n.end - n.start > 0.05);
}

/** Drop notes below the local median pitch (accompaniment rather than tune). */
export function registerFilter(notes, margin = 0.0, window = 4.0) {
  if (!notes.length) return notes;
  return notes.filter((n) => {
    const local = notes.filter((m) => Math.abs(m.start - n.start) <= window).map((m) => m.pitch);
    return n.pitch >= median(local) + margin;
  });
}

export function fillGaps(primary, secondary, minGap, pad = 0.15) {
  primary = [...primary].sort((a, b) => a.start - b.start);
  const gaps = [];
  let t = 0.0;
  for (const n of primary) {
    if (n.start - t >= minGap) gaps.push([t + pad, n.start - pad]);
    t = Math.max(t, n.end);
  }
  gaps.push([t + pad, 1e9]);
  const extra = [];
  for (const n of secondary) {
    for (const [a, b] of gaps) {
      if (n.start >= a && n.end <= b + 0.2) {
        extra.push(note(n.start, Math.min(n.end, b + 0.2), n.pitch, n.velocity, null, n.instrument));
        break;
      }
    }
  }
  return [...primary, ...extra].sort((a, b) => a.start - b.start);
}

export function chordArpeggios(analysis, grid, opts) {
  const [lo, hi] = opts.harmonyRange;
  const out = [];
  const beats = analysis.beats;
  const down = new Set(analysis.downbeats.map(round3));
  let prevBase = null;
  for (const [s, e, root, q] of analysis.chords) {
    if (root === null || root === undefined || e - s < 0.15) continue;
    let ivs = q === 'power' ? POWER : CHORD_QUALITIES[q] || [0, 4, 7];
    if (!opts.arpSevenths) ivs = ivs.slice(0, 3);
    let cands = [];
    for (let octv = 3; octv < 7; octv++) {
      const base = 12 * octv + root;
      if (lo <= base && base <= hi - 7) cands.push(base);
    }
    if (!cands.length) cands = [12 * 4 + root];
    const pick = (f) => cands.reduce((best, b) => (f(b) < f(best) ? b : best), cands[0]);
    const base = prevBase === null ? pick((b) => Math.abs(b - (lo + hi) / 2 + 4)) : pick((b) => Math.abs(b - prevBase));
    prevBase = base;
    let chord = ivs.map((i) => Math.trunc(i));
    if (chord.length === 2) chord = [...chord, 12];
    let inside = beats.filter((b) => b >= s - 1e-3 && b < e - 1e-3);
    if (opts.arpRhythm === 'bar') {
      const bars = inside.filter((b) => down.has(round3(b)));
      inside = bars.length ? bars : [s];
    } else if (opts.arpRhythm === 'chord') inside = [s];
    const pts = [...new Set([s, ...inside])].sort((a, b) => a - b);
    for (let i = 0; i < pts.length; i++) {
      const t0 = pts[i], t1 = i + 1 < pts.length ? pts[i + 1] : e;
      if (t1 - t0 < 0.08) continue;
      out.push(note(t0, t1, base, 0.85, chord, 'arp'));
    }
  }
  return quantize(out, grid, { monophonic: true });
}

export function mergeHarmony(primary, fallback, minGap = 0.0) {
  if (!primary.length) return fallback;
  const covered = primary.map((n) => [n.start - minGap / 2, n.end + minGap / 2]);
  const out = [...primary];
  for (const n of fallback) if (!covered.some(([a, b]) => a < n.end && n.start < b)) out.push(n);
  return out.sort((a, b) => a.start - b.start);
}

function counterNotes(counter, grid, opts) {
  let line = quantize(counter, grid, { monophonic: true });
  const lo = opts.harmonyRange[0], hi = opts.leadRange[1] - 5;
  line = phraseOctaveFit(line, lo, hi, (lo + hi) / 2 - 2);
  for (const n of line) { n.instrument = 'counter'; n.velocity = 0.6 + 0.3 * n.velocity; }
  return line;
}

export function counterLine(counter, lead, analysis, grid, opts) {
  const line = counterNotes(counter, grid, opts);
  const arps = chordArpeggios(analysis, grid, opts);
  return mergeHarmony(line, arps, (2 * 60.0) / Math.max(analysis.tempo, 1));
}

/** Share of the notes' sounding beats whose pitch classes are among the strongest of the original. */
export function fitToSong(notes, analysis, topK = 4) {
  const C = analysis.beatChroma; // array of beats, each 12 values
  if (!C || !notes.length) return null;
  const beats = analysis.beats;
  const top = C.map((col) => new Set(Array.from(col, (v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, topK).map((x) => x[1])));
  let good = 0, tot = 0;
  for (const n of notes) {
    const pcs = new Set((n.chord && n.chord.length ? n.chord : [0]).map((c) => (((roundHalfEven(n.pitch) + Math.trunc(c)) % 12) + 12) % 12));
    const i0 = searchsorted(beats, n.start, 'right');
    const i1 = searchsorted(beats, n.end - 1e-3, 'right');
    for (let i = i0; i <= Math.min(i1, top.length - 1); i++) {
      tot += 1;
      let hit = 0;
      for (const p of pcs) if (top[i].has(p)) hit++;
      good += hit / pcs.size;
    }
  }
  return tot ? good / tot : null;
}

export function autoHarmony(counter, lead, analysis, grid, opts, bars = 4) {
  const arps = chordArpeggios(analysis, grid, opts);
  if (!counter.length) return arps;
  const line = counterNotes(counter, grid, opts);
  const beat = 60.0 / Math.max(analysis.tempo, 1.0);
  const win = bars * 4 * beat;
  let out = [];
  for (let t = 0.0; t < analysis.duration; t += win) {
    const segC = line.filter((n) => t <= n.start && n.start < t + win);
    const segA = arps.filter((n) => t <= n.start && n.start < t + win);
    const fc = fitToSong(segC, analysis), fa = fitToSong(segA, analysis);
    const busy = segC.length >= bars * 2;
    if (segC.length && busy && fc !== null && (fa === null || fc >= fa - 0.03)) out.push(...segC);
    else out.push(...segA);
  }
  out = out.sort((a, b) => a.start - b.start);
  for (let i = 0; i + 1 < out.length; i++) if (out[i + 1].start < out[i].end) out[i].end = out[i + 1].start;
  return out.filter((n) => n.end - n.start > 1e-3);
}

export function echoLine(lead, grid, delaySteps) {
  const d = grid.step * delaySteps;
  return quantize(lead.map((n) => note(n.start + d, n.end + d, n.pitch, n.velocity * 0.9, null, 'echo')), grid, { monophonic: true });
}

const DRUM_PRIORITY = { snare: 4, kick: 3, crash: 2, open_hat: 1, hat: 0 };

function quantizeDrums(hits, grid) {
  if (!hits.length) return [];
  const best = new Map();
  for (const h of hits) {
    const i = grid.idx(h.start);
    const pr = (DRUM_PRIORITY[h.drum || 'snare'] ?? 0) + h.velocity * 0.5;
    if (!best.has(i) || pr > best.get(i)[0]) best.set(i, [pr, h]);
  }
  return [...best.keys()].sort((a, b) => a - b).map((i) => {
    const h = best.get(i)[1];
    const t = grid.time(i);
    return note(t, t + 0.35, 0, h.velocity, null, h.drum, h.drum);
  });
}

/** lines: {melody, other_lead, counter, bass, drums} -> {channels, analysis, meta} */
export function arrange(analysis, lines, options = {}) {
  const opts = { ...ARRANGE_DEFAULTS, ...options };
  const grid = new Grid(analysis.beats, opts.subdivisions, analysis.duration);
  const melody = lines.melody || [];
  const otherLead = lines.other_lead || [];
  let leadSrc = [...melody];
  if (opts.fillLeadFromOther && otherLead.length) {
    if (melody.length) {
      const otherFit = phraseOctaveFit(otherLead, ...opts.leadRange, opts.leadTarget);
      const melFit = phraseOctaveFit(melody, ...opts.leadRange, opts.leadTarget);
      leadSrc = fillGaps(melFit, otherFit.map((n) => note(n.start, n.end, n.pitch, n.velocity, null, 'lead')), opts.minGapForFill);
    } else leadSrc = otherLead;
  }
  let lead = quantize(leadSrc, grid, { monophonic: true });
  lead = phraseOctaveFit(lead, ...opts.leadRange, opts.leadTarget);
  for (const n of lead) {
    n.velocity = 0.75 + 0.25 * n.velocity;
    if (n.end - n.start < 1.5 * grid.step) n.instrument = n.instrument || 'short';
  }

  let bass = quantize(lines.bass || [], grid, { monophonic: true });
  if (!bass.length) {
    bass = analysis.chords.filter((c) => c[2] !== null && c[2] !== undefined).map(([s, e, root]) => note(s, e, (root || 0) + 36, 1.0));
    bass = quantize(bass, grid);
  }
  bass = phraseOctaveFit(bass, ...opts.bassRange, opts.bassTarget, 4.0);

  let harmony = [];
  if (opts.harmony === 'auto') harmony = autoHarmony(lines.counter || [], lead, analysis, grid, opts);
  else if (opts.harmony === 'counter') harmony = counterLine(lines.counter || [], lead, analysis, grid, opts);
  else if (opts.harmony === 'arp') harmony = mergeHarmony(chordArpeggios(analysis, grid, opts), echoLine(lead, grid, opts.echoDelaySteps));
  else if (opts.harmony === 'echo') harmony = echoLine(lead, grid, opts.echoDelaySteps);

  const drums = opts.drums ? quantizeDrums(lines.drums || [], grid) : [];
  return {
    channels: { pulse1: lead, pulse2: harmony, triangle: bass, noise: drums },
    analysis,
    meta: { grid_step: grid.step },
  };
}

/** Monophonic bottom line (lowest new note wins). */
export function lowline(notes) {
  const inv = notes.map((n) => note(n.start, n.end, -n.pitch, n.velocity));
  return skyline(inv).map((n) => note(n.start, n.end, -n.pitch, n.velocity));
}
