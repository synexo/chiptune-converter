// node tools/compare/diff_stages.mjs py.json js.json : summary of how far the JS stages are from Python
import { readFileSync } from 'node:fs';
const [pa, ja] = process.argv.slice(2).map((p) => JSON.parse(readFileSync(p)));
const A = pa.arrangement.analysis, B = ja.arrangement.analysis;
const pct = (x) => (100 * x).toFixed(1) + '%';
console.log(`tempo ${A.tempo.toFixed(2)} vs ${B.tempo.toFixed(2)}; key ${A.key_tonic} ${A.key_mode} vs ${B.key_tonic} ${B.key_mode}; tuning ${A.tuning} vs ${B.tuning}`);
const beatsMatch = A.beats.filter((b) => B.beats.some((c) => Math.abs(b - c) < 0.012)).length;
console.log(`beats ${A.beats.length} vs ${B.beats.length}, matched ${pct(beatsMatch / A.beats.length)}; downbeats ${A.downbeats[0]?.toFixed(2)} vs ${B.downbeats[0]?.toFixed(2)}`);
// chord agreement per 50 ms
const chordAt = (ch, t) => { for (const c of ch) if (t >= c[0] && t < c[1]) return c[2] === null ? 'N' : `${c[2]}:${c[3]}`; return 'N'; };
let same = 0, tot = 0;
for (let t = 0; t < A.duration; t += 0.05) { tot++; if (chordAt(A.chords, t) === chordAt(B.chords, t)) same++; }
console.log(`chords: ${A.chords.length} vs ${B.chords.length} segments, same label ${pct(same / tot)} of the time`);
function noteF(ref, est, tol = 0.05) {
  const used = new Set();
  let hit = 0;
  for (const r of ref) {
    const k = est.findIndex((e, i) => !used.has(i) && Math.abs(e.start - r.start) <= tol && Math.round(e.pitch) === Math.round(r.pitch));
    if (k >= 0) { used.add(k); hit++; }
  }
  const p = est.length ? hit / est.length : 1, r = ref.length ? hit / ref.length : 1;
  return p + r ? (2 * p * r) / (p + r) : 0;
}
for (const k of Object.keys(pa.lines)) console.log(`line ${k}: ${pa.lines[k].length} vs ${(ja.lines[k] || []).length} notes, onset+pitch F ${pct(noteF(pa.lines[k], ja.lines[k] || []))}`);
for (const k of Object.keys(pa.arrangement.channels)) console.log(`channel ${k}: ${pa.arrangement.channels[k].length} vs ${ja.arrangement.channels[k].length}, F ${pct(noteF(pa.arrangement.channels[k], ja.arrangement.channels[k]))}`);
