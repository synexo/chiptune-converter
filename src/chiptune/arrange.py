"""Arrangement: decide what each of the four NES channels plays.

* pulse 1 (lead)    - the vocal melody, or the main instrumental line when nobody sings
* pulse 2 (harmony) - the song's chords as fast arpeggios (the classic NES trick for
                      playing chords on a single voice), or an echo of the lead
* triangle (bass)   - the bass line
* noise (drums)     - kick, snare, hi-hat and crash hits

Everything is snapped to a beat-synchronous grid so the cover keeps the song's
groove even when the original drifts in tempo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import CHORD_QUALITIES, POWER
from .ir import Analysis, Arrangement, Note


@dataclass
class ArrangeOptions:
    subdivisions: int = 4            # grid steps per beat (4 = sixteenth notes)
    lead_range: tuple = (60, 86)
    lead_target: float = 72.0        # median pitch the lead is moved towards
    harmony_range: tuple = (52, 74)
    bass_range: tuple = (31, 62)
    bass_target: float = 43.0
    harmony: str = "auto"            # 'auto' | 'arp' | 'counter' | 'echo' | 'off'
    arp_rhythm: str = "beat"         # 'beat' | 'bar' | 'chord'
    arp_sevenths: bool = False       # arpeggiate 7ths too (only triads by default)
    fill_lead_from_other: bool = True
    min_gap_for_fill: float = 1.5    # seconds without vocals before an instrument takes the lead
    echo_delay_steps: int = 3
    drums: bool = True


class Grid:
    def __init__(self, beats, subdiv: int, duration: float):
        beats = np.asarray(beats, dtype=np.float64)
        pts = []
        for a, b in zip(beats[:-1], beats[1:]):
            pts.extend(a + (b - a) * np.arange(subdiv) / subdiv)
        pts.append(beats[-1])
        g = np.array(pts)
        g = g[(g > -0.5) & (g < duration + 2.0)]
        self.t = g
        self.subdiv = subdiv
        self.beats = beats

    def idx(self, t):
        i = np.searchsorted(self.t, t)
        i = np.clip(i, 1, self.t.size - 1)
        left = self.t[i - 1]
        right = self.t[i]
        return np.where(np.abs(t - left) <= np.abs(right - t), i - 1, i)

    def time(self, i):
        return self.t[np.clip(i, 0, self.t.size - 1)]

    @property
    def step(self) -> float:
        return float(np.median(np.diff(self.t)))


def quantize(notes: list[Note], grid: Grid, min_steps: int = 1, monophonic: bool = True,
             max_steps: int | None = None) -> list[Note]:
    """Snap notes to the grid; in monophonic mode resolve collisions by salience."""
    if not notes:
        return []
    starts = grid.idx(np.array([n.start for n in notes]))
    ends = grid.idx(np.array([n.end for n in notes]))
    q = []
    for n, s, e in zip(notes, starts, ends):
        e = max(e, s + min_steps)
        if max_steps:
            e = min(e, s + max_steps)
        q.append((int(s), int(e), n))
    if monophonic:
        best = {}
        for s, e, n in q:
            sal = n.velocity * (e - s) ** 0.5
            if s not in best or sal > best[s][3]:
                best[s] = (s, e, n, sal)
        q = sorted([(s, e, n) for s, e, n, _ in best.values()], key=lambda x: x[0])
        for i in range(len(q) - 1):
            s, e, n = q[i]
            if e > q[i + 1][0]:
                q[i] = (s, q[i + 1][0], n)
    out = []
    for s, e, n in q:
        if e <= s:
            continue
        out.append(Note(float(grid.time(s)), float(grid.time(e)), n.pitch, n.velocity,
                        n.chord, n.instrument, n.drum))
    return out


def octave_fit(notes: list[Note], lo: int, hi: int, target: float) -> list[Note]:
    """Shift a whole line by octaves towards ``target``, then fold strays into range."""
    if not notes:
        return notes
    med = float(np.median([n.pitch for n in notes]))
    shift = 12 * round((target - med) / 12.0)
    out = []
    for n in notes:
        p = n.pitch + shift
        while p < lo:
            p += 12
        while p > hi:
            p -= 12
        out.append(Note(n.start, n.end, p, n.velocity, n.chord, n.instrument, n.drum))
    return out


def phrase_octave_fit(notes: list[Note], lo, hi, target, gap: float = 2.0) -> list[Note]:
    """Octave-fit each phrase separately (phrases are split by long rests)."""
    if not notes:
        return notes
    notes = sorted(notes, key=lambda n: n.start)
    phrases, cur = [], [notes[0]]
    for n in notes[1:]:
        if n.start - cur[-1].end > gap:
            phrases.append(cur)
            cur = [n]
        else:
            cur.append(n)
    phrases.append(cur)
    global_med = float(np.median([n.pitch for n in notes]))
    shift = 12 * round((target - global_med) / 12.0)
    out = []
    for ph in phrases:
        med = float(np.median([n.pitch for n in ph])) + shift
        extra = 0
        if med < lo + 4:
            extra = 12
        elif med > hi - 4:
            extra = -12
        for n in ph:
            p = n.pitch + shift + extra
            while p < lo:
                p += 12
            while p > hi:
                p -= 12
            out.append(Note(n.start, n.end, p, n.velocity, n.chord, n.instrument, n.drum))
    return out


def skyline(notes: list[Note], min_amp: float = 0.0, continuations: bool = False) -> list[Note]:
    """Monophonic top line from polyphonic notes (highest sounding pitch wins).

    Only notes that *start* in a free slot are used; tails of lower notes that
    began under a higher note (sustained pads, held chords) are not resumed
    unless ``continuations`` is set.
    """
    notes = drop_overtones([n for n in notes if n.velocity >= min_amp])
    notes = sorted(notes, key=lambda n: (n.start, -n.pitch))
    out: list[Note] = []
    for n in notes:
        if out and n.start < out[-1].end:
            prev = out[-1]
            if n.pitch > prev.pitch:
                if n.start - prev.start < 0.03:
                    out[-1] = n
                else:
                    prev.end = n.start
                    out.append(Note(n.start, n.end, n.pitch, n.velocity))
            elif continuations and n.end > prev.end and n.end - prev.end > 0.1:
                out.append(Note(prev.end, n.end, n.pitch, n.velocity))
            continue
        out.append(Note(n.start, n.end, n.pitch, n.velocity))
    return [n for n in out if n.end - n.start > 0.05]


_OVERTONES = (12, 19, 24, 28, 31, 36)


def drop_overtones(notes: list[Note], onset_tol: float = 0.06) -> list[Note]:
    """Remove notes that are just overtones of a simultaneous lower note.

    Transcription models sometimes report the 2nd/3rd/4th harmonic of a bright
    sound as a note of its own; on a single NES voice that would replace the
    real melody note with one an octave-and-a-fifth higher.
    """
    if not notes:
        return notes
    srt = sorted(notes, key=lambda n: n.start)
    starts = np.array([n.start for n in srt])
    keep = []
    for n in srt:
        lo = np.searchsorted(starts, n.start - onset_tol)
        hi = np.searchsorted(starts, n.start + onset_tol, side="right")
        harmonic = False
        for m in srt[lo:hi]:
            d = n.pitch - m.pitch
            if d in _OVERTONES and n.velocity < 0.9 * m.velocity and m.end > n.start:
                harmonic = True
                break
        if not harmonic:
            keep.append(n)
    return keep


def register_filter(notes: list[Note], margin: float = 0.0, window: float = 4.0) -> list[Note]:
    """Drop notes below the local median pitch (accompaniment rather than tune)."""
    if not notes:
        return notes
    st = np.array([n.start for n in notes])
    p = np.array([n.pitch for n in notes])
    return [n for n in notes if n.pitch >= np.median(p[np.abs(st - n.start) <= window]) + margin]


def lowline(notes: list[Note]) -> list[Note]:
    inv = [Note(n.start, n.end, -n.pitch, n.velocity) for n in notes]
    return [Note(n.start, n.end, -n.pitch, n.velocity) for n in skyline(inv)]


def fill_gaps(primary: list[Note], secondary: list[Note], min_gap: float, pad: float = 0.15) -> list[Note]:
    """Add secondary notes only where the primary line rests for at least ``min_gap``."""
    primary = sorted(primary, key=lambda n: n.start)
    gaps = []
    t = 0.0
    for n in primary:
        if n.start - t >= min_gap:
            gaps.append((t + pad, n.start - pad))
        t = max(t, n.end)
    gaps.append((t + pad, 1e9))
    extra = []
    for n in secondary:
        for a, b in gaps:
            if n.start >= a and n.end <= b + 0.2:
                extra.append(Note(n.start, min(n.end, b + 0.2), n.pitch, n.velocity, instrument=n.instrument))
                break
    return sorted(primary + extra, key=lambda n: n.start)


def chord_arpeggios(analysis: Analysis, grid: Grid, opts: ArrangeOptions, lead: list[Note]) -> list[Note]:
    """One arpeggiated note per beat (or bar) following the chord progression."""
    lo, hi = opts.harmony_range
    out = []
    beats = np.asarray(analysis.beats)
    down = set(np.round(np.asarray(analysis.downbeats), 3).tolist())
    prev_base = None
    for (s, e, root, q) in analysis.chords:
        if root is None or e - s < 0.15:
            continue
        ivs = POWER if q == "power" else CHORD_QUALITIES.get(q, (0, 4, 7))
        if not opts.arp_sevenths:
            ivs = ivs[:3]
        # choose an inversion/octave close to the previous chord (smooth voice leading)
        cands = []
        for octv in range(3, 7):
            base = 12 * octv + root
            if lo <= base <= hi - 7:
                cands.append(base)
        if not cands:
            cands = [12 * 4 + root]
        if prev_base is None:
            base = min(cands, key=lambda b: abs(b - (lo + hi) / 2 + 4))
        else:
            base = min(cands, key=lambda b: abs(b - prev_base))
        prev_base = base
        chord = tuple(int(i) for i in ivs)
        if len(chord) == 2:
            chord = chord + (12,)
        # retrigger points
        inside = beats[(beats >= s - 1e-3) & (beats < e - 1e-3)]
        if opts.arp_rhythm == "bar":
            inside = np.array([b for b in inside if round(b, 3) in down] or [s])
        elif opts.arp_rhythm == "chord":
            inside = np.array([s])
        pts = sorted(set([s] + inside.tolist()))
        for i, t0 in enumerate(pts):
            t1 = pts[i + 1] if i + 1 < len(pts) else e
            if t1 - t0 < 0.08:
                continue
            out.append(Note(t0, t1, base, 0.85, chord=chord, instrument="arp"))
    return quantize(out, grid, monophonic=True)


def counter_line(counter: list[Note], lead: list[Note], analysis: Analysis, grid: Grid,
                 opts: ArrangeOptions) -> list[Note]:
    """Pulse 2 plays the accompaniment's own top line (a riff, a guitar or piano
    part) where there is one, and chord arpeggios where there is not."""
    lo, hi = opts.harmony_range[0], opts.lead_range[1] - 5
    line = quantize(counter, grid, monophonic=True)
    line = phrase_octave_fit(line, lo, hi, (lo + hi) / 2 - 2)
    for n in line:
        n.instrument = "counter"
        n.velocity = 0.6 + 0.3 * n.velocity
    arps = chord_arpeggios(analysis, grid, opts, lead)
    return merge_harmony(line, arps, min_gap=2 * 60.0 / max(analysis.tempo, 1))


def fit_to_song(notes: list[Note], analysis: Analysis, top_k: int = 4) -> float | None:
    """Share of the notes' sounding beats whose pitch classes are among the
    strongest pitch classes of the original at that beat (None if unknown)."""
    C = analysis.beat_chroma
    if C is None or not notes:
        return None
    beats = np.asarray(analysis.beats)
    top = np.argsort(-np.asarray(C), axis=0)[:top_k]
    good = tot = 0.0
    for n in notes:
        pcs = {(int(round(n.pitch)) + int(c)) % 12 for c in (n.chord or (0,))}
        i0 = int(np.searchsorted(beats, n.start, side="right"))
        i1 = int(np.searchsorted(beats, n.end - 1e-3, side="right"))
        for i in range(i0, min(i1, top.shape[1] - 1) + 1):
            tot += 1
            good += len(pcs & set(top[:, i].tolist())) / len(pcs)
    return good / tot if tot else None


def auto_harmony(counter: list[Note], lead: list[Note], analysis: Analysis, grid: Grid,
                 opts: ArrangeOptions, bars: int = 4) -> list[Note]:
    """Choose, section by section, between the accompaniment's own line and
    chord arpeggios: whichever fits the original harmony better there.  Riffs
    keep their character; vague or busy accompaniment becomes clean arpeggios."""
    arps = chord_arpeggios(analysis, grid, opts, lead)
    if not counter:
        return arps
    line = quantize(counter, grid, monophonic=True)
    lo, hi = opts.harmony_range[0], opts.lead_range[1] - 5
    line = phrase_octave_fit(line, lo, hi, (lo + hi) / 2 - 2)
    for n in line:
        n.instrument = "counter"
        n.velocity = 0.6 + 0.3 * n.velocity
    beat = 60.0 / max(analysis.tempo, 1.0)
    win = bars * 4 * beat
    out = []
    t = 0.0
    while t < analysis.duration:
        seg_c = [n for n in line if t <= n.start < t + win]
        seg_a = [n for n in arps if t <= n.start < t + win]
        fc, fa = fit_to_song(seg_c, analysis), fit_to_song(seg_a, analysis)
        busy_enough = len(seg_c) >= bars * 2  # at least ~2 notes a bar
        if seg_c and busy_enough and fc is not None and (fa is None or fc >= fa - 0.03):
            out.extend(seg_c)
        else:
            out.extend(seg_a)
        t += win
    out.sort(key=lambda n: n.start)
    for a, b in zip(out, out[1:]):
        if b.start < a.end:
            a.end = b.start
    return [n for n in out if n.end - n.start > 1e-3]


def echo_line(lead: list[Note], grid: Grid, delay_steps: int) -> list[Note]:
    d = grid.step * delay_steps
    return quantize([Note(n.start + d, n.end + d, n.pitch, n.velocity * 0.9, instrument="echo") for n in lead],
                    grid, monophonic=True)


def merge_harmony(primary: list[Note], fallback: list[Note], min_gap: float = 0.0) -> list[Note]:
    """Keep ``primary`` and use ``fallback`` notes only where primary is silent
    (for at least ``min_gap`` seconds around them)."""
    if not primary:
        return fallback
    covered = [(n.start - min_gap / 2, n.end + min_gap / 2) for n in primary]
    out = list(primary)
    for n in fallback:
        if not any(a < n.end and n.start < b for a, b in covered):
            out.append(n)
    return sorted(out, key=lambda n: n.start)


def clean_line(notes: list[Note], min_dur: float) -> list[Note]:
    return [n for n in notes if n.end - n.start >= min_dur - 1e-6]


def arrange(analysis: Analysis, lines: dict, opts: ArrangeOptions | None = None) -> Arrangement:
    """``lines`` holds transcriptions: 'melody', 'other_lead', 'bass', 'drums' (lists of Note)."""
    opts = opts or ArrangeOptions()
    grid = Grid(analysis.beats, opts.subdivisions, analysis.duration)

    melody = lines.get("melody", [])
    other_lead = lines.get("other_lead", [])
    lead_src = list(melody)
    if opts.fill_lead_from_other and other_lead:
        if melody:
            other_fit = phrase_octave_fit(other_lead, *opts.lead_range, opts.lead_target)
            mel_fit = phrase_octave_fit(melody, *opts.lead_range, opts.lead_target)
            lead_src = fill_gaps(mel_fit, [Note(n.start, n.end, n.pitch, n.velocity, instrument="lead") for n in other_fit],
                                 opts.min_gap_for_fill)
        else:
            lead_src = other_lead
    lead = quantize(lead_src, grid, monophonic=True)
    lead = phrase_octave_fit(lead, *opts.lead_range, opts.lead_target)
    for n in lead:
        n.velocity = 0.75 + 0.25 * n.velocity
        if n.end - n.start < 1.5 * grid.step:
            n.instrument = n.instrument or "short"

    bass = quantize(lines.get("bass", []), grid, monophonic=True)
    if not bass:
        bass = [Note(s, e, (root or 0) + 36, 1.0) for s, e, root, q in analysis.chords if root is not None]
        bass = quantize(bass, grid)
    bass = phrase_octave_fit(bass, *opts.bass_range, opts.bass_target, gap=4.0)

    harmony = []
    if opts.harmony == "auto":
        harmony = auto_harmony(lines.get("counter", []), lead, analysis, grid, opts)
    elif opts.harmony == "counter":
        harmony = counter_line(lines.get("counter", []), lead, analysis, grid, opts)
    elif opts.harmony == "arp":
        arps = chord_arpeggios(analysis, grid, opts, lead)
        harmony = merge_harmony(arps, echo_line(lead, grid, opts.echo_delay_steps))
    elif opts.harmony == "echo":
        harmony = echo_line(lead, grid, opts.echo_delay_steps)

    drums = []
    if opts.drums:
        drums = _quantize_drums(lines.get("drums", []), grid)

    return Arrangement(
        channels={"pulse1": lead, "pulse2": harmony, "triangle": bass, "noise": drums},
        analysis=analysis,
        meta={"grid_step": grid.step},
    )


_DRUM_PRIORITY = {"snare": 4, "kick": 3, "crash": 2, "open_hat": 1, "hat": 0}


def _quantize_drums(hits: list[Note], grid: Grid) -> list[Note]:
    if not hits:
        return []
    idx = grid.idx(np.array([h.start for h in hits]))
    best = {}
    for i, h in zip(idx, hits):
        pr = _DRUM_PRIORITY.get(h.drum or "snare", 0) + h.velocity * 0.5
        if i not in best or pr > best[i][0]:
            best[i] = (pr, h)
    out = []
    for i in sorted(best):
        h = best[i][1]
        t = float(grid.time(i))
        out.append(Note(t, t + 0.35, 0, h.velocity, drum=h.drum, instrument=h.drum))
    return out
