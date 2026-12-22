"""Objective scores for a chiptune cover.

Two families of measures:

* **Ground-truth scores** (synthetic songs): the notes that made the song are
  known, so melody / bass / chords / drums / tempo / key can be scored exactly.
* **Reference-free scores** (real recordings): compare the cover with the
  original audio (harmonic similarity, rhythm agreement, melody and bass
  agreement against an independent transcription of the separated stems) and
  check listening-quality properties (clipping, loudness, coverage, density).

All scores are in [0, 1] (higher is better) unless named otherwise.
"""

from __future__ import annotations

import numpy as np

FR = 100.0  # frames per second for frame-level measures

TRIAD = {"maj": "maj", "7": "maj", "maj7": "maj", "min": "min", "min7": "min", "dim": "dim", "sus4": "sus", "power": "power"}
DRUM_CLASS = {"kick": "kick", "snare": "snare", "rim": "snare", "hat": "hat", "open_hat": "hat",
              "ride": "hat", "crash": "crash"}
CHORD_PCS = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "min7": (0, 3, 7, 10),
             "maj7": (0, 4, 7, 11), "dim": (0, 3, 6), "sus4": (0, 5, 7), "power": (0, 7)}


def _prf(n_match, n_est, n_ref):
    p = n_match / n_est if n_est else 0.0
    r = n_match / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def note_f1(ref, est, onset_tol=0.1, octave_invariant=True):
    """Greedy one-to-one onset+pitch matching. ref/est: lists of (start, end, pitch)."""
    if not ref and not est:
        return 1.0, 1.0, 1.0
    ref = sorted(ref)
    est = sorted(est)
    used = np.zeros(len(est), bool)
    est_on = np.array([e[0] for e in est]) if est else np.zeros(0)
    m = 0
    for s, _, p in ref:
        if est_on.size == 0:
            break
        cand = np.where((~used) & (np.abs(est_on - s) <= onset_tol))[0]
        best, bd = None, 1e9
        for c in cand:
            ep = est[c][2]
            same = (round(ep) - round(p)) % 12 == 0 if octave_invariant else round(ep) == round(p)
            if same and abs(est_on[c] - s) < bd:
                best, bd = c, abs(est_on[c] - s)
        if best is not None:
            used[best] = True
            m += 1
    return _prf(m, len(est), len(ref))


def _roll(notes, duration):
    """Frame-wise pitch class (-1 = silent) of a monophonic line."""
    n = int(np.ceil(duration * FR)) + 1
    pc = np.full(n, -1, dtype=int)
    for s, e, p in sorted(notes):
        a, b = int(s * FR), int(e * FR)
        pc[max(0, a):max(0, min(n, b))] = int(round(p)) % 12
    return pc


def chroma_accuracy(ref, est, duration):
    """Fraction of reference-sounding frames where the estimate plays the same pitch class."""
    r = _roll(ref, duration)
    e = _roll(est, duration)
    voiced = r >= 0
    if voiced.sum() == 0:
        return 1.0 if (e >= 0).sum() == 0 else 0.0
    return float(np.mean(e[voiced] == r[voiced]))


def chord_scores(ref_chords, est_chords, duration):
    """ref/est: [(start, end, root_pc or None, quality)]. Returns (root_acc, majmin_acc)."""
    n = int(np.ceil(duration * FR))

    def lab(chs):
        root = np.full(n, -1)
        q = np.full(n, "", dtype=object)
        for s, e, r, qq in chs:
            a, b = int(max(0, s) * FR), int(min(duration, e) * FR)
            if r is None:
                continue
            root[a:b] = r
            q[a:b] = TRIAD.get(qq, qq)
        return root, q

    rr, rq = lab(ref_chords)
    er, eq = lab(est_chords)
    valid = rr >= 0
    if valid.sum() == 0:
        return 0.0, 0.0
    root_acc = float(np.mean(er[valid] == rr[valid]))
    same_q = (eq[valid] == rq[valid]) | (eq[valid] == "power")  # a power chord fits maj and min
    mm = float(np.mean((er[valid] == rr[valid]) & same_q))
    return root_acc, mm


def harmony_consonance(harm_notes, ref_chords, ref_melody, duration):
    """Share of pulse-2 sounding time whose pitch classes belong to the true chord or melody."""
    n = int(np.ceil(duration * FR))
    allowed = [set() for _ in range(n)]
    for s, e, r, q in ref_chords:
        if r is None:
            continue
        pcs = {(r + i) % 12 for i in CHORD_PCS.get(q, (0, 4, 7))}
        for i in range(int(s * FR), min(n, int(e * FR))):
            allowed[i] |= pcs
    for s, e, p in ref_melody:
        for i in range(int(s * FR), min(n, int(e * FR))):
            allowed[i].add(int(round(p)) % 12)
    good = tot = 0
    for s, e, p, chord in harm_notes:
        pcs = {(int(round(p)) + int(c)) % 12 for c in (chord or (0,))}
        for i in range(int(s * FR), min(n, int(e * FR))):
            tot += 1
            if allowed[i] and pcs <= allowed[i]:
                good += 1
            elif not allowed[i]:
                tot -= 1
    return good / tot if tot else 0.0


_PRIORITY = {"snare": 4, "kick": 3, "crash": 2, "hat": 0}


def audible_hits(hits, window=0.03):
    """The NES has one noise channel, so simultaneous hits collapse to the most
    important one (snare > kick > crash > hat).  The reference is reduced the
    same way before scoring, otherwise every hat under a kick counts as a miss."""
    out = []
    for t, k in sorted(hits):
        cls = DRUM_CLASS.get(k, k)
        if out and t - out[-1][0] <= window:
            if _PRIORITY.get(cls, 0) > _PRIORITY.get(out[-1][1], 0):
                out[-1] = (out[-1][0], cls)
            continue
        out.append((t, cls))
    return out


def drum_scores(ref_hits, est_hits, tol=0.05, reduce_reference=True):
    """ref/est: [(time, kind)]. Returns dict with per-class F1 and any-hit F1."""
    out = {}
    if reduce_reference:
        ref_hits = audible_hits(ref_hits)

    def match(r, e):
        r = sorted(r)
        e = np.array(sorted(e))
        used = np.zeros(e.size, bool)
        m = 0
        for t in r:
            if e.size == 0:
                break
            c = np.where((~used) & (np.abs(e - t) <= tol))[0]
            if c.size:
                used[c[np.argmin(np.abs(e[c] - t))]] = True
                m += 1
        return _prf(m, e.size, len(r))[2]

    out["any"] = match([t for t, _ in ref_hits], [t for t, _ in est_hits])
    for cls in ("kick", "snare", "hat"):
        r = [t for t, k in ref_hits if DRUM_CLASS.get(k) == cls]
        e = [t for t, k in est_hits if DRUM_CLASS.get(k) == cls]
        if r:
            out[cls] = match(r, e)
    return out


def tempo_score(ref_bpm, est_bpm):
    ratio = est_bpm / ref_bpm
    exact = abs(ratio - 1) < 0.04
    octave = any(abs(ratio * k - 1) < 0.04 for k in (0.5, 2.0, 1.5, 2 / 3))
    return 1.0 if exact else (0.5 if octave else 0.0)


def key_score(ref, est):
    (rt, rm), (et, em) = ref, est
    if rt == et and rm == em:
        return 1.0
    if rm == em and ((et - rt) % 12 in (5, 7)):
        return 0.5
    if rm != em:
        rel = (rt + (9 if rm == "major" else 3)) % 12
        if et == rel:
            return 0.3
        if et == rt:
            return 0.2
    return 0.0


def beat_f(ref_beats, est_beats):
    import mir_eval

    r = np.asarray(ref_beats, float)
    e = np.asarray(est_beats, float)
    e = e[e >= 0]
    return float(mir_eval.beat.f_measure(r, e))


# ----------------------------------------------------------------------------- reference-free


def chroma_similarity(orig_harm, render, sr=44100, beats=None):
    """Beat-synchronous chroma cosine similarity between original (no drums) and cover.

    Returns (similarity, similarity minus the best wrong transposition) so a cover
    that is merely 'tonal' does not score well.
    """
    import librosa

    def chroma(y):
        y22 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=22050)
        return librosa.feature.chroma_cqt(y=y22, sr=22050, hop_length=512)

    A = chroma(orig_harm)
    B = chroma(render)
    n = min(A.shape[1], B.shape[1])
    A, B = A[:, :n], B[:, :n]
    if beats is not None:
        fr = np.clip(librosa.time_to_frames(np.asarray(beats), sr=22050, hop_length=512), 0, n)
        A = librosa.util.sync(A, fr)
        B = librosa.util.sync(B, fr)
    act = (A.sum(0) > 0.5) & (B.sum(0) > 0.5)

    def sim(Bx):
        num = (A * Bx).sum(0)
        den = np.linalg.norm(A, axis=0) * np.linalg.norm(Bx, axis=0) + 1e-9
        s = num / den
        return float(np.mean(s[act])) if act.any() else 0.0

    s0 = sim(B)
    others = [sim(np.roll(B, k, axis=0)) for k in range(1, 12)]
    return s0, s0 - max(others)


def onset_agreement(orig_drums, render_noise_times, sr=44100):
    import librosa

    y = orig_drums.mean(axis=1) if orig_drums.ndim == 2 else orig_drums
    if np.sqrt(np.mean(y ** 2)) < 1e-3:
        return None
    on = librosa.onset.onset_detect(y=y, sr=sr, units="time", hop_length=441, delta=0.1)
    return drum_scores([(t, "x") for t in on], [(t, "x") for t in render_noise_times])["any"]


def quality_checks(render, channels, duration, grid_step):
    peak = float(np.abs(render).max())
    clip = float(np.mean(np.abs(render) >= 0.999))
    rms_db = float(20 * np.log10(np.sqrt(np.mean(render.astype(np.float64) ** 2)) + 1e-9))
    q = {"peak": peak, "clipped_fraction": clip, "rms_db": rms_db}
    for ch, notes in channels.items():
        q[f"{ch}_notes_per_s"] = len(notes) / max(duration, 1e-6)
        if notes and ch != "noise":
            short = sum(1 for n in notes if n.end - n.start < 0.95 * grid_step)
            q[f"{ch}_short_frac"] = short / len(notes)
            # overlapping notes on a single channel would be impossible on hardware
            srt = sorted(notes, key=lambda n: n.start)
            q[f"{ch}_overlaps"] = sum(1 for a, b in zip(srt, srt[1:]) if b.start < a.end - 1e-6)
    lead = sorted(channels.get("pulse1", []), key=lambda n: n.start)
    if len(lead) > 1:
        leaps = [abs(b.pitch - a.pitch) for a, b in zip(lead, lead[1:]) if b.start - a.end < 0.5]
        q["lead_big_leap_frac"] = float(np.mean([l > 12 for l in leaps])) if leaps else 0.0
    # how much of the song has something playing
    fr = int(duration * 20) + 1
    on = np.zeros(fr, bool)
    for notes in channels.values():
        for n in notes:
            on[int(n.start * 20):int(n.end * 20) + 1] = True
    q["coverage"] = float(on.mean())
    return q


def melody_f0_agreement(f0_times, f0_midi, confident, lead_notes, duration):
    """Agreement between the lead channel and the sung pitch, frame by frame.

    ``f0_midi`` is a (tuning-corrected) pitch track of the separated vocals and
    ``confident`` marks frames where the singer is clearly audible.  Returns
    (accuracy, coverage): accuracy is the share of confident frames where the
    lead plays the sung pitch class; coverage the share where it plays at all.
    """
    if confident.sum() == 0:
        return None, None
    lead = _roll([(n.start, n.end, n.pitch) for n in lead_notes], duration)
    idx = np.clip(np.round(np.asarray(f0_times) * FR).astype(int), 0, lead.size - 1)
    sounding = lead[idx] >= 0
    pc = np.round(f0_midi) % 12
    hit = sounding & (lead[idx] == pc)
    return float(hit[confident].mean()), float(sounding[confident].mean())


def fit_to_original(notes, orig_beat_chroma, beats, top_k=4):
    """Share of a channel's sounding time whose pitch classes are among the
    ``top_k`` strongest pitch classes of the original (no drums) on that beat.

    A reference-free check that what a channel plays belongs to the song's
    harmony at that moment.  ``orig_beat_chroma`` comes from
    ``librosa.util.sync(chroma, beat_frames)`` (one column per beat interval,
    the first column being before the first beat).
    """
    beats = np.asarray(beats)
    top = np.argsort(-orig_beat_chroma, axis=0)[:top_k]
    good = tot = 0.0
    for n in notes:
        pcs = {(int(round(n.pitch)) + int(c)) % 12 for c in (n.chord or (0,))}
        i0 = int(np.searchsorted(beats, n.start, side="right"))
        i1 = int(np.searchsorted(beats, n.end - 1e-3, side="right"))
        for i in range(i0, min(i1, orig_beat_chroma.shape[1] - 1) + 1):
            col = set(top[:, min(i, top.shape[1] - 1)].tolist())
            tot += 1
            good += len(pcs & col) / len(pcs)
    return good / tot if tot else None
