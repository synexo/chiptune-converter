"""Song analysis: tuning, tempo and beat grid, downbeats, key and chords."""

from __future__ import annotations

import numpy as np

from .ir import Analysis

SR_A = 22050
HOP = 512

# Krumhansl-Kessler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

CHORD_QUALITIES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "dim": (0, 3, 6),
    "sus4": (0, 5, 7),
}
# Not a template: assigned after decoding when a chord has no audible third.
POWER = (0, 7)


def _mono22(y):
    from .audio import resample, to_mono

    return resample(to_mono(y), 44100, SR_A)


def estimate_tuning(harmonic: np.ndarray) -> float:
    import librosa

    x = harmonic[: SR_A * 120]
    if np.sqrt(np.mean(x ** 2)) < 1e-4:
        return 0.0
    return float(librosa.estimate_tuning(y=x, sr=SR_A, bins_per_octave=36))


def beat_grid(mix22: np.ndarray, drums22: np.ndarray | None, duration: float,
              tempo_hint: float | None = None) -> tuple[float, np.ndarray]:
    """Return (bpm, beat_times) covering the whole song."""
    import librosa

    env_mix = librosa.onset.onset_strength(y=mix22, sr=SR_A, hop_length=HOP)
    env = env_mix
    if drums22 is not None:
        d_rms = np.sqrt(np.mean(drums22 ** 2))
        m_rms = np.sqrt(np.mean(mix22 ** 2)) + 1e-9
        if d_rms / m_rms > 0.15:
            env_d = librosa.onset.onset_strength(y=drums22, sr=SR_A, hop_length=HOP)
            n = min(env_d.size, env_mix.size)
            env = 0.65 * env_d[:n] / (env_d[:n].max() + 1e-9) + 0.35 * env_mix[:n] / (env_mix[:n].max() + 1e-9)

    if tempo_hint:
        bpm = float(tempo_hint)
    else:
        bpm = _choose_tempo(env)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=SR_A, hop_length=HOP, bpm=bpm,
                                       tightness=300, units="time", trim=False)
    beats = np.asarray(beats, dtype=np.float64)
    if beats.size < 4:
        period = 60.0 / bpm
        beats = np.arange(0.0, duration + period, period)
    else:
        ibi = np.diff(beats)
        bpm = float(60.0 / np.median(ibi))
        beats = _regularize(beats)
    return bpm, _extend(beats, duration)


def _choose_tempo(env: np.ndarray) -> float:
    """Pick the tempo among metrical relatives of librosa's estimate.

    Each candidate is beat-tracked; it scores high when beats land on strong
    onsets *and* the half-beat positions are weaker (otherwise the candidate is
    probably half the real tempo), times a broad prior centred on 115 BPM.
    """
    import librosa

    tg = librosa.feature.tempo(onset_envelope=env, sr=SR_A, hop_length=HOP, aggregate=None,
                               start_bpm=110, std_bpm=1.0)
    base = float(np.median(tg))
    best, best_score = _fold_tempo(base), -1e9
    mean = env.mean() + 1e-9
    for f in (1.0, 2.0, 0.5, 1.5, 2 / 3, 4 / 3, 3 / 4):
        c = base * f
        if not 55.0 <= c <= 210.0:
            continue
        _, b = librosa.beat.beat_track(onset_envelope=env, sr=SR_A, hop_length=HOP, bpm=c,
                                       tightness=300, units="frames")
        if len(b) < 4:
            continue
        on = env[b].mean() / mean
        half = env[np.clip((b[:-1] + b[1:]) // 2, 0, env.size - 1)].mean() / mean
        real = 60.0 / (np.median(np.diff(b)) * HOP / SR_A)
        prior = np.exp(-0.5 * (np.log2(real / 115.0) / 0.7) ** 2)
        score = (on - 0.5 * half) * prior
        if score > best_score:
            best, best_score = real, score
    return float(best)


def _fold_tempo(bpm: float, lo: float = 60.0, hi: float = 190.0) -> float:
    while bpm < lo:
        bpm *= 2
    while bpm > hi:
        bpm /= 2
    return bpm


def _regularize(beats: np.ndarray) -> np.ndarray:
    """Fill single missing beats and drop spurious extra ones."""
    if beats.size < 4:
        return beats
    period = np.median(np.diff(beats))
    out = [beats[0]]
    for b in beats[1:]:
        gap = b - out[-1]
        if gap < 0.55 * period:
            continue
        n = int(round(gap / period))
        if n >= 2:
            for k in range(1, n):
                out.append(out[-1] + gap / n * 1)
            # recompute evenly between last real beat and this one
        out.append(b)
    return np.array(sorted(out))


def _extend(beats: np.ndarray, duration: float) -> np.ndarray:
    period = float(np.median(np.diff(beats[-8:]))) if beats.size > 2 else 0.5
    head = []
    t = beats[0] - period
    while t > -period * 0.5:
        head.append(t)
        t -= period
    tail = []
    t = beats[-1] + period
    while t < duration + period:
        tail.append(t)
        t += period
    return np.concatenate([np.array(head[::-1]), beats, np.array(tail)])


def beat_sync_chroma(y22: np.ndarray, beats: np.ndarray, tuning: float) -> np.ndarray:
    import librosa

    C = librosa.feature.chroma_cqt(y=y22, sr=SR_A, hop_length=HOP, tuning=tuning, n_chroma=12,
                                   bins_per_octave=36)
    frames = librosa.time_to_frames(beats, sr=SR_A, hop_length=HOP)
    frames = np.clip(frames, 0, C.shape[1])
    return librosa.util.sync(C, frames, aggregate=np.median, pad=True)


def estimate_key(chroma: np.ndarray) -> tuple[int, str, float]:
    prof = chroma.sum(axis=1)
    if prof.sum() <= 0:
        return 0, "major", 0.0
    best = (-2.0, 0, "major")
    for tonic in range(12):
        for mode, p in (("major", _MAJOR), ("minor", _MINOR)):
            r = np.corrcoef(prof, np.roll(p, tonic))[0, 1]
            if r > best[0]:
                best = (r, tonic, mode)
    return best[1], best[2], float(best[0])


def _chord_templates():
    labels, T = [], []
    for root in range(12):
        for q, ivs in CHORD_QUALITIES.items():
            v = np.zeros(12)
            for k, i in enumerate(ivs):
                v[(root + i) % 12] = 1.0 if k < 3 else 0.6
            v[root] += 0.4  # roots are usually the strongest chroma bin
            labels.append((root, q))
            T.append(v / np.linalg.norm(v))
    return labels, np.array(T)


def estimate_chords(chroma_beats: np.ndarray, bass_chroma_beats: np.ndarray | None,
                    key_tonic: int, key_mode: str, self_prob: float = 0.7, sharpness: float = 25.0,
                    key_bonus: float = 0.04, bass_weight: float = 0.5):
    """Viterbi-smoothed chord per beat. Returns list of (root_pc, quality) or None (no chord)."""
    import librosa

    labels, T = _chord_templates()
    X = chroma_beats.copy()
    if bass_chroma_beats is not None:
        # Bass notes say a lot about chord roots.
        X = X + bass_weight * bass_chroma_beats
    energy = X.sum(axis=0)
    norm = X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)
    sim = T @ norm  # (n_labels, n_beats)

    # Prefer chords that belong to the key (diatonic triads) a little.
    scale = np.array([0, 2, 4, 5, 7, 9, 11]) if key_mode == "major" else np.array([0, 2, 3, 5, 7, 8, 10, 11])
    in_key = set(((key_tonic + scale) % 12).tolist())
    prior = np.array([key_bonus if all(((r + i) % 12) in in_key for i in CHORD_QUALITIES[q][:3]) else 0.0
                      for r, q in labels])
    # Sevenths and sus chords only win when clearly better.
    complexity = np.array([0.0 if q in ("maj", "min") else -0.06 for _, q in labels])
    score = sim + prior[:, None] + complexity[:, None]
    n_states = len(labels) + 1
    no_chord = np.full((1, score.shape[1]), 0.55)
    silent = energy < (0.05 * np.median(energy[energy > 0]) if np.any(energy > 0) else 1)
    no_chord[0, silent] = 2.0
    score = np.vstack([score, no_chord])
    prob = np.exp(score * sharpness)
    prob /= prob.sum(axis=0, keepdims=True)
    trans = librosa.sequence.transition_loop(n_states, self_prob)
    path = librosa.sequence.viterbi(prob, trans)
    return [None if s == len(labels) else labels[s] for s in path]


def analyze(mix: np.ndarray, stems: dict, tempo_hint: float | None = None) -> Analysis:
    """Analyse the song using the mix and separated stems (44.1 kHz stereo arrays)."""
    duration = mix.shape[0] / 44100.0
    mix22 = _mono22(mix)
    drums22 = _mono22(stems["drums"]) if "drums" in stems else None
    if "other" in stems:
        harm = stems["other"] + stems.get("bass", 0) + stems.get("vocals", 0)
    else:
        harm = mix
    harm22 = _mono22(harm)

    tuning = estimate_tuning(harm22)
    bpm, beats = beat_grid(mix22, drums22, duration, tempo_hint)

    acc = stems["other"] if "other" in stems else mix
    acc22 = _mono22(acc + 0.5 * stems["bass"]) if "bass" in stems else _mono22(acc)
    chroma_acc = beat_sync_chroma(acc22, beats, tuning)
    chroma_all = beat_sync_chroma(harm22, beats, tuning)
    tonic, mode, _ = estimate_key(chroma_all)
    bass_chroma = beat_sync_chroma(_mono22(stems["bass"]), beats, tuning) if "bass" in stems else None
    chord_seq = estimate_chords(chroma_acc, bass_chroma, tonic, mode)

    # Merge per-beat chords into segments.  chroma has one column per beat interval.
    segs = []
    edges = np.concatenate([[0.0], beats, [duration]])
    for i, ch in enumerate(chord_seq):
        if i + 1 >= edges.size:
            break
        s, e = edges[i], edges[i + 1]
        if segs and segs[-1][2:] == ((ch[0], ch[1]) if ch else (None, None)):
            segs[-1] = (segs[-1][0], e) + segs[-1][2:]
        else:
            segs.append((s, e) + ((ch[0], ch[1]) if ch else (None, None)))

    segs = _mark_power_chords(segs, chroma_acc, edges)
    downbeats = estimate_downbeats(beats, stems, chord_seq)
    return Analysis(duration=duration, tempo=bpm, beats=beats.tolist(), downbeats=downbeats,
                    key_tonic=tonic, key_mode=mode, tuning=tuning, chords=segs, beat_chroma=chroma_all)


def estimate_downbeats(beats: np.ndarray, stems: dict, chord_seq, meter: int = 4) -> list:
    """Pick the bar phase where bass/kick onsets and chord changes line up."""
    import librosa

    src = stems.get("bass")
    if src is None:
        src = stems.get("mix")
    if src is None:
        return beats[::meter].tolist()
    lo = _mono22(src + stems.get("drums", 0) * 0.5)
    env = librosa.onset.onset_strength(y=lo, sr=SR_A, hop_length=HOP, fmax=200, n_mels=32)
    fr = np.clip(librosa.time_to_frames(beats, sr=SR_A, hop_length=HOP), 0, env.size - 1)
    strength = env[fr]
    change = np.zeros(beats.size)
    for i in range(1, min(len(chord_seq), beats.size)):
        if chord_seq[i] != chord_seq[i - 1]:
            change[i] = 1.0
    strength = strength / (strength.max() + 1e-9) + 0.8 * change
    scores = [strength[k::meter].mean() for k in range(meter)]
    k = int(np.argmax(scores))
    return beats[k::meter].tolist()


def _mark_power_chords(segs, chroma, edges):
    """Label chords whose third is (nearly) absent as 'power' (root + fifth)."""
    out = []
    for s, e, root, q in segs:
        if root is None or q not in ("maj", "min"):
            out.append((s, e, root, q))
            continue
        cols = [i for i in range(chroma.shape[1]) if i + 1 < edges.size and edges[i] >= s - 1e-6 and edges[i + 1] <= e + 1e-6]
        if not cols:
            out.append((s, e, root, q))
            continue
        c = chroma[:, cols].mean(axis=1)
        third = max(c[(root + 3) % 12], c[(root + 4) % 12])
        ref = max(c[root], c[(root + 7) % 12])
        out.append((s, e, root, "power" if third < 0.22 * ref else q))
    return out
