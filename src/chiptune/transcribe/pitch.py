"""Monophonic pitch tracking and note segmentation (vocals, bass, solo lines)."""

from __future__ import annotations

import numpy as np

from ..ir import Note

SR = 22050
HOP = 256
FPS = SR / HOP


def track(y22: np.ndarray, fmin: float, fmax: float, frame_length: int = 2048):
    """pYIN pitch track. Returns (times, midi_float with NaN for unvoiced, voiced_prob, rms_db)."""
    import librosa

    f0, voiced, prob = librosa.pyin(
        y22, fmin=fmin, fmax=fmax, sr=SR, frame_length=frame_length, hop_length=HOP,
        fill_na=np.nan, center=True, max_transition_rate=36.0, switch_prob=0.02,
        no_trough_prob=0.01,
    )
    rms = librosa.feature.rms(y=y22, frame_length=frame_length, hop_length=HOP, center=True)[0]
    n = min(f0.size, rms.size)
    f0, prob, rms = f0[:n], prob[:n], rms[:n]
    midi = librosa.hz_to_midi(f0)
    rms_db = 20 * np.log10(rms + 1e-9)
    times = np.arange(n) / FPS
    return times, midi, prob, rms_db


def stem_onsets(y22: np.ndarray, delta: float = 0.07) -> np.ndarray:
    import librosa

    env = librosa.onset.onset_strength(y=y22, sr=SR, hop_length=HOP)
    return librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, units="time",
                                      backtrack=False, delta=delta, wait=3)


def _key_round(m: float, in_key: set | None) -> int:
    lo, hi = int(np.floor(m)), int(np.floor(m)) + 1
    frac = m - lo
    if in_key is not None and 0.3 < frac < 0.7:
        a, b = (lo % 12) in in_key, (hi % 12) in in_key
        if a and not b:
            return lo
        if b and not a:
            return hi
    return int(round(m))


def segment(times, midi, prob, rms_db, onsets=(), tuning: float = 0.0,
            gate_db: float = -45.0, rel_gate_db: float = -32.0, min_dur: float = 0.07,
            split_semitones: float = 0.75, split_frames: int = 4, in_key: set | None = None,
            prob_thresh: float = 0.15) -> list[Note]:
    """Turn a frame-wise pitch track into notes.

    Notes break at silences, at detected onsets and where the pitch moves by more
    than ``split_semitones`` for ``split_frames`` frames (so vibrato and scoops
    stay inside one note while real melodic steps start a new one).
    """
    from scipy.ndimage import median_filter

    n = midi.size
    if n == 0:
        return []
    m = midi - tuning
    loud_ref = np.percentile(rms_db, 98)
    active = (~np.isnan(m)) & (prob > prob_thresh) & (rms_db > gate_db) & (rms_db > loud_ref + rel_gate_db)
    mf = m.copy()
    mf[~active] = np.nan
    # median filter on voiced runs only
    filled = np.where(np.isnan(mf), 0.0, mf)
    sm = median_filter(filled, size=5, mode="nearest")
    sm[~active] = np.nan

    onset_frames = set(np.round(np.asarray(onsets) * FPS).astype(int).tolist())
    notes: list[Note] = []
    by_onset: list[bool] = []
    cur: list[int] = []
    state = {"onset": False}

    def flush():
        if not cur:
            return
        seg = sm[cur]
        seg = seg[~np.isnan(seg)]
        if seg.size == 0:
            return
        t0 = times[cur[0]]
        t1 = times[cur[-1]] + 1.0 / FPS
        if t1 - t0 < min_dur:
            return
        # Ignore the first frames (scoops) when picking the pitch.
        core = seg[min(len(seg) // 4, 4):] if seg.size > 8 else seg
        pitch = _key_round(float(np.median(core)), in_key)
        vel = float(np.clip((np.max(rms_db[cur]) - loud_ref + 30) / 30, 0.25, 1.0))
        notes.append(Note(float(t0), float(t1), pitch, vel))
        by_onset.append(state["onset"])

    i = 0
    while i < n:
        if not active[i]:
            flush()
            cur = []
            state["onset"] = False
            i += 1
            continue
        if cur:
            ref = np.nanmedian(sm[cur[-min(len(cur), 10):]])
            # pitch-change split: look ahead for a sustained move
            ahead = sm[i:i + split_frames]
            moved = ahead.size == split_frames and np.all(np.abs(ahead - ref) > split_semitones)
            onset_here = any(f in onset_frames for f in (i - 1, i, i + 1)) and len(cur) * HOP / SR > 0.09
            if moved or onset_here:
                flush()
                cur = []
                state["onset"] = bool(onset_here and not moved)
        cur.append(i)
        i += 1
    flush()
    return _merge_same(notes, by_onset)


def _merge_same(notes: list[Note], by_onset: list[bool], gap: float = 0.03) -> list[Note]:
    out: list[Note] = []
    for nt, rearticulated in zip(notes, by_onset):
        if out and out[-1].pitch == nt.pitch and nt.start - out[-1].end < gap and not rearticulated:
            out[-1].end = nt.end
            out[-1].velocity = max(out[-1].velocity, nt.velocity)
        else:
            out.append(nt)
    return out


def split_at_onsets(notes: list[Note], onsets, min_piece: float = 0.07, guard: float = 0.05) -> list[Note]:
    """Re-articulate long notes where the stem has a clear onset inside them."""
    onsets = np.sort(np.asarray(onsets, dtype=float))
    out = []
    for n in notes:
        inner = onsets[(onsets > n.start + max(min_piece, guard)) & (onsets < n.end - min_piece)]
        cuts = [n.start] + inner.tolist() + [n.end]
        for a, b in zip(cuts[:-1], cuts[1:]):
            out.append(Note(a, b, n.pitch, n.velocity, n.chord, n.instrument, n.drum))
    return out


def band_onsets(y22: np.ndarray, fmin: float = 0.0, fmax: float | None = None, delta: float = 0.07,
                wait: int = 3) -> np.ndarray:
    import librosa

    S = np.abs(librosa.stft(y22, n_fft=2048, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    sel = (freqs >= fmin) & (freqs <= (fmax or SR / 2))
    env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[sel], ref=np.max), sr=SR, hop_length=HOP)
    return librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, units="time",
                                      delta=delta, wait=wait)
