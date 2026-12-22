"""Turn separated stems into note lists."""

from __future__ import annotations

import numpy as np

from ..audio import resample, to_mono
from ..ir import Note
from . import pitch as _pitch
from .drums import transcribe_drums

SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10, 11]}


def _22(y):
    return resample(to_mono(y), 44100, 22050)


def key_set(tonic: int, mode: str) -> set:
    return set(((tonic + np.array(SCALES[mode])) % 12).tolist())


def vocal_presence(vocals: np.ndarray, mix: np.ndarray) -> float:
    """Fraction of the song where the vocal stem is clearly audible."""
    v = to_mono(vocals)
    m = to_mono(mix)
    hop = 4410
    n = min(v.size, m.size) // hop
    if n == 0:
        return 0.0
    ve = np.sqrt((v[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    me = np.sqrt((m[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-9
    return float(np.mean((ve / me > 0.18) & (ve > 3e-3)))


def melody_from_vocals(vocals, analysis, **kw) -> list[Note]:
    y = _22(vocals)
    times, midi, prob, rms_db = _pitch.track(y, fmin=70.0, fmax=1100.0)
    ons = _pitch.stem_onsets(y, delta=0.12)
    params = dict(min_dur=0.05, rel_gate_db=-40.0, prob_thresh=0.05, split_semitones=0.6)
    params.update(kw)
    return _pitch.segment(times, midi, prob, rms_db, onsets=ons, tuning=analysis.tuning,
                          in_key=key_set(analysis.key_tonic, analysis.key_mode), **params)


def bass_line(bass, analysis, onset_thresh=0.6, voice_thresh=0.45, onset_delta=0.2) -> list[Note]:
    """Bass line: Basic Pitch activations decoded as one low line, re-articulated
    at the stem's low-frequency onsets (Basic Pitch alone merges repeated notes)."""
    from . import basic_pitch_lite as BP

    y = _22(bass)
    out = BP.run_model(y)
    raw = BP.mono_decode(out, 24, 64, prefer="low", onset_thresh=onset_thresh, voice_thresh=voice_thresh)
    shift = round(analysis.tuning) if abs(analysis.tuning) > 0.5 else 0
    notes = [Note(s, e, p - shift, float(np.clip(a * 1.5, 0.3, 1.0))) for s, e, p, a in raw]
    ons = _pitch.band_onsets(y, 0.0, 300.0, delta=onset_delta)
    return _pitch.split_at_onsets(notes, ons)


def polyphonic_notes(y, analysis, min_midi=None, max_midi=None, onset_thresh=0.5, frame_thresh=0.3):
    from .basic_pitch_lite import transcribe

    raw, _ = transcribe(_22(y), onset_thresh=onset_thresh, frame_thresh=frame_thresh,
                        min_note_len=8, min_midi=min_midi, max_midi=max_midi)
    shift = round(analysis.tuning) if abs(analysis.tuning) > 0.5 else 0
    return [Note(s, e, p - shift, float(np.clip(a * 1.6, 0.2, 1.0))) for s, e, p, a in raw]
