# Portions of this file are adapted from Spotify's Basic Pitch
# (https://github.com/spotify/basic-pitch), Copyright 2022 Spotify AB,
# licensed under the Apache License, Version 2.0. See THIRD_PARTY_NOTICES.md.
# The bundled model file ``models/basic_pitch_nmp.onnx`` is Basic Pitch's
# ICASSP 2022 model, also Apache-2.0.
"""Polyphonic note transcription with Basic Pitch, using only onnxruntime.

The upstream ``basic-pitch`` package pins old TensorFlow versions, which makes
it hard to install on current Python.  This module runs the same ONNX model
directly and keeps the upstream note-decoding logic.
"""

from __future__ import annotations

from importlib import resources

import numpy as np
import scipy.signal

FFT_HOP = 256
AUDIO_SAMPLE_RATE = 22050
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE // FFT_HOP
AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * 2 - FFT_HOP
ANNOT_N_FRAMES = ANNOTATIONS_FPS * 2
MIDI_OFFSET = 21
MAX_FREQ_IDX = 87
N_OVERLAP_FRAMES = 30

_session = None


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort

        path = resources.files("chiptune.models").joinpath("basic_pitch_nmp.onnx")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        _session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return _session


def run_model(audio_22k: np.ndarray, batch: int = 8) -> dict:
    """Run the network on mono audio at 22050 Hz. Returns note/onset/contour."""
    sess = _get_session()
    overlap_len = N_OVERLAP_FRAMES * FFT_HOP
    hop = AUDIO_N_SAMPLES - overlap_len
    x = np.concatenate([np.zeros(overlap_len // 2, np.float32), audio_22k.astype(np.float32)])
    windows = []
    for i in range(0, x.shape[0], hop):
        w = x[i:i + AUDIO_N_SAMPLES]
        if w.shape[0] < AUDIO_N_SAMPLES:
            w = np.pad(w, (0, AUDIO_N_SAMPLES - w.shape[0]))
        windows.append(w)
    outs = {"note": [], "onset": [], "contour": []}
    for b in range(0, len(windows), batch):
        xb = np.stack(windows[b:b + batch])[:, :, None]
        contour, note, onset = None, None, None
        res = sess.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
            {"serving_default_input_2:0": xb},
        )
        for k, v in zip(["note", "onset", "contour"], res):
            outs[k].append(v)
    n_out = int(np.floor(audio_22k.shape[0] * (ANNOTATIONS_FPS / AUDIO_SAMPLE_RATE)))
    result = {}
    n_olap = N_OVERLAP_FRAMES // 2
    for k, v in outs.items():
        v = np.concatenate(v)[:, n_olap:-n_olap, :]
        result[k] = v.reshape(-1, v.shape[2])[:n_out]
    return result


def model_frames_to_time(n_frames: int) -> np.ndarray:
    original_times = np.arange(n_frames) * FFT_HOP / AUDIO_SAMPLE_RATE
    window_numbers = np.floor(np.arange(n_frames) / ANNOT_N_FRAMES)
    window_offset = (FFT_HOP / AUDIO_SAMPLE_RATE) * (ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / FFT_HOP)) + 0.0018
    return original_times - (window_offset * window_numbers)


def _inferred_onsets(onsets, frames, n_diff=2):
    diffs = []
    for n in range(1, n_diff + 1):
        app = np.concatenate([np.zeros((n, frames.shape[1])), frames])
        diffs.append(app[n:, :] - app[:-n, :])
    fd = np.min(diffs, axis=0)
    fd[fd < 0] = 0
    fd[:n_diff, :] = 0
    if fd.max() > 0:
        fd = np.max(onsets) * fd / np.max(fd)
    return np.max([onsets, fd], axis=0)


def notes_from_output(out: dict, onset_thresh=0.5, frame_thresh=0.3, min_note_len=11,
                      min_midi=None, max_midi=None, infer_onsets=True, melodia_trick=True,
                      energy_tol=11):
    """Decode model output into ``[(start_s, end_s, midi, amplitude)]`` (upstream algorithm)."""
    frames = out["note"].copy()
    onsets = out["onset"].copy()
    n_frames = frames.shape[0]
    if max_midi is not None:
        i = int(max_midi - MIDI_OFFSET)
        onsets[:, i:] = 0
        frames[:, i:] = 0
    if min_midi is not None:
        i = int(min_midi - MIDI_OFFSET)
        onsets[:, :max(0, i)] = 0
        frames[:, :max(0, i)] = 0
    if infer_onsets:
        onsets = _inferred_onsets(onsets, frames)

    peak = np.zeros(onsets.shape)
    peaks = scipy.signal.argrelmax(onsets, axis=0)
    peak[peaks] = onsets[peaks]
    t_idx, f_idx = np.where(peak >= onset_thresh)
    t_idx, f_idx = t_idx[::-1], f_idx[::-1]
    remaining = frames.copy()
    events = []
    for start, fi in zip(t_idx, f_idx):
        if start >= n_frames - 1:
            continue
        i, k = start + 1, 0
        while i < n_frames - 1 and k < energy_tol:
            k = k + 1 if remaining[i, fi] < frame_thresh else 0
            i += 1
        i -= k
        if i - start <= min_note_len:
            continue
        remaining[start:i, fi] = 0
        if fi < MAX_FREQ_IDX:
            remaining[start:i, fi + 1] = 0
        if fi > 0:
            remaining[start:i, fi - 1] = 0
        events.append((start, i, fi + MIDI_OFFSET, float(np.mean(frames[start:i, fi]))))

    if melodia_trick:
        while np.max(remaining) > frame_thresh:
            mid, fi = np.unravel_index(np.argmax(remaining), remaining.shape)
            remaining[mid, fi] = 0
            i, k = mid + 1, 0
            while i < n_frames - 1 and k < energy_tol:
                k = k + 1 if remaining[i, fi] < frame_thresh else 0
                remaining[i, max(0, fi - 1):fi + 2] = 0
                i += 1
            end = i - 1 - k
            i, k = mid - 1, 0
            while i > 0 and k < energy_tol:
                k = k + 1 if remaining[i, fi] < frame_thresh else 0
                remaining[i, max(0, fi - 1):fi + 2] = 0
                i -= 1
            begin = i + 1 + k
            if end - begin <= min_note_len:
                continue
            events.append((begin, end, fi + MIDI_OFFSET, float(np.mean(frames[begin:end, fi]))))

    times = model_frames_to_time(n_frames + 1)
    return [(float(times[s]), float(times[min(e, n_frames)]), int(p), a) for s, e, p, a in events]


def transcribe(audio_22k: np.ndarray, **kw):
    """Convenience: model + decoding. Returns (notes, raw_output)."""
    out = run_model(audio_22k)
    return notes_from_output(out, **kw), out


def mono_decode(out: dict, min_midi: int, max_midi: int, prefer: str = "strong",
                onset_thresh: float = 0.35, voice_thresh: float = 0.3, min_frames: int = 5,
                change_frames: int = 6):
    """Decode Basic Pitch activations into a single monophonic line.

    Notes start at peaks of the onset activation (so repeated notes are kept
    apart) or where the dominant pitch changes for ``change_frames`` frames.
    ``prefer='low'`` picks the lowest strong pitch (bass: avoids locking onto
    overtones); ``'strong'`` the most salient one.
    Returns ``[(start_s, end_s, midi, salience)]``.
    """
    lo, hi = int(min_midi - MIDI_OFFSET), int(max_midi - MIDI_OFFSET)
    S = out["note"][:, lo:hi]
    O = out["onset"][:, lo:hi]
    n = S.shape[0]
    if n == 0:
        return []
    times = model_frames_to_time(n + 1)
    smax = S.max(axis=1)
    voiced = smax > voice_thresh

    def pick(seg):
        prof = seg.mean(axis=0)
        if prefer == "low":
            strong = np.where(prof >= 0.55 * prof.max())[0]
            return int(strong[0]), float(prof.max())
        return int(np.argmax(prof)), float(prof.max())

    # frame-wise dominant pitch (smoothed)
    if prefer == "low":
        dom = np.array([np.where(row >= 0.55 * row.max())[0][0] if row.max() > 0 else -1 for row in S])
    else:
        dom = S.argmax(axis=1)
    dom = np.where(voiced, dom, -1)

    onset_fn = O.max(axis=1)
    peaks = scipy.signal.find_peaks(onset_fn, height=onset_thresh, distance=3)[0]
    bounds = set(peaks.tolist())
    # pitch-change boundaries
    run_p, run_len, start = None, 0, 0
    for i in range(n):
        p = dom[i]
        if p == run_p:
            run_len += 1
        else:
            if run_p is not None and run_len >= change_frames and p >= 0:
                pass
            run_p, run_len, start = p, 1, i
        if run_len == change_frames and p >= 0:
            # confirm a change if it differs from the pitch before this run
            prev = dom[max(0, start - 1)]
            if prev >= 0 and abs(int(prev) - int(p)) >= 1:
                if not any(abs(start - b) <= 3 for b in bounds):
                    bounds.add(start)
    cuts = sorted(bounds)
    notes = []
    seg_starts = []
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i + 1
        while j < n and voiced[j] and j not in bounds:
            j += 1
        # allow tiny unvoiced holes inside a note
        seg_starts.append((i, j))
        i = j
    for a, b in seg_starts:
        if b - a < min_frames:
            continue
        p, sal = pick(S[a:b])
        notes.append((float(times[a]), float(times[b]), int(p + min_midi), sal))
    # merge same-pitch fragments that were split by a voicing dropout (not by an onset)
    merged = []
    peakset = set(peaks.tolist())
    for nt in notes:
        if merged and merged[-1][2] == nt[2] and nt[0] - merged[-1][1] < 0.05:
            fi = int(round(nt[0] * ANNOTATIONS_FPS))
            if not any(abs(fi - pk) <= 2 for pk in peakset):
                m = merged[-1]
                merged[-1] = (m[0], nt[1], m[2], max(m[3], nt[3]))
                continue
        merged.append(nt)
    return merged


def line_viterbi(out: dict, min_midi: int, max_midi: int, height_weight: float = 0.35,
                 silence: float = 0.32, change_cost: float = 0.18, leap_cost: float = 0.025,
                 onset_split: float = 0.45, min_frames: int = 5, lowness: bool = False):
    """Most-likely single line through Basic Pitch's note activations.

    A Viterbi path over (pitch | silence) states trades note salience against
    the cost of changing pitch and of large leaps, so it follows the melody
    instead of hopping between accompaniment notes.  ``height_weight`` favours
    higher pitches (melodies usually sit on top); ``lowness=True`` favours low
    pitches instead (bass lines).  Repeated notes are split at onset peaks.
    """
    lo, hi = int(min_midi - MIDI_OFFSET), int(max_midi - MIDI_OFFSET)
    S = out["note"][:, lo:hi].astype(np.float64)
    O = out["onset"][:, lo:hi]
    n, K = S.shape
    if n == 0:
        return []
    h = np.linspace(0.0, 1.0, K)
    if lowness:
        h = 1.0 - h
    emit = S * (1.0 + height_weight * h)[None, :]
    emit = np.concatenate([emit, np.full((n, 1), silence)], axis=1)  # state K = silence
    pitches = np.arange(K)
    trans = -(change_cost + leap_cost * np.abs(pitches[:, None] - pitches[None, :]))
    np.fill_diagonal(trans, 0.0)
    T = np.zeros((K + 1, K + 1))
    T[:K, :K] = trans
    T[:K, K] = -0.08
    T[K, :K] = -0.08
    score = emit[0].copy()
    back = np.zeros((n, K + 1), dtype=np.int32)
    for t in range(1, n):
        cand = score[:, None] + T
        back[t] = np.argmax(cand, axis=0)
        score = cand[back[t], np.arange(K + 1)] + emit[t]
    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    times = model_frames_to_time(n + 1)
    notes = []
    i = 0
    while i < n:
        s = path[i]
        j = i + 1
        while j < n and path[j] == s:
            j += 1
        if s < K and j - i >= min_frames:
            # split repeated notes at onset peaks of this pitch
            o = O[i:j, s]
            pk = scipy.signal.find_peaks(o, height=onset_split, distance=4)[0]
            cuts = [0] + [p for p in pk if p >= 3 and p <= (j - i) - 3] + [j - i]
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a >= 3:
                    sal = float(S[i + a:i + b, s].mean())
                    notes.append((float(times[i + a]), float(times[i + b]), int(s + min_midi), sal))
        i = j
    return notes
