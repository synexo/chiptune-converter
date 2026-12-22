"""Drum transcription: kick / snare / hi-hat / crash hits from the drum stem."""

from __future__ import annotations

import numpy as np

from ..ir import Note

SR = 44100
N_FFT = 2048
HOP = 441  # 10 ms


def _band_flux(S, freqs, lo, hi):
    idx = (freqs >= lo) & (freqs < hi)
    band = np.log1p(100.0 * S[idx])
    flux = np.maximum(0.0, np.diff(band, axis=1, prepend=band[:, :1])).sum(axis=0)
    return flux


def _peaks(env, thresh_rel, wait, pre=3, post=3, avg=10):
    import librosa

    if env.max() <= 0:
        return np.array([], dtype=int)
    e = env / env.max()
    return librosa.util.peak_pick(e, pre_max=pre, post_max=post, pre_avg=avg, post_avg=avg,
                                  delta=thresh_rel, wait=wait)


def transcribe_drums(drums: np.ndarray, sensitivity: float = 1.0) -> list[Note]:
    """Detect drum hits. ``drums`` is a (n, 2) or mono array at 44.1 kHz."""
    import librosa

    y = drums.mean(axis=1) if drums.ndim == 2 else drums
    if np.sqrt(np.mean(y ** 2)) < 1e-4:
        return []
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

    low = _band_flux(S, freqs, 30, 130)
    mid = _band_flux(S, freqs, 150, 1200) + 0.6 * _band_flux(S, freqs, 1200, 5000)
    high = _band_flux(S, freqs, 7000, 16000)
    total = _band_flux(S, freqs, 30, 16000)
    d = 0.08 / sensitivity
    cand = _peaks(total, d, wait=4)
    if cand.size == 0:
        return []

    def norm(x):
        ref = np.percentile(x[cand], 90) + 1e-9
        return x / ref

    lo_n, mi_n, hi_n = norm(low), norm(mid), norm(high)
    # Energy (not flux) shortly after the onset, used for the hit's character.
    band_e = lambda lo, hi: S[(freqs >= lo) & (freqs < hi)].sum(axis=0)
    e_low, e_mid, e_high = band_e(30, 130), band_e(150, 5000), band_e(7000, 16000)

    tot_ref = np.percentile(total[cand], 90) + 1e-9
    notes = []
    for f in cand:
        a = lo_n[max(0, f - 1):f + 3].max()
        b = mi_n[max(0, f - 1):f + 3].max()
        c = hi_n[max(0, f - 1):f + 3].max()
        strength = float(np.clip(total[f] / tot_ref, 0.0, 1.5))
        if strength < 0.12:
            continue
        sl = slice(f, f + 6)
        el, em, eh = e_low[sl].sum(), e_mid[sl].sum(), e_high[sl].sum()
        tot = el + em + eh + 1e-12
        t = f * HOP / SR
        kind = None
        if a > 0.45 and el / tot > 0.45 and a >= 0.8 * b:
            kind = "kick"
        elif b > 0.4 and em / tot > 0.25:
            kind = "snare"
        elif c > 0.3:
            kind = "hat"
        elif a > 0.3:
            kind = "kick"
        if kind is None:
            continue
        # Long, bright ringing after a hit is a crash/ride.
        if kind in ("hat", "snare") and eh / tot > 0.55:
            tail = e_high[f + 10:f + 40].sum() / (e_high[f:f + 10].sum() + 1e-12)
            if tail > 1.6 and strength > 0.6:
                kind = "crash"
        vel = float(np.clip(0.45 + 0.55 * strength, 0.3, 1.0))
        notes.append(Note(t, t + 0.08, 0, vel, drum=kind, instrument=kind))
    return notes
