"""Audio file input/output."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

SR = 44100


def load(path: str, sr: int = SR, offset: float = 0.0, duration: float | None = None) -> np.ndarray:
    """Load any audio file as float32 stereo, shape (n, 2), at ``sr``.

    Uses ffmpeg when available (handles MP3/AAC/M4A/FLAC/OGG/WAV/...), otherwise
    falls back to librosa/soundfile.
    """
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error"]
        if offset:
            cmd += ["-ss", f"{offset:.3f}"]
        if duration:
            cmd += ["-t", f"{duration:.3f}"]
        cmd += ["-i", path, "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        y = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()
    else:
        import librosa

        y, _ = librosa.load(path, sr=sr, mono=False, offset=offset, duration=duration)
        y = np.atleast_2d(y)
        if y.shape[0] == 1:
            y = np.vstack([y, y])
        y = y.T.astype(np.float32)
    if y.shape[0] == 0:
        raise ValueError(f"could not decode any audio from {path}")
    return y


def to_mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=1) if y.ndim == 2 else y


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y
    from scipy.signal import resample_poly
    from math import gcd

    g = gcd(sr_in, sr_out)
    return resample_poly(y, sr_out // g, sr_in // g, axis=0).astype(np.float32)


def save(path: str, y: np.ndarray, sr: int = SR, bitrate: str = "192k") -> None:
    """Write WAV/FLAC with soundfile, or MP3/OGG/M4A through ffmpeg."""
    import soundfile as sf

    ext = os.path.splitext(path)[1].lower()
    if ext in (".wav", ".flac"):
        sf.write(path, y, sr, subtype="PCM_16" if ext == ".wav" else None)
        return
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"writing {ext} files needs ffmpeg; write a .wav instead")
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "out.wav")
        sf.write(tmp, y, sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", tmp, "-b:a", bitrate, path], check=True)


def normalize_loudness(y: np.ndarray, target_rms_db: float = -16.0, peak: float = 0.95) -> np.ndarray:
    """Bring the render to a consistent loudness without clipping."""
    rms = np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12)
    gain = 10 ** (target_rms_db / 20) / rms
    out = y * gain
    pk = np.abs(out).max() + 1e-12
    if pk > peak:
        out = out * (peak / pk)
    return out.astype(np.float32)
