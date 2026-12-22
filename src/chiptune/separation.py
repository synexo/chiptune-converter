"""Source separation: split the song into vocals / bass / drums / other.

The default backend is Demucs v4 (``htdemucs``, MIT licensed, by Meta AI), run
on CPU, CUDA or Apple Silicon.  Its weights (~80 MB) are downloaded once by
Demucs itself.  When Demucs is not installed, a much rougher fallback based on
harmonic/percussive separation is used so the tool still works.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np

from .audio import SR

STEMS = ("drums", "bass", "other", "vocals")


def _cache_dir() -> str:
    base = os.environ.get("CHIPTUNE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "chiptune-converter")
    os.makedirs(base, exist_ok=True)
    return base


def _key(y: np.ndarray, model: str) -> str:
    h = hashlib.sha1()
    h.update(model.encode())
    h.update(np.ascontiguousarray(y[:: max(1, y.shape[0] // 200000)]).tobytes())
    h.update(str(y.shape).encode())
    return h.hexdigest()[:20]


def demucs_available() -> bool:
    try:
        import demucs  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def separate(y: np.ndarray, method: str = "auto", model: str = "htdemucs", cache: bool = True,
             device: str | None = None, shifts: int = 1, progress: bool = False) -> dict:
    """Return ``{stem: float32 array (n, 2)}`` at 44.1 kHz."""
    if method == "auto":
        method = "demucs" if demucs_available() else "hpss"
    if method == "none":
        return {"mix": y}
    if method == "hpss":
        return _hpss(y)
    if method != "demucs":
        raise ValueError(f"unknown separation method {method!r}")

    path = None
    if cache:
        path = os.path.join(_cache_dir(), f"stems-{_key(y, model + str(shifts))}.npz")
        if os.path.exists(path):
            with np.load(path) as z:
                return {k: z[k].astype(np.float32) for k in z.files}

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    net = get_model(model)
    net.eval()
    wav = torch.from_numpy(np.ascontiguousarray(y.T)).float()
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    with torch.no_grad():
        out = apply_model(net, wav[None], device=device, shifts=shifts, split=True,
                          overlap=0.25, progress=progress, num_workers=0)[0]
    out = out * std + mean
    stems = {name: out[i].cpu().numpy().T.astype(np.float32) for i, name in enumerate(net.sources)}
    if cache and path:
        np.savez(path, **{k: v.astype(np.float16) for k, v in stems.items()})
    return stems


def _hpss(y: np.ndarray) -> dict:
    """Rough fallback: harmonic -> 'other' (+ low-passed 'bass'), percussive -> 'drums'."""
    import librosa
    from scipy.signal import butter, sosfiltfilt

    mono = y.mean(axis=1)
    D = librosa.stft(mono, n_fft=2048, hop_length=512)
    H, P = librosa.decompose.hpss(D, margin=(1.0, 2.0))
    harm = librosa.istft(H, hop_length=512, length=mono.size)
    perc = librosa.istft(P, hop_length=512, length=mono.size)
    sos = butter(4, 180 / (SR / 2), btype="low", output="sos")
    bass = sosfiltfilt(sos, harm)
    st = lambda x: np.stack([x, x], axis=1).astype(np.float32)
    return {"drums": st(perc), "bass": st(bass), "other": st(harm - bass), "vocals": st(np.zeros_like(harm))}
