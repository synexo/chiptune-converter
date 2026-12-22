"""End-to-end conversion: audio file -> chiptune arrangement -> audio."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import audio as A
from .analysis import analyze
from .arrange import ArrangeOptions, arrange, register_filter, skyline
from .ir import Arrangement
from .separation import separate
from .synth import get_preset, render, sequence
from . import transcribe as T


@dataclass
class ConvertOptions:
    separation: str = "auto"         # 'auto' | 'demucs' | 'hpss'
    demucs_model: str = "htdemucs"
    preset: str = "nes"
    tempo: float | None = None       # override the detected BPM
    start: float = 0.0               # seconds into the input
    duration: float | None = None    # seconds to convert (None = all)
    arrange: ArrangeOptions = field(default_factory=ArrangeOptions)
    cache: bool = True
    verbose: bool = False


@dataclass
class Result:
    arrangement: Arrangement
    audio: np.ndarray
    sample_rate: int
    stems: dict
    mix: np.ndarray
    timings: dict


def _log(opts, msg):
    if opts.verbose:
        print(f"[chiptune] {msg}", flush=True)


def transcribe_lines(mix, stems, analysis, opts: ConvertOptions) -> dict:
    lines = {}
    if "vocals" in stems and T.vocal_presence(stems["vocals"], mix) > 0.08:
        lines["melody"] = T.melody_from_vocals(stems["vocals"], analysis)
    else:
        lines["melody"] = []
    other = stems.get("other", mix)
    if np.sqrt(np.mean(other ** 2)) > 1e-3:
        src = other + stems["vocals"] if "vocals" in stems else other
        poly = T.polyphonic_notes(src, analysis, min_midi=48, max_midi=100)
        lines["other_lead"] = skyline(register_filter(poly), min_amp=0.3)
        lines["other_poly"] = poly
        if lines["melody"]:
            poly_o = T.polyphonic_notes(other, analysis, min_midi=45, max_midi=96)
            lines["counter"] = skyline(register_filter(poly_o), min_amp=0.3)
        else:
            lines["counter"] = []
    else:
        lines["other_lead"] = []
    if "bass" in stems and np.sqrt(np.mean(stems["bass"] ** 2)) > 2e-3:
        lines["bass"] = T.bass_line(stems["bass"], analysis)
    elif np.sqrt(np.mean(other ** 2)) > 1e-3:
        # Separation sometimes leaves distorted/synth bass in 'other'.
        lines["bass"] = T.bass_line(other, analysis)
    else:
        lines["bass"] = []
    lines["drums"] = []
    if "drums" in stems:
        level = np.sqrt(np.mean(stems["drums"] ** 2)) / (np.sqrt(np.mean(mix ** 2)) + 1e-9)
        # Below this the "drum" stem is only bleed from other instruments.
        if level > 0.12:
            lines["drums"] = T.transcribe_drums(stems["drums"])
    return lines


def convert(path: str, opts: ConvertOptions | None = None) -> Result:
    opts = opts or ConvertOptions()
    t = {}
    t0 = time.time()
    mix = A.load(path, offset=opts.start, duration=opts.duration)
    t["decode"] = time.time() - t0

    t0 = time.time()
    _log(opts, "separating stems (the first run downloads the Demucs model, about 80 MB)")
    stems = separate(mix, method=opts.separation, model=opts.demucs_model, cache=opts.cache,
                     progress=opts.verbose)
    t["separate"] = time.time() - t0

    t0 = time.time()
    analysis = analyze(mix, stems, tempo_hint=opts.tempo)
    t["analyze"] = time.time() - t0
    _log(opts, f"tempo {analysis.tempo:.1f} BPM, key {analysis.key_tonic} {analysis.key_mode}, "
               f"tuning {analysis.tuning:+.2f}")

    t0 = time.time()
    lines = transcribe_lines(mix, stems, analysis, opts)
    t["transcribe"] = time.time() - t0

    arr = arrange(analysis, lines, opts.arrange)
    arr.meta["lines"] = {k: len(v) for k, v in lines.items()}

    t0 = time.time()
    y = synthesize(arr, opts.preset)
    t["synth"] = time.time() - t0
    _log(opts, "timings: " + ", ".join(f"{k} {v:.1f}s" for k, v in t.items()))
    return Result(arr, y, A.SR, stems, mix, t)


def synthesize(arr: Arrangement, preset: str = "nes") -> np.ndarray:
    p = get_preset(preset)
    regs = sequence(arr.channels, p["channels"], arr.analysis.duration)
    y = render(regs, sample_rate=A.SR, pan=p["pan"])
    n = int(round(arr.analysis.duration * A.SR)) + int(0.5 * A.SR)
    y = y[:n]
    return A.normalize_loudness(y)


def arrangement_to_json(arr: Arrangement) -> str:
    def note(n):
        return {k: v for k, v in asdict(n).items() if v is not None}

    an = asdict(arr.analysis)
    an.pop("beat_chroma", None)
    data = {
        "analysis": an,
        "channels": {k: [note(n) for n in v] for k, v in arr.channels.items()},
        "meta": arr.meta,
    }
    return json.dumps(data, indent=1, default=float)
