"""A small, vectorised emulation of the NES 2A03 sound chip (the "APU").

The renderer works the way a real NES music driver does: once per video frame
(60 times a second) the driver writes new register values for every channel, and
the chip then generates audio until the next frame.  :class:`FrameRegisters`
holds those per-frame register values; :func:`render` turns them into audio.

What is emulated:

* two pulse channels with the four hardware duty cycles and 4-bit volume,
* the triangle channel with its 32-step, 4-bit staircase waveform (it holds its
  last output level when silenced, exactly like the hardware),
* the noise channel's 15-bit LFSR in both "long" and "short" (metallic) modes
  with the 16 NTSC period values,
* 11-bit pitch timers, so notes get the same slight detuning as on hardware,
* the non-linear DAC mixer and the console's output filters.

Audio is generated at an oversampled rate and decimated with a proper
anti-aliasing filter, so high notes do not fold back into the audible band.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

CPU_HZ = 1_789_773.0  # NTSC 2A03 CPU clock
FRAME_HZ = 60.0
NOISE_PERIODS = np.array(
    [4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068],
    dtype=np.float64,
)

_DUTY_TABLE = np.array(
    [
        [0, 1, 0, 0, 0, 0, 0, 0],  # 12.5 %
        [0, 1, 1, 0, 0, 0, 0, 0],  # 25 %
        [0, 1, 1, 1, 1, 0, 0, 0],  # 50 %
        [1, 0, 0, 1, 1, 1, 1, 1],  # 75 % (25 % inverted)
    ],
    dtype=np.float32,
)
_TRIANGLE_STEPS = np.concatenate([np.arange(15, -1, -1), np.arange(0, 16)]).astype(np.float32)


def _lfsr_sequence(short_mode: bool) -> np.ndarray:
    """Output sequence of the 15-bit noise LFSR (1 = sound on)."""
    reg = 1
    tap = 6 if short_mode else 1
    out = []
    seen = {}
    while True:
        if reg in seen:
            break
        seen[reg] = len(out)
        out.append(0 if (reg & 1) else 1)
        fb = (reg & 1) ^ ((reg >> tap) & 1)
        reg = (reg >> 1) | (fb << 14)
    start = seen[reg]
    return np.array(out[start:], dtype=np.float32)


_LFSR_LONG = _lfsr_sequence(False)
_LFSR_SHORT = _lfsr_sequence(True)


def pulse_timer(freq_hz: np.ndarray | float) -> np.ndarray:
    """Pulse-channel 11-bit timer value for a frequency."""
    t = np.round(CPU_HZ / (16.0 * np.asarray(freq_hz, dtype=np.float64)) - 1.0)
    return np.clip(t, 8, 2047).astype(np.int32)


def triangle_timer(freq_hz: np.ndarray | float) -> np.ndarray:
    t = np.round(CPU_HZ / (32.0 * np.asarray(freq_hz, dtype=np.float64)) - 1.0)
    return np.clip(t, 2, 2047).astype(np.int32)


def midi_to_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=np.float64) - 69.0) / 12.0)


@dataclass
class FrameRegisters:
    """Register values for every channel, one entry per 60 Hz frame.

    ``*_period`` hold timer values (pulse/triangle) or the 0-15 noise period
    index; ``*_vol`` hold 0-15 volumes (triangle: 0 = halted, >0 = running).
    """

    n_frames: int
    p1_period: np.ndarray = field(default=None)
    p1_vol: np.ndarray = field(default=None)
    p1_duty: np.ndarray = field(default=None)
    p2_period: np.ndarray = field(default=None)
    p2_vol: np.ndarray = field(default=None)
    p2_duty: np.ndarray = field(default=None)
    tri_period: np.ndarray = field(default=None)
    tri_on: np.ndarray = field(default=None)
    noise_period: np.ndarray = field(default=None)
    noise_vol: np.ndarray = field(default=None)
    noise_mode: np.ndarray = field(default=None)

    def __post_init__(self):
        n = self.n_frames
        for name, default in [
            ("p1_period", 400), ("p1_vol", 0), ("p1_duty", 2),
            ("p2_period", 400), ("p2_vol", 0), ("p2_duty", 2),
            ("tri_period", 400), ("tri_on", 0),
            ("noise_period", 8), ("noise_vol", 0), ("noise_mode", 0),
        ]:
            if getattr(self, name) is None:
                setattr(self, name, np.full(n, default, dtype=np.int32))


def _frame_lengths(n_frames: int, rate: float) -> np.ndarray:
    edges = np.round(np.arange(n_frames + 1) * rate / FRAME_HZ).astype(np.int64)
    return np.diff(edges)


def _pulse(period, vol, duty, lengths, rate, phase0):
    freq = CPU_HZ / (16.0 * (period.astype(np.float64) + 1.0))
    inc = np.repeat(freq / rate, lengths)
    phase = phase0 + np.cumsum(inc)
    step = (np.floor(phase * 8.0).astype(np.int64)) & 7
    d = np.repeat(duty, lengths)
    wave = _DUTY_TABLE[d, step]
    v = np.repeat(vol.astype(np.float32), lengths)
    # Hardware mutes pulse channels whose timer is below 8 (ultrasonic).
    v = np.where(np.repeat(period, lengths) < 8, 0.0, v)
    return wave * v, phase[-1] % 1.0 if phase.size else phase0


def _triangle(period, on, lengths, rate, phase0):
    freq = CPU_HZ / (32.0 * (period.astype(np.float64) + 1.0))
    run = (on > 0).astype(np.float64)
    inc = np.repeat(freq * run / rate, lengths)
    phase = phase0 + np.cumsum(inc)
    step = (np.floor(phase * 32.0).astype(np.int64)) & 31
    return _TRIANGLE_STEPS[step], phase[-1] % 1.0 if phase.size else phase0


def _noise(period_idx, vol, mode, lengths, rate, pos0):
    clock = CPU_HZ / NOISE_PERIODS[np.clip(period_idx, 0, 15)]
    inc = np.repeat(clock / rate, lengths)
    pos = pos0 + np.cumsum(inc)
    idx = np.floor(pos).astype(np.int64)
    m = np.repeat(mode, lengths)
    long_bits = _LFSR_LONG[idx % _LFSR_LONG.size]
    short_bits = _LFSR_SHORT[idx % _LFSR_SHORT.size]
    bits = np.where(m > 0, short_bits, long_bits)
    v = np.repeat(vol.astype(np.float32), lengths)
    return bits * v, pos[-1] if pos.size else pos0


def render(regs: FrameRegisters, sample_rate: int = 44100, oversample: int = 4,
           pan: dict | None = None, chunk_frames: int = 1200) -> np.ndarray:
    """Render frame registers to audio.

    Returns a float32 array of shape ``(n_samples, 2)`` in roughly [-1, 1].
    ``pan`` maps 'p1','p2','tri','noise' to a stereo position in [-1, 1]; the
    default (None) is the mono mix of the real console.
    """
    rate = float(sample_rate * oversample)
    lengths_all = _frame_lengths(regs.n_frames, rate)
    out_l, out_r = [], []
    # triangle starts on a zero-level step so silence really is silent
    ph = {"p1": 0.0, "p2": 0.0, "tri": 0.5, "noise": 0.0}
    stereo = pan is not None and any(abs(v) > 1e-6 for v in pan.values())

    for f0 in range(0, regs.n_frames, chunk_frames):
        f1 = min(regs.n_frames, f0 + chunk_frames)
        sl = slice(f0, f1)
        lengths = lengths_all[sl]
        p1, ph["p1"] = _pulse(regs.p1_period[sl], regs.p1_vol[sl], regs.p1_duty[sl], lengths, rate, ph["p1"])
        p2, ph["p2"] = _pulse(regs.p2_period[sl], regs.p2_vol[sl], regs.p2_duty[sl], lengths, rate, ph["p2"])
        tri, ph["tri"] = _triangle(regs.tri_period[sl], regs.tri_on[sl], lengths, rate, ph["tri"])
        noi, ph["noise"] = _noise(regs.noise_period[sl], regs.noise_vol[sl], regs.noise_mode[sl], lengths, rate, ph["noise"])
        if not stereo:
            mono = _mix(p1, p2, tri, noi)
            out_l.append(mono)
        else:
            gl = {k: np.sqrt(0.5 * (1 - pan.get(k, 0.0))) * np.sqrt(2) for k in ph}
            gr = {k: np.sqrt(0.5 * (1 + pan.get(k, 0.0))) * np.sqrt(2) for k in ph}
            out_l.append(_mix(p1 * gl["p1"], p2 * gl["p2"], tri * gl["tri"], noi * gl["noise"]))
            out_r.append(_mix(p1 * gr["p1"], p2 * gr["p2"], tri * gr["tri"], noi * gr["noise"]))

    left = np.concatenate(out_l) if out_l else np.zeros(0, np.float32)
    right = np.concatenate(out_r) if stereo else left
    chans = [left] if not stereo else [left, right]
    res = []
    for x in chans:
        x = signal.resample_poly(x.astype(np.float64), 1, oversample)
        res.append(_console_filters(x, sample_rate))
    y = np.stack(res if stereo else res * 2, axis=1).astype(np.float32)
    return y


def _mix(p1, p2, tri, noise):
    """The 2A03's non-linear DAC (from the NESdev wiki), DPCM held at 0."""
    ps = p1 + p2
    pulse = np.where(ps > 0, 95.88 / (8128.0 / np.maximum(ps, 1e-9) + 100.0), 0.0)
    tnd_in = tri / 8227.0 + noise / 12241.0
    tnd = np.where(tnd_in > 0, 159.79 / (1.0 / np.maximum(tnd_in, 1e-12) + 100.0), 0.0)
    return (pulse + tnd).astype(np.float32)


def _console_filters(x: np.ndarray, sr: int) -> np.ndarray:
    """First-order high-pass (37 Hz, Famicom) and low-pass (14 kHz) output stage."""
    b, a = signal.butter(1, 37.0 / (sr / 2), btype="high")
    x = signal.lfilter(b, a, x)
    b, a = signal.butter(1, min(14000.0, 0.45 * sr) / (sr / 2), btype="low")
    x = signal.lfilter(b, a, x)
    # The full-scale APU output is ~1.0 but songs rarely exceed ~0.6; scale so
    # typical material sits comfortably below 0 dBFS. Final loudness is set later.
    return x * 1.6
