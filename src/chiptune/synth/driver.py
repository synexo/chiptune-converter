"""A tiny NES "sound driver": turns note lists into per-frame APU registers.

Each channel plays one note at a time.  A note's sound over time comes from its
:class:`Instrument`, a set of per-frame envelopes in the style of FamiTracker
instruments (volume, duty cycle, arpeggio, pitch slide and vibrato).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..ir import Note
from .apu import FRAME_HZ, FrameRegisters, midi_to_hz, pulse_timer, triangle_timer


@dataclass
class Instrument:
    attack: tuple = (1.0,)           # volume levels (0-1) for the first frames
    decay: float = 0.0               # volume lost per frame after the attack
    sustain: float = 1.0             # level the decay stops at
    release_frames: int = 3          # frames to fade out after note-off
    duty: tuple = (2,)               # duty sequence (last value holds)
    arp_frames: int = 2              # frames per arpeggio step (chords)
    vibrato_delay: int = 18          # frames before vibrato starts
    vibrato_depth: float = 0.0       # semitones (peak)
    vibrato_rate: float = 5.5        # Hz
    slide: float = 0.0               # semitones per frame
    noise_periods: tuple = ()        # noise: period index per frame (last holds)
    noise_mode: int = 0
    max_frames: int | None = None    # hard cut (percussion)

    def volume(self, n_on: int, n_total: int) -> np.ndarray:
        """Volume (0-1) for a note held ``n_on`` frames, sounding ``n_total``."""
        t = np.arange(n_total)
        att = np.asarray(self.attack, dtype=np.float64)
        v = np.empty(n_total)
        k = min(len(att), n_total)
        v[:k] = att[:k]
        if n_total > k:
            start = att[-1]
            dec = start - self.decay * (t[k:] - k + 1)
            v[k:] = np.maximum(dec, min(self.sustain, start))
        if n_total > n_on:
            rel_start = v[n_on - 1] if n_on > 0 else v[0]
            r = max(1, self.release_frames)
            tr = t[n_on:] - n_on + 1
            v[n_on:] = np.maximum(0.0, rel_start * (1.0 - tr / r))
        if self.max_frames is not None:
            v[self.max_frames:] = 0.0
        return np.clip(v, 0.0, 1.0)

    def duty_seq(self, n: int) -> np.ndarray:
        d = np.asarray(self.duty, dtype=np.int32)
        out = np.full(n, d[-1], dtype=np.int32)
        out[: min(n, d.size)] = d[: min(n, d.size)]
        return out

    def pitch_offsets(self, n: int, chord: tuple | None) -> np.ndarray:
        t = np.arange(n, dtype=np.float64)
        off = self.slide * t
        if chord:
            steps = np.asarray(chord, dtype=np.float64)
            off = off + steps[(t // max(1, self.arp_frames)).astype(int) % steps.size]
        if self.vibrato_depth > 0:
            tv = np.maximum(0.0, t - self.vibrato_delay)
            ramp = np.minimum(1.0, tv / 12.0)
            off = off + self.vibrato_depth * ramp * np.sin(2 * math.pi * self.vibrato_rate * tv / FRAME_HZ)
        return off

    def noise_seq(self, n: int, default: int) -> np.ndarray:
        if not self.noise_periods:
            return np.full(n, default, dtype=np.int32)
        p = np.asarray(self.noise_periods, dtype=np.int32)
        out = np.full(n, p[-1], dtype=np.int32)
        out[: min(n, p.size)] = p[: min(n, p.size)]
        return out


@dataclass
class ChannelSpec:
    instruments: dict                       # name -> Instrument
    default: str = "default"
    volume: float = 1.0                     # channel master level (0-1)
    max_level: int = 15
    min_audible: int = 1                    # notes never quieter than this level


def _note_frames(note: Note) -> tuple[int, int]:
    f0 = int(round(note.start * FRAME_HZ))
    f1 = int(round(note.end * FRAME_HZ))
    return f0, max(f0 + 1, f1)


def _render_channel(notes: Iterable[Note], spec: ChannelSpec, n_frames: int, kind: str):
    """Return (pitch_semitones, volume_0_15, duty, noise_period, noise_mode) arrays."""
    pitch = np.full(n_frames, np.nan)
    vol = np.zeros(n_frames, dtype=np.int32)
    duty = np.full(n_frames, 2, dtype=np.int32)
    nper = np.full(n_frames, 8, dtype=np.int32)
    nmode = np.zeros(n_frames, dtype=np.int32)

    notes = sorted(notes, key=lambda n: (n.start, -n.pitch))
    for i, note in enumerate(notes):
        f0, f_off = _note_frames(note)
        if f0 >= n_frames:
            continue
        inst = spec.instruments.get(note.instrument or spec.default) or spec.instruments[spec.default]
        nxt = _note_frames(notes[i + 1])[0] if i + 1 < len(notes) else n_frames
        nxt = max(nxt, f0 + 1)
        f_end = min(nxt, f_off + inst.release_frames, n_frames)
        if inst.max_frames is not None:
            f_end = min(f_end, f0 + inst.max_frames)
        if f_end <= f0:
            continue
        n_total = f_end - f0
        n_on = min(f_off - f0, n_total)
        v = inst.volume(n_on, n_total) * spec.volume * float(np.clip(note.velocity, 0.0, 1.0))
        lv = np.round(v * spec.max_level).astype(np.int32)
        audible = v > 0.02
        lv = np.where(audible, np.maximum(lv, spec.min_audible), 0)
        sl = slice(f0, f_end)
        vol[sl] = lv
        pitch[sl] = note.pitch + inst.pitch_offsets(n_total, note.chord)
        duty[sl] = inst.duty_seq(n_total)
        if kind == "noise":
            nper[sl] = inst.noise_seq(n_total, int(note.pitch) & 15)
            nmode[sl] = inst.noise_mode
    return pitch, vol, duty, nper, nmode


def sequence(channels: dict, specs: dict, duration: float) -> FrameRegisters:
    """Build APU registers from ``{'pulse1': [Note], ...}``."""
    n_frames = int(math.ceil(duration * FRAME_HZ)) + 30
    regs = FrameRegisters(n_frames)

    for name, prefix in (("pulse1", "p1"), ("pulse2", "p2")):
        if name not in specs:
            continue
        pitch, vol, duty, _, _ = _render_channel(channels.get(name, []), specs[name], n_frames, "pulse")
        ok = ~np.isnan(pitch)
        period = np.full(n_frames, 400, dtype=np.int32)
        period[ok] = pulse_timer(midi_to_hz(pitch[ok]))
        # Hold the last period through silence so the phase stays continuous.
        period = _hold(period, ok)
        setattr(regs, f"{prefix}_period", period)
        setattr(regs, f"{prefix}_vol", np.where(ok, vol, 0).astype(np.int32))
        setattr(regs, f"{prefix}_duty", duty)

    if "triangle" in specs:
        pitch, vol, _, _, _ = _render_channel(channels.get("triangle", []), specs["triangle"], n_frames, "triangle")
        ok = ~np.isnan(pitch)
        period = np.full(n_frames, 400, dtype=np.int32)
        period[ok] = triangle_timer(midi_to_hz(pitch[ok]))
        regs.tri_period = _hold(period, ok)
        regs.tri_on = np.where(ok & (vol > 0), 1, 0).astype(np.int32)

    if "noise" in specs:
        _, vol, _, nper, nmode = _render_channel(channels.get("noise", []), specs["noise"], n_frames, "noise")
        regs.noise_vol = vol
        regs.noise_period = nper
        regs.noise_mode = nmode
    return regs


def _hold(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    idx = np.where(valid, np.arange(values.size), 0)
    np.maximum.accumulate(idx, out=idx)
    return values[idx]
