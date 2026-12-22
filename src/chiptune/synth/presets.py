"""Instrument presets: the "sound" of the cover.

A preset gives every channel a :class:`ChannelSpec` with named instruments.
The arranger picks instruments by name ('lead', 'arp', 'echo', 'bass', 'kick', ...),
so presets can change the timbre without touching the arrangement logic.
"""

from __future__ import annotations

import copy

from .driver import ChannelSpec, Instrument


def _decay(levels):
    return tuple(levels)


def _nes() -> dict:
    lead = Instrument(
        attack=(1.0, 0.95, 0.9), decay=0.006, sustain=0.62, release_frames=4,
        duty=(1, 1, 2), vibrato_delay=22, vibrato_depth=0.12, vibrato_rate=5.5,
    )
    lead_short = Instrument(
        attack=(1.0, 0.85, 0.75), decay=0.02, sustain=0.45, release_frames=3,
        duty=(1, 2),
    )
    arp = Instrument(
        attack=(0.8, 0.7), decay=0.012, sustain=0.42, release_frames=3,
        duty=(1,), arp_frames=2,
    )
    pad = Instrument(
        attack=(0.6, 0.55), decay=0.004, sustain=0.4, release_frames=4,
        duty=(0,), vibrato_delay=30, vibrato_depth=0.08,
    )
    echo = Instrument(
        attack=(0.42, 0.4), decay=0.006, sustain=0.26, release_frames=4,
        duty=(1, 1, 2), vibrato_delay=22, vibrato_depth=0.12,
    )
    counter = Instrument(
        attack=(0.85, 0.8, 0.75), decay=0.008, sustain=0.5, release_frames=4,
        duty=(0, 0, 1), vibrato_delay=26, vibrato_depth=0.1,
    )
    bass = Instrument(attack=(1.0,), release_frames=1)
    bass_tri_kick = Instrument(attack=(1.0,), release_frames=0, slide=-2.4, max_frames=3)

    kick = Instrument(
        attack=_decay((1.0, 0.85, 0.65, 0.45, 0.28, 0.14, 0.05)), release_frames=1,
        noise_periods=(11, 12, 13, 14, 15), max_frames=7,
    )
    snare = Instrument(
        attack=_decay((1.0, 0.92, 0.8, 0.68, 0.56, 0.45, 0.35, 0.26, 0.18, 0.11, 0.05)),
        release_frames=1, noise_periods=(5, 6, 7), max_frames=11,
    )
    hat = Instrument(
        attack=_decay((0.55, 0.32, 0.15)), release_frames=1,
        noise_periods=(0,), max_frames=3,
    )
    open_hat = Instrument(
        attack=_decay((0.55, 0.45, 0.38, 0.3, 0.24, 0.18, 0.13, 0.08, 0.04)),
        release_frames=1, noise_periods=(1,), max_frames=9,
    )
    crash = Instrument(
        attack=_decay(tuple(max(0.0, 0.8 * (0.9 ** i)) for i in range(40))),
        release_frames=1, noise_periods=(3,), max_frames=40,
    )

    return {
        "pulse1": ChannelSpec({"default": lead, "lead": lead, "short": lead_short}, volume=0.92),
        "pulse2": ChannelSpec(
            {"default": arp, "arp": arp, "pad": pad, "echo": echo, "counter": counter, "lead": lead},
            volume=0.8,
        ),
        "triangle": ChannelSpec({"default": bass, "bass": bass, "kick": bass_tri_kick}),
        "noise": ChannelSpec(
            {"default": snare, "kick": kick, "snare": snare, "hat": hat,
             "open_hat": open_hat, "crash": crash},
            volume=0.85,
        ),
    }


PRESETS = {
    "nes": {"channels": _nes, "pan": None},
    # Same instruments, gently spread across the stereo field for headphones.
    "nes-stereo": {"channels": _nes, "pan": {"p1": -0.25, "p2": 0.3, "tri": 0.0, "noise": 0.1}},
}


def get_preset(name: str = "nes") -> dict:
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    p = PRESETS[name]
    return {"channels": copy.deepcopy(p["channels"]()), "pan": p["pan"]}
