"""Intermediate representation shared by every stage of the pipeline.

All times are in seconds until the synthesiser converts them to frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Note:
    start: float                 # onset, seconds
    end: float                   # note-off, seconds
    pitch: float                 # MIDI note number (noise channel: period index 0-15)
    velocity: float = 1.0        # 0-1
    chord: tuple | None = None   # arpeggio offsets in semitones, e.g. (0, 4, 7)
    instrument: str | None = None  # instrument name inside the channel's preset
    drum: str | None = None      # 'kick' | 'snare' | 'hat' | 'crash' for percussion

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Analysis:
    """What the analysis stage learns about the song."""

    duration: float
    tempo: float                         # beats per minute
    beats: list                          # beat times, seconds
    downbeats: list = field(default_factory=list)
    key_tonic: int = 0                   # pitch class 0=C .. 11=B
    key_mode: str = "major"              # 'major' | 'minor'
    tuning: float = 0.0                  # semitone offset of the recording vs A440
    chords: list = field(default_factory=list)  # [(start, end, root_pc, quality)]
    # Beat-synchronous chroma of the original (no drums), 12 x (n_beats + 1);
    # used to check that what a channel plays fits the song.  Not serialised.
    beat_chroma: object = field(default=None, repr=False)


@dataclass
class Arrangement:
    """Notes per chiptune channel, ready for the synthesiser and MIDI export."""

    channels: dict                       # 'pulse1' | 'pulse2' | 'triangle' | 'noise' -> [Note]
    analysis: Analysis
    meta: dict = field(default_factory=dict)
