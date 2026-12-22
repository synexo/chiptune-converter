"""Standard MIDI File export: one track per NES channel."""

from __future__ import annotations

from ..ir import Arrangement

GM_DRUMS = {"kick": 36, "snare": 38, "hat": 42, "open_hat": 46, "crash": 49}
TRACKS = [
    ("pulse1", "Pulse 1 (lead)", 80, 0),
    ("pulse2", "Pulse 2 (harmony)", 81, 1),
    ("triangle", "Triangle (bass)", 38, 2),
    ("noise", "Noise (drums)", 0, 9),
]


def to_midi(arr: Arrangement, expand_arpeggios: bool = False):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(arr.analysis.tempo))
    for key, name, program, chan in TRACKS:
        inst = pretty_midi.Instrument(program=program, is_drum=(chan == 9), name=name)
        for n in arr.channels.get(key, []):
            vel = int(max(1, min(127, round(n.velocity * 110))))
            if key == "noise":
                p = GM_DRUMS.get(n.drum or "snare", 38)
                inst.notes.append(pretty_midi.Note(vel, p, n.start, n.start + 0.1))
            elif n.chord and expand_arpeggios:
                for off in n.chord:
                    inst.notes.append(pretty_midi.Note(int(vel * 0.8), int(round(n.pitch + off)), n.start, n.end))
            else:
                inst.notes.append(pretty_midi.Note(vel, int(round(n.pitch)), n.start, n.end))
        pm.instruments.append(inst)
    return pm


def write_midi(arr: Arrangement, path: str, expand_arpeggios: bool = True) -> None:
    to_midi(arr, expand_arpeggios).write(path)
