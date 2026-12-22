"""Synthetic test songs with exact ground truth.

Each song is generated from a genre recipe (tempo, progression, lead
instrument, comping pattern, bass pattern, drum groove), rendered to audio with
a General MIDI SoundFont, and stored together with the notes that produced it.
Because every note is known, the converter's output can be scored exactly:
melody, bass, chords, drums, tempo and key.

The songs are generated deterministically from a seed, so results are
repeatable.  They are deliberately "band-like" (mixed, with reverb and
humanised timing) rather than clean MIDI, so that the separation and
transcription stages are exercised for real.
"""

from __future__ import annotations

import json
import math
import os
import random
import zlib
from dataclasses import dataclass, field

import numpy as np

SR = 44100

# progressions as (degree, quality) pairs in the key; degrees in semitones from tonic
PROGS = {
    "pop": [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")],
    "pop_minor": [(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")],
    "rock": [(0, "maj"), (5, "maj"), (7, "maj"), (5, "maj")],
    "jazz": [(2, "min7"), (7, "7"), (0, "maj7"), (9, "min7")],
    "blues": [(0, "7"), (0, "7"), (5, "7"), (0, "7"), (7, "7"), (5, "7"), (0, "7"), (7, "7")],
    "funk": [(0, "min7"), (0, "min7"), (5, "7"), (5, "7")],
    "reggae": [(0, "maj"), (5, "maj"), (0, "maj"), (7, "maj")],
    "ballad": [(0, "maj"), (9, "min"), (5, "maj"), (7, "maj")],
    "folk": [(0, "maj"), (5, "maj"), (0, "maj"), (7, "maj")],
    "metal": [(0, "min"), (8, "maj"), (10, "maj"), (7, "maj")],
    "edm": [(9, "min"), (5, "maj"), (0, "maj"), (7, "maj")],
    "waltz": [(0, "maj"), (7, "7"), (7, "7"), (0, "maj")],
    "bossa": [(0, "maj7"), (2, "min7"), (7, "7"), (0, "maj7")],
}
QUAL = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "min7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11)}

# GM programs (0-based)
P = dict(piano=0, epiano=4, organ=16, nylon=24, steel=25, clean_gt=27, mute_gt=28, overdrive=29, dist=30,
         ac_bass=32, fing_bass=33, pick_bass=34, fretless=35, slap=36, synbass=38, strings=48, choir=52,
         voice=53, trumpet=56, sax=65, alto=65, tenor=66, flute=73, whistle=78, sq_lead=80, saw_lead=81,
         pad=89, violin=40, clarinet=71, harmonica=22, accordion=21)


@dataclass
class Recipe:
    name: str
    genre: str
    prog: str
    bpm: float
    tonic: int
    mode: str
    lead: int
    comp: int
    bass: int
    drums: str
    comp_style: str
    bass_style: str
    lead_style: str = "song"
    meter: int = 4
    swing: float = 0.0
    bars: int = 16
    lead_octave: int = 5
    seed: int = 0


RECIPES = [
    Recipe("synth_pop", "pop", "pop", 112, 2, "major", P["voice"], P["epiano"], P["fing_bass"], "pop", "stabs8", "eighths", lead_octave=5),
    Recipe("synth_rock", "rock", "rock", 128, 4, "major", P["overdrive"], P["dist"], P["pick_bass"], "rock", "power8", "eighths", lead_octave=5),
    Recipe("synth_metal", "metal", "metal", 150, 4, "minor", P["dist"], P["dist"], P["pick_bass"], "metal", "power16", "sixteenths", lead_octave=5),
    Recipe("synth_edm", "electronic", "edm", 124, 9, "minor", P["saw_lead"], P["pad"], P["synbass"], "edm", "pad", "offbeat", lead_octave=5),
    Recipe("synth_hiphop", "hip-hop", "pop_minor", 90, 1, "minor", P["epiano"], P["strings"], P["synbass"], "hiphop", "pad", "hiphop", swing=0.12, lead_octave=5),
    Recipe("synth_jazz", "jazz", "jazz", 132, 5, "major", P["tenor"], P["piano"], P["ac_bass"], "jazz", "comp_jazz", "walking", swing=0.33, lead_octave=4),
    Recipe("synth_funk", "funk", "funk", 104, 7, "minor", P["clean_gt"], P["epiano"], P["slap"], "funk", "funk16", "funk", lead_octave=5),
    Recipe("synth_reggae", "reggae", "reggae", 76, 7, "major", P["voice"], P["organ"], P["fing_bass"], "reggae", "skank", "reggae", lead_octave=5),
    Recipe("synth_ballad", "ballad", "ballad", 72, 0, "major", P["violin"], P["piano"], P["fretless"], "ballad", "arpeggio", "whole", lead_octave=5),
    Recipe("synth_folk", "folk/country", "folk", 100, 7, "major", P["harmonica"], P["steel"], P["ac_bass"], "country", "strum", "rootfifth", lead_octave=5),
    Recipe("synth_waltz", "classical/waltz", "waltz", 150, 5, "major", P["flute"], P["strings"], P["ac_bass"], "none", "waltz", "waltz", meter=3, lead_octave=5),
    Recipe("synth_bossa", "latin", "bossa", 120, 3, "major", P["sax"], P["nylon"], P["ac_bass"], "bossa", "bossa", "bossa", lead_octave=5),
    Recipe("synth_blues", "blues", "blues", 96, 9, "major", P["trumpet"], P["piano"], P["ac_bass"], "shuffle", "stabs4", "walking", swing=0.33, bars=16, lead_octave=4),
    Recipe("synth_pop_female", "pop", "pop", 96, 8, "major", P["choir"], P["clean_gt"], P["fing_bass"], "pop", "strum", "eighths", lead_octave=5, seed=3),
]


def chord_at(rec: Recipe, bar: int):
    prog = PROGS[rec.prog]
    deg, q = prog[bar % len(prog)]
    return (rec.tonic + deg) % 12, q


def _scale(rec):
    s = [0, 2, 4, 5, 7, 9, 11] if rec.mode == "major" else [0, 2, 3, 5, 7, 8, 10]
    return [(rec.tonic + x) % 12 for x in s]


def _nearest(pcs, target, lo, hi):
    best = None
    for m in range(lo, hi + 1):
        if m % 12 in pcs and (best is None or abs(m - target) < abs(best - target)):
            best = m
    return best


def gen_song(rec: Recipe):
    rnd = random.Random(zlib.crc32(rec.name.encode()) + rec.seed)
    beat = 60.0 / rec.bpm
    bar_len = beat * rec.meter
    notes = {"melody": [], "bass": [], "comp": [], "drums": []}
    chords = []

    def sw(t_beats):
        """Swing: delay off-beat eighths."""
        frac = t_beats % 1.0
        if rec.swing and abs(frac - 0.5) < 1e-6:
            t_beats += rec.swing * 0.5
        return t_beats * beat

    scale = _scale(rec)
    lead_center = 12 * (rec.lead_octave + 1) + rec.tonic + 4
    prev = lead_center
    # melody rhythm motifs (in beats) per bar, reused for phrase structure (A A' B A)
    motifs4 = [
        [(0, 1), (1, 0.5), (1.5, 0.5), (2, 1.5), (3.5, 0.5)],
        [(0, 0.5), (0.5, 0.5), (1, 1), (2, 0.5), (2.5, 0.5), (3, 1)],
        [(0, 1.5), (1.5, 0.5), (2, 2)],
        [(0.5, 0.5), (1, 0.5), (1.5, 1), (2.5, 0.5), (3, 1)],
        [(0, 0.75), (0.75, 0.75), (1.5, 0.5), (2, 1), (3, 0.5), (3.5, 0.5)],
    ]
    motifs3 = [[(0, 1), (1, 1), (2, 1)], [(0, 2), (2, 1)], [(0, 1.5), (1.5, 0.5), (2, 1)]]
    motifs = motifs3 if rec.meter == 3 else motifs4
    phrase = [rnd.randrange(len(motifs)) for _ in range(4)]
    rest_bars = set(rnd.sample(range(rec.bars), k=max(1, rec.bars // 8)))  # breathing room

    for bar in range(rec.bars):
        t0 = bar * bar_len
        root, q = chord_at(rec, bar)
        ivs = QUAL[q]
        chord_pcs = [(root + i) % 12 for i in ivs]
        chords.append((t0, t0 + bar_len, root, q))

        # ---- melody
        if bar not in rest_bars:
            motif = motifs[phrase[bar % 4]]
            for k, (b, d) in enumerate(motif):
                strong = (b % 1.0 == 0)
                pcs = chord_pcs if strong or rnd.random() < 0.5 else scale
                step = rnd.choice([-4, -3, -2, -1, 1, 2, 3, 4, 0])
                target = prev + step
                target = min(max(target, lead_center - 8), lead_center + 9)
                p = _nearest(pcs, target, lead_center - 10, lead_center + 11)
                prev = p
                s = t0 + sw(b)
                e = t0 + sw(b + d) - 0.03
                notes["melody"].append((s, e, p, rnd.randint(85, 115)))

        # ---- bass
        broot = 36 + (root - 0) % 12
        if broot > 47:
            broot -= 12
        fifth = broot + 7
        bs = rec.bass_style
        pat = []
        if bs == "eighths":
            pat = [(i * 0.5, 0.45, broot) for i in range(rec.meter * 2)]
        elif bs == "sixteenths":
            pat = [(i * 0.25, 0.22, broot) for i in range(16)]
        elif bs == "offbeat":
            pat = [(i + 0.5, 0.45, broot) for i in range(rec.meter)]
        elif bs == "hiphop":
            pat = [(0, 0.75, broot), (1.5, 0.5, broot), (2.5, 0.5, broot + (3 if rec.mode == 'minor' else 4)), (3, 0.75, broot)]
        elif bs == "walking":
            walk = [broot, broot + (3 if 'min' in q else 4), broot + 7, broot + rnd.choice([9, 10, 5])]
            pat = [(i, 0.9, walk[i % 4]) for i in range(rec.meter)]
        elif bs == "funk":
            pat = [(0, 0.25, broot), (0.75, 0.25, broot + 12), (1.5, 0.25, broot), (2, 0.5, broot + 10), (3, 0.25, broot), (3.5, 0.25, broot + 7)]
        elif bs == "reggae":
            pat = [(0.5, 0.5, broot), (1.5, 0.5, broot + 7), (2.5, 1.0, broot)]
        elif bs == "whole":
            pat = [(0, rec.meter - 0.1, broot)]
        elif bs == "rootfifth":
            pat = [(0, 0.9, broot), (2, 0.9, fifth - 12 if fifth > 50 else fifth)]
        elif bs == "waltz":
            pat = [(0, 0.9, broot)]
        elif bs == "bossa":
            pat = [(0, 1.4, broot), (1.5, 0.4, fifth - 12), (2, 1.4, fifth - 12), (3.5, 0.4, broot)]
        for b, d, p in pat:
            notes["bass"].append((t0 + sw(b), t0 + sw(b + d) - 0.02, p, rnd.randint(90, 115)))

        # ---- comping (harmony)
        voicing = []
        base = 12 * 4 + root
        if base > 57:
            base -= 12
        for i in ivs:
            voicing.append(base + i)
        cs = rec.comp_style
        hits = []
        if cs == "stabs8":
            hits = [(b, 0.35) for b in (0.5, 1.5, 2.5, 3.5)]
        elif cs == "stabs4":
            hits = [(b, 0.6) for b in range(rec.meter)]
        elif cs == "power8":
            voicing = [base, base + 7, base + 12]
            hits = [(i * 0.5, 0.45) for i in range(8)]
        elif cs == "power16":
            voicing = [base - 12, base - 5, base]
            hits = [(i * 0.25, 0.22) for i in range(16)]
        elif cs == "pad":
            hits = [(0, rec.meter - 0.05)]
        elif cs == "comp_jazz":
            hits = [(0.5 + rnd.choice([0, 1]), 0.4), (2.5, 0.4)]
        elif cs == "funk16":
            hits = [(b, 0.15) for b in (0.25, 0.75, 1.25, 2.5, 2.75, 3.25)]
        elif cs == "skank":
            hits = [(b, 0.3) for b in (1, 3)] if rec.meter == 4 else []
            hits = [(b + 0.5, 0.3) for b in range(4)]
        elif cs == "arpeggio":
            arp = voicing + [voicing[0] + 12, voicing[1] + 12]
            for k in range(8):
                notes["comp"].append((t0 + sw(k * 0.5), t0 + sw(k * 0.5 + 0.9), arp[k % len(arp)], 70))
            hits = []
        elif cs == "strum":
            hits = [(0, 0.9), (1, 0.4), (1.5, 0.4), (2.5, 0.4), (3, 0.9)]
        elif cs == "waltz":
            hits = [(1, 0.8), (2, 0.8)]
        elif cs == "bossa":
            hits = [(b, 0.4) for b in (0, 1.5, 2.5, 3.0)]
        for b, d in hits:
            for p in voicing:
                notes["comp"].append((t0 + sw(b), t0 + sw(b + d), p, rnd.randint(60, 80)))

        # ---- drums
        notes["drums"].extend(_drums(rec, t0, sw, rnd))

    # humanise
    for k in notes:
        jitter = 0.006 if k != "drums" else 0.004
        notes[k] = [(max(0.0, s + rnd.gauss(0, jitter)), max(s + 0.04, e + rnd.gauss(0, jitter)), p, v)
                    for s, e, p, v in notes[k]]
    duration = rec.bars * bar_len + 1.0
    beats = [i * beat for i in range(int(rec.bars * rec.meter) + 1)]
    return {"notes": notes, "chords": chords, "duration": duration, "beats": beats,
            "tempo": rec.bpm, "key": [rec.tonic, rec.mode], "meter": rec.meter}


GM_KIT = {"kick": 36, "snare": 38, "hat": 42, "open_hat": 46, "crash": 49, "ride": 51, "rim": 37}


def _drums(rec, t0, sw, rnd):
    st = rec.drums
    hits = []
    add = lambda b, kind, v=100: hits.append((t0 + sw(b), t0 + sw(b) + 0.1, kind, v + rnd.randint(-10, 10)))
    if st in ("pop", "rock", "country", "ballad"):
        for b in range(4):
            add(b, "hat", 70)
            if st != "ballad":
                add(b + 0.5, "hat", 60)
        add(0, "kick"); add(2, "kick")
        if st == "rock":
            add(2.5, "kick")
        if st == "pop":
            add(1.5, "kick", 85)
        add(1, "snare"); add(3, "snare")
    elif st == "metal":
        for i in range(8):
            add(i * 0.5, "kick", 95)
            add(i * 0.5, "hat", 70)
        add(1, "snare"); add(3, "snare")
    elif st == "edm":
        for b in range(4):
            add(b, "kick", 110)
            add(b + 0.5, "open_hat", 65)
        add(1, "snare", 90); add(3, "snare", 90)
    elif st == "hiphop":
        add(0, "kick"); add(1.75, "kick", 85); add(2.5, "kick")
        add(1, "snare"); add(3, "snare")
        for i in range(8):
            add(i * 0.5, "hat", 60)
    elif st == "jazz" or st == "shuffle":
        for b in range(4):
            add(b, "ride" if st == "jazz" else "hat", 70)
        add(1.5, "ride" if st == "jazz" else "hat", 60); add(3.5, "ride" if st == "jazz" else "hat", 60)
        if st == "jazz":
            add(1, "hat", 50); add(3, "hat", 50)
            add(0, "kick", 60)
        else:
            add(0, "kick"); add(2, "kick"); add(1, "snare"); add(3, "snare")
    elif st == "funk":
        add(0, "kick"); add(0.75, "kick", 80); add(2.25, "kick", 85); add(2.5, "kick")
        add(1, "snare"); add(3, "snare"); add(3.75, "snare", 60)
        for i in range(16):
            add(i * 0.25, "hat", 55 if i % 2 else 70)
    elif st == "reggae":
        add(2, "kick"); add(2, "rim", 90)
        for i in range(8):
            add(i * 0.5, "hat", 55)
    elif st == "bossa":
        for b in (0, 1.5, 2, 3.5):
            add(b, "kick", 70)
        for b in (0, 0.75, 1.5, 2.5, 3.25):
            add(b, "rim", 70)
        for i in range(8):
            add(i * 0.5, "hat", 50)
    return hits


def render(song, rec: Recipe, sf2: str, reverb: float = 0.18) -> np.ndarray:
    import tinysoundfont

    synth = tinysoundfont.Synth(samplerate=SR, gain=-6)
    sfid = synth.sfload(sf2)
    chans = {"melody": (0, rec.lead), "comp": (1, rec.comp), "bass": (2, rec.bass)}
    for k, (ch, prog) in chans.items():
        synth.program_select(ch, sfid, 0, prog)
    synth.program_select(9, sfid, 128, 0, True)
    gains = {"melody": 1.0, "comp": 0.7, "bass": 0.95, "drums": 0.85}
    ev = []
    for k, lst in song["notes"].items():
        for s, e, p, v in lst:
            ch = 9 if k == "drums" else chans[k][0]
            key = GM_KIT[p] if k == "drums" else int(p)
            vel = int(np.clip(v * gains[k], 1, 127))
            ev.append((s, 1, ch, key, vel))
            ev.append((e, 0, ch, key, 0))
    ev.sort(key=lambda x: (x[0], x[1]))
    n_total = int(song["duration"] * SR)
    out = np.zeros((n_total, 2), np.float32)
    pos = 0
    for t, on, ch, key, vel in ev:
        tgt = min(n_total, int(t * SR))
        if tgt > pos:
            buf = synth.generate(tgt - pos)
            out[pos:tgt] = np.frombuffer(buf, dtype=np.float32).reshape(-1, 2)
            pos = tgt
        if on:
            synth.noteon(ch, key, vel)
        else:
            synth.noteoff(ch, key)
    if pos < n_total:
        buf = synth.generate(n_total - pos)
        out[pos:] = np.frombuffer(buf, dtype=np.float32).reshape(-1, 2)
    if reverb:
        out = _reverb(out, reverb)
    pk = np.abs(out).max() + 1e-9
    return (out * (0.9 / pk)).astype(np.float32)


def _reverb(x, amount, seed=1):
    from scipy.signal import fftconvolve

    rng = np.random.default_rng(seed)
    n = int(1.6 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t / 0.45)[:, None]
    ir[:int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))[:, None]
    ir /= np.sqrt((ir ** 2).sum(axis=0))
    wet = np.stack([fftconvolve(x[:, c], ir[:, c])[: x.shape[0]] for c in range(2)], axis=1)
    return (1 - amount) * x + amount * wet


def build(out_dir: str, sf2: str, names=None):
    os.makedirs(out_dir, exist_ok=True)
    import soundfile as sf

    made = []
    for rec in RECIPES:
        if names and rec.name not in names:
            continue
        song = gen_song(rec)
        y = render(song, rec, sf2)
        sf.write(os.path.join(out_dir, rec.name + ".wav"), y, SR)
        meta = dict(song)
        meta["genre"] = rec.genre
        meta["name"] = rec.name
        with open(os.path.join(out_dir, rec.name + ".json"), "w") as f:
            json.dump(meta, f)
        made.append(rec.name)
    return made


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate the synthetic ground-truth test songs")
    ap.add_argument("--out", default="eval/data/synthetic")
    ap.add_argument("--sf2", required=True, help="General MIDI SoundFont (e.g. GeneralUser GS)")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    print(build(a.out, a.sf2, a.only))
