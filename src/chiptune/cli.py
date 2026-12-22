"""Command line interface.

    chiptune song.mp3                      # -> song_chiptune.mp3 (+ .mid)
    chiptune song.mp3 -o cover.wav --preset nes-stereo
    chiptune serve                         # local web page at http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

from . import __version__


def _default_out(inp: str) -> str:
    base = os.path.splitext(os.path.basename(inp))[0]
    ext = ".mp3" if shutil.which("ffmpeg") else ".wav"
    return os.path.join(os.path.dirname(os.path.abspath(inp)), f"{base}_chiptune{ext}")


def build_parser() -> argparse.ArgumentParser:
    from .synth.presets import PRESETS

    p = argparse.ArgumentParser(
        prog="chiptune",
        description="Turn any song into an NES-style chiptune cover.",
        epilog="Run 'chiptune serve' for a local web page instead.",
    )
    p.add_argument("input", help="audio file (mp3, wav, flac, ogg, m4a, ...)")
    p.add_argument("-o", "--output", help="output audio file (.wav, .mp3, .flac, .ogg); default: <input>_chiptune.mp3")
    p.add_argument("--midi", nargs="?", const="auto", default="auto",
                   help="also write a MIDI file (default: next to the output). Use --no-midi to skip.")
    p.add_argument("--no-midi", action="store_true", help="do not write a MIDI file")
    p.add_argument("--json", metavar="PATH", help="write the arrangement (notes, chords, tempo) as JSON")
    p.add_argument("--stems", metavar="DIR", help="also save the separated stems as WAV files")
    p.add_argument("--preset", default="nes", choices=sorted(PRESETS), help="sound preset (default: nes)")
    p.add_argument("--tempo", type=float, help="override the detected tempo (BPM)")
    p.add_argument("--start", type=float, default=0.0, help="start at this many seconds into the song")
    p.add_argument("--duration", type=float, help="only convert this many seconds")
    p.add_argument("--separation", default="auto", choices=["auto", "demucs", "hpss"],
                   help="source separation: demucs (best, needs PyTorch), hpss (fast, rough)")
    p.add_argument("--model", default="htdemucs", help="Demucs model name (default: htdemucs)")
    p.add_argument("--harmony", default="auto", choices=["auto", "arp", "counter", "echo", "off"],
                   help="what pulse 2 plays: auto (default: the song's own accompaniment line where it fits, "
                        "chord arpeggios elsewhere), arp, counter, echo of the lead, or off")
    p.add_argument("--arp-rhythm", default="beat", choices=["beat", "bar", "chord"],
                   help="how often arpeggios restart (default: every beat)")
    p.add_argument("--no-drums", action="store_true", help="leave the noise channel empty")
    p.add_argument("--grid", type=int, default=4, help="grid steps per beat (4 = 16th notes, 3 = triplets)")
    p.add_argument("--no-cache", action="store_true", help="do not cache separated stems")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("--version", action="version", version=f"chiptune-converter {__version__}")
    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "serve":
        from .web.server import main as serve_main

        return serve_main(argv[1:])
    args = build_parser().parse_args(argv)
    if not os.path.exists(args.input):
        print(f"error: {args.input} not found", file=sys.stderr)
        return 2

    from . import audio as A
    from .arrange import ArrangeOptions
    from .export.midi import write_midi
    from .pipeline import ConvertOptions, arrangement_to_json, convert
    from .separation import demucs_available

    if args.separation == "auto" and not demucs_available() and not args.quiet:
        print("note: Demucs/PyTorch not installed, using the rough built-in separation. "
              "Install with: pip install 'chiptune-converter[demucs]'", file=sys.stderr)

    opts = ConvertOptions(
        separation=args.separation,
        demucs_model=args.model,
        preset=args.preset,
        tempo=args.tempo,
        start=args.start,
        duration=args.duration,
        cache=not args.no_cache,
        verbose=not args.quiet,
        arrange=ArrangeOptions(subdivisions=args.grid, harmony=args.harmony, arp_rhythm=args.arp_rhythm,
                               drums=not args.no_drums),
    )
    res = convert(args.input, opts)
    out = args.output or _default_out(args.input)
    A.save(out, res.audio, res.sample_rate)
    written = [out]
    if not args.no_midi:
        midi = os.path.splitext(out)[0] + ".mid" if args.midi == "auto" else args.midi
        write_midi(res.arrangement, midi)
        written.append(midi)
    if args.json:
        with open(args.json, "w") as fh:
            fh.write(arrangement_to_json(res.arrangement))
        written.append(args.json)
    if args.stems:
        os.makedirs(args.stems, exist_ok=True)
        for name, y in res.stems.items():
            path = os.path.join(args.stems, f"{name}.wav")
            A.save(path, y)
            written.append(path)
    if not args.quiet:
        an = res.arrangement.analysis
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        counts = ", ".join(f"{k} {len(v)}" for k, v in res.arrangement.channels.items())
        print(f"{an.tempo:.0f} BPM, {names[an.key_tonic]} {an.key_mode}; notes: {counts}")
        for w in written:
            print(f"wrote {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
