"""Reference registers/audio from the Python synthesiser for test/synth.test.js.

    python test/python/make_reference_synth.py test/fixtures/notes.json test/fixtures/reference_synth.json
"""
import json
import os
import sys

sys.path.insert(0, os.environ.get("CHIPTUNE_PY_SRC", os.path.join(os.path.dirname(__file__), "..", "..", "src")))
import numpy as np  # noqa: E402

from chiptune.ir import Note  # noqa: E402
from chiptune.synth import get_preset, render, sequence  # noqa: E402
from chiptune.audio import normalize_loudness  # noqa: E402

spec = json.load(open(sys.argv[1]))
chans = {k: [Note(n["start"], n["end"], n["pitch"], n.get("velocity", 1.0), tuple(n["chord"]) if n.get("chord") else None,
                  n.get("instrument"), n.get("drum")) for n in v] for k, v in spec["channels"].items()}
out = {}
for preset in ("nes", "nes-stereo"):
    p = get_preset(preset)
    regs = sequence(chans, p["channels"], spec["duration"])
    y = render(regs, sample_rate=44100, pan=p["pan"])
    n = int(round(spec["duration"] * 44100)) + int(0.5 * 44100)
    y = normalize_loudness(y[:n])
    r = {f: getattr(regs, f).tolist() for f in ("p1_period", "p1_vol", "p1_duty", "p2_period", "p2_vol", "p2_duty",
                                                 "tri_period", "tri_on", "noise_period", "noise_vol", "noise_mode")}
    out[preset] = {"regs": r, "n": int(y.shape[0]), "left": np.round(y[::37, 0], 6).tolist(), "right": np.round(y[::37, 1], 6).tolist()}
json.dump(out, open(sys.argv[2], "w"))
print("wrote", sys.argv[2])
