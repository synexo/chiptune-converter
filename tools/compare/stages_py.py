"""python tools/compare/stages_py.py mix.wav stems_dir out.json  (same as stages_js.mjs, Python version)"""
import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.environ.get("CHIPTUNE_PY_SRC", os.path.join(os.path.dirname(__file__), "..", "..", "src")))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from chiptune.analysis import analyze  # noqa: E402
from chiptune.arrange import arrange  # noqa: E402
from chiptune.pipeline import ConvertOptions, arrangement_to_json, transcribe_lines  # noqa: E402

mix, sr = sf.read(sys.argv[1], dtype="float32", always_2d=True)
stems = {}
for k in ("drums", "bass", "other", "vocals"):
    stems[k] = np.fromfile(os.path.join(sys.argv[2], k + ".f32"), dtype=np.float32).reshape(-1, 2)
an = analyze(mix, stems)
lines = transcribe_lines(mix, stems, an, ConvertOptions())
arr = arrange(an, lines)
out = {"arrangement": json.loads(arrangement_to_json(arr)),
       "lines": {k: [{kk: vv for kk, vv in asdict(n).items() if vv is not None} for n in v] for k, v in lines.items() if k != "other_poly"}}
json.dump(out, open(sys.argv[3], "w"), default=float)
print("ok")
