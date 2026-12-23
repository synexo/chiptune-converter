"""Run the Python evaluation with deterministic Demucs (shifts=0), the setting the JS port uses.

    python tools/compare/py_eval_shift0.py synthetic --data DIR --out DIR --no-audio
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY_ROOT = os.environ.get("CHIPTUNE_PY_ROOT", os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(PY_ROOT, "src"))
sys.path.insert(0, os.path.join(PY_ROOT, "eval"))
os.environ.setdefault("CHIPTUNE_CACHE", "/tmp/chiptune-py-shift0")

import chiptune.separation as S  # noqa: E402

_orig = S.separate


def separate(y, method="auto", model="htdemucs", cache=True, device=None, shifts=1, progress=False):
    return _orig(y, method=method, model=model, cache=cache, device=device, shifts=0, progress=progress)


S.separate = separate
import chiptune.pipeline as PL  # noqa: E402

PL.separate = separate
import run_eval  # noqa: E402

run_eval.main()
