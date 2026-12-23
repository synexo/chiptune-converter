# Python ↔ JavaScript comparison tools

These scripts were used to check the JavaScript port against the original
Python version (v1, commit `78444ca`), stage by stage and score by score.
The Python code is no longer in the repository; to rerun them, check it out
next to this one and point the scripts at it:

```bash
git worktree add ../chiptune-v1 78444ca
python -m venv .venv && .venv/bin/pip install -e "../chiptune-v1[demucs,eval]"

# same stems for both (Demucs with shifts=0, written as .f32 files)
.venv/bin/python tools/compare/separate_py.py song.wav /tmp/stems
# every stage compared (tempo, key, beats, chords, lines, arrangement)
CHIPTUNE_PY_SRC=../chiptune-v1/src .venv/bin/python tools/compare/stages_py.py song.wav /tmp/stems /tmp/py_stages.json
node tools/compare/stages_js.mjs song.wav /tmp/stems /tmp/js_stages.json
node tools/compare/diff_stages.mjs /tmp/py_stages.json /tmp/js_stages.json

# Python scores with deterministic Demucs (shifts=0), as the port uses
CHIPTUNE_PY_ROOT=../chiptune-v1 .venv/bin/python tools/compare/py_eval_shift0.py real --data eval/data/real --out /tmp/py_real --no-audio
```

`test/python/make_reference_synth.py` reads `CHIPTUNE_PY_SRC` the same way.
`test/python/make_reference.py` needs only librosa, NumPy and SciPy.

The other scripts are pure JavaScript: `separate_js.mjs` (Demucs in Node),
`web_runtime_node.mjs` (onnxruntime-web's WebAssembly backend in Node against
onnxruntime-node) and `decode_check.mjs` (the built-in decoders against ffmpeg).
