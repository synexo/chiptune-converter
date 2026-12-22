# Third-party notices

chiptune-converter itself is released under the MIT License (see `LICENSE`).
It bundles one third-party component and relies on several others.

## Bundled

### Basic Pitch (Spotify) — Apache License 2.0

`src/chiptune/models/basic_pitch_nmp.onnx` is the ICASSP 2022 note-transcription
model from Basic Pitch, and `src/chiptune/transcribe/basic_pitch_lite.py`
contains code adapted from Basic Pitch's inference and note-decoding modules.

    Basic Pitch
    Copyright 2022 Spotify AB

    This product includes software developed at
    Spotify AB (http://www.spotify.com/).

Licensed under the Apache License, Version 2.0; the full text is in
`LICENSES/Apache-2.0.txt`. Upstream: https://github.com/spotify/basic-pitch

Changes made here: the model is run directly with onnxruntime (no TensorFlow),
and a monophonic line decoder (`mono_decode`, `line_viterbi`) was added.

## Used at run time (installed separately, not bundled)

| Component | Licence | Notes |
|---|---|---|
| Demucs (Meta AI) and its pretrained `htdemucs` weights | MIT | optional `[demucs]` extra; weights are downloaded by Demucs on first use |
| PyTorch / torchaudio | BSD-3-Clause style | optional, needed by Demucs |
| NumPy, SciPy | BSD-3-Clause | |
| librosa | ISC | |
| soundfile (libsndfile) | BSD-3-Clause (libsndfile: LGPL-2.1, dynamically linked) | |
| ONNX Runtime | MIT | runs the Basic Pitch model |
| pretty_midi | MIT | MIDI export |
| FFmpeg | LGPL/GPL | optional external program for MP3/M4A input and MP3 output; invoked as a separate process |

## Evaluation only (`eval/`, not part of the installed package)

| Component | Licence |
|---|---|
| mir_eval | MIT |
| tinysoundfont | MIT |
| GeneralUser GS SoundFont (downloaded by the eval script, not redistributed) | GeneralUser GS License v2.0 (free use, including commercial) |
| Test recordings (downloaded by `eval/fetch_real.py`, not redistributed) | CC BY 3.0 / CC BY-SA 3.0 / Public Domain — see `eval/REAL_SONGS.md` |

Because every bundled or required component uses a permissive licence (MIT,
BSD, ISC, Apache-2.0), the most permissive option, MIT, was chosen for this
project. Apache-2.0 code may be included in an MIT-licensed project as long as
its licence text and NOTICE are kept, which this file and `LICENSES/` do.
