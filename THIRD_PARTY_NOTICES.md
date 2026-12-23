# Third-party notices

chiptune-converter itself is released under the MIT License (see `LICENSE`).
It bundles one third-party component and depends on the libraries below.

## Bundled

### Basic Pitch (Spotify) — Apache License 2.0

`models/basic_pitch_nmp.onnx` is the ICASSP 2022 note-transcription model from
Basic Pitch, and `lib/transcribe/basicPitch.js` contains code adapted from
Basic Pitch's inference and note-decoding modules.

    Basic Pitch
    Copyright 2022 Spotify AB

    This product includes software developed at
    Spotify AB (http://www.spotify.com/).

Licensed under the Apache License, Version 2.0; the full text is in
`LICENSES/Apache-2.0.txt`. Upstream: https://github.com/spotify/basic-pitch

Changes made here: the model is run directly with ONNX Runtime (no
TensorFlow), the decoding is ported to JavaScript, and a monophonic line
decoder (`monoDecode`) was added.

## Demucs model (Meta AI) — MIT

The separation model `htdemucs.onnx` is an ONNX export
(`tools/export_demucs_onnx.py`) of Meta's pretrained Demucs v4 `htdemucs`
weights, which are MIT licensed (https://github.com/facebookresearch/demucs).
It is not stored in this repository; the demo site's build creates it and
serves it alongside the web app.

## Dependencies (installed by npm, used unmodified)

| Component | Licence | Used for |
|---|---|---|
| onnxruntime-node, onnxruntime-web (Microsoft) | MIT | running the Demucs and Basic Pitch models |
| @breezystack/lamejs (port of LAME) | LGPL-3.0 | MP3 encoding |
| @audio/decode-mp3 with mpg123-decoder (mpg123) | MIT wrapper; mpg123 LGPL-2.1 | MP3 decoding |
| @audio/decode-flac, @audio/decode-vorbis, @audio/decode-opus, @wasm-audio-decoders/* | MIT | FLAC/Ogg/Opus decoding |
| codec-parser | LGPL-3.0-or-later | Ogg/FLAC frame parsing for the decoders |
| @eshaz/web-worker | Apache-2.0 | decoder worker support |
| coi-serviceworker (web build only) | MIT | cross-origin isolation on static hosts (threads in the browser) |
| protobufjs, flatbuffers, long, guid-typescript, platform and other ONNX Runtime dependencies | BSD-3-Clause / Apache-2.0 / ISC / MIT | |
| FFmpeg (optional external program) | LGPL/GPL | reading formats such as M4A/AAC; run as a separate process, not distributed |

The LGPL components are separate, unmodified packages; you can replace them
with any compatible build.

## Development and evaluation only (not part of the installed package)

| Component | Licence |
|---|---|
| Vite | MIT |
| spessasynth_core (test-song rendering) | Apache-2.0 |
| Playwright (browser check in CI) | Apache-2.0 |
| GeneralUser GS SoundFont (downloaded by the eval scripts, not redistributed) | GeneralUser GS License v2.0 (free use, including commercial) |
| Test recordings (downloaded by `eval/fetch_real.js`, not redistributed) | CC BY 3.0 / CC BY-SA 3.0 / Public Domain — see `eval/REAL_SONGS.md` |
| PyTorch, Demucs, onnx (only to export the Demucs model) | BSD-3-Clause style / MIT / Apache-2.0 |
