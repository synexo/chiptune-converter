# chiptune-converter

Turn any song into an 8-bit chiptune cover, played on an emulated NES (or Game
Boy) sound chip.

Give it an MP3 (or WAV, FLAC, OGG…) and it gives you back the same song: the
vocal melody on a pulse wave, the chords as fast arpeggios or the song's own
riff on the second pulse wave, the bass line on the triangle wave and the drums
on the noise channel. You also get a MIDI file of the arrangement.

**[Try it in your browser](https://synexo.github.io/chiptune-converter/)**,
or use the command line:

```
chiptune song.mp3
# -> song_chiptune.mp3 and song_chiptune.mid
```

Everything runs on your own computer, in the browser or in Node. Nothing is
uploaded.

To hear what it does first, there are six 30-second
[sample covers](docs/samples/) of openly licensed songs, also playable on the
demo page.

## In the browser

Open the [demo](https://synexo.github.io/chiptune-converter/) and drop a song
on it. It converts straight away; then you can listen, download the MP3, MIDI
or WAV, and change the sound (sound set, what the second pulse channel plays,
channel levels, vibrato, arpeggio speed, duty cycles, stereo width). Sound
changes re-render in a few seconds because the separated parts stay in memory.

The first conversion downloads the Demucs separation model (about 170 MB) once;
the browser caches it. It uses the GPU through WebGPU when the browser offers
it, otherwise all CPU cores. A 4-minute song takes a few minutes. **Fast
mode** skips the model with a much rougher separation (and no vocal melody).

Run the web app locally:

```bash
npm install
npm run web:dev        # http://localhost:5173
```

## Command line

Node.js 20 or newer.

```bash
npm install -g github:synexo/chiptune-converter
```

The first time you convert with full separation, the command downloads the
Demucs model (about 175 MB) from the demo site into
`~/.cache/chiptune-converter/models/` and checks its checksum; after that it
works offline. To use your own copy instead, put `htdemucs.onnx` in a folder
named by `$CHIPTUNE_MODELS`, or export it from Meta's published weights (needs
Python with `torch`, `demucs` and `onnx`):

```bash
python tools/export_demucs_onnx.py ~/.cache/chiptune-converter/models/htdemucs.onnx
```

Examples:

```bash
chiptune song.mp3                          # song_chiptune.mp3 + song_chiptune.mid
chiptune song.mp3 -o cover.wav             # choose the output file / format
chiptune song.mp3 --preset gameboy         # another sound set (see below)
chiptune song.mp3 --start 30 --duration 60 # only convert one minute
chiptune song.mp3 --tempo 128              # override the detected tempo
chiptune song.mp3 --harmony arp            # pulse 2: always chord arpeggios
chiptune song.mp3 --lead-volume 1.2 --vibrato 0.5 --arp-speed 1
chiptune song.mp3 --json notes.json        # dump the arrangement (notes, chords, tempo, key)
chiptune song.mp3 --stems stems/           # also save the separated stems
chiptune song.mp3 --separation hpss        # no model: fast, rough
chiptune --help                            # all options
```

WAV, MP3, FLAC, Ogg Vorbis and Opus are read directly; other formats (M4A/AAC,
…) need [FFmpeg](https://ffmpeg.org/) on the PATH. Separated stems are cached,
so converting the same song again with other options is quick.

### Sound sets

| `--preset` | Sound |
|---|---|
| `nes` (default) | NES/Famicom 2A03: two pulse channels, triangle, noise |
| `nes-stereo` | the same, gently spread for headphones |
| `nes-soft` | rounder 50 % pulses, gentler vibrato and drums |
| `nes-bright` | thin 12.5 % pulses, fastest arpeggios, punchier drums |
| `nes-frontloader` | the NES-001 console's thinner output stage |
| `gameboy` | Game Boy: two pulse channels, the wave channel (triangle) and noise |
| `gameboy-stereo` | Game Boy with its channels panned |
| `gameboy-sawbass` | Game Boy with a saw-wave bass |

Sound settings (all default to the preset as it is): `--lead-volume`,
`--harmony-volume`, `--bass-volume`, `--drums-volume`, `--vibrato`,
`--arp-speed`, `--lead-duty`, `--harmony-duty`, `--stereo-width`.

## How it works

```
decode ─► separate (Demucs) ─► analyse ─► transcribe ─► arrange ─► chip synth ─► MP3/WAV + MIDI
          vocals/bass/         tuning,     melody,      4 chip      (emulated
          drums/other          tempo,      bass,        channels    NES APU or
                               beats,      riffs,                   Game Boy)
                               key,        drums
                               chords
```

* **Separation**: Demucs v4 (`htdemucs`, by Meta, MIT) splits the mix into
  vocals, bass, drums and other. It runs as ONNX
  (`tools/export_demucs_onnx.py`) with ONNX Runtime; the STFT around the
  network and the overlapping 7.8 s segments follow Demucs exactly.
* **Analysis**: tuning offset, tempo (choosing between half/double/dotted
  readings), a beat grid that follows tempo drift, downbeats, key, and chords
  per beat (constant-Q chroma, template matching smoothed with a Viterbi pass,
  plus power-chord detection).
* **Transcription**:
  * the vocal melody with pYIN pitch tracking on the vocal stem, segmented into
    notes at onsets and real pitch changes (vibrato and scoops stay inside one
    note);
  * the bass line with [Basic Pitch](https://github.com/spotify/basic-pitch)
    (Spotify, Apache-2.0, bundled) decoded as one low line, re-articulated at
    the bass stem's onsets so repeated notes stay separate;
  * the accompaniment's top line (riffs, piano or guitar parts, and the lead
    instrument in instrumentals) with Basic Pitch, keeping notes above the local
    accompaniment and dropping overtones;
  * drums by band-wise spectral flux on the drum stem: kick, snare, hi-hat,
    crash.
* **Arrangement** for the four channels:
  * **Pulse 1**: the vocal melody; where nobody sings for a while, the main
    instrumental line takes over. Moved by whole octaves into a good range,
    phrase by phrase.
  * **Pulse 2**: section by section, either the song's own accompaniment line or
    chord arpeggios, whichever fits the original harmony better there.
  * **Triangle** (Game Boy: wave channel): the bass line.
  * **Noise**: the drums. With one noise channel, simultaneous hits keep the most
    important one (snare > kick > crash > hi-hat).
  * Everything is snapped to a 16th-note grid built from the detected beats.
* **Synthesis**: an emulation of the NES 2A03 APU (duty cycles, 11-bit pitch
  timers, the triangle's 4-bit staircase, the 15-bit noise LFSR in both modes,
  the non-linear DAC mixer and the console's output filters), or of the Game
  Boy's pulse, wave and noise channels, driven at 60 Hz by a small
  FamiTracker-style instrument driver (volume/duty envelopes, arpeggios,
  vibrato, pitch slides). Rendering is oversampled and anti-aliased.

The code is plain JavaScript (ES modules) shared by both front ends:

| Folder | What |
|---|---|
| `lib/` | the converter: `dsp/` (FFT, STFT, onsets, beat tracking, CQT, pYIN, resampling), `analysis.js`, `transcribe/`, `arrange.js`, `synth/`, `export/midi.js`, `separation/`, `pipeline.js`, `tunables.js` |
| `lib/node/`, `bin/` | the Node host (ONNX Runtime for Node, files, stem cache) and the CLI |
| `web/` | the browser app (Vite; the converter runs in a Web Worker with onnxruntime-web) |
| `eval/` | the scoring tools and test sets |
| `tools/` | the Demucs ONNX export, web build helpers and comparison scripts |

## How good is it? (testing)

There is no single number for "a great chiptune cover", so the converter is
tested two ways. Details, per-song tables and how to rerun everything are in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

1. **Ground-truth songs.** `eval/synthsongs.js` generates 14 band-style songs
   in different genres, renders them with a General MIDI SoundFont, reverb and
   humanised timing, and keeps the notes that made them. The converter's
   melody, bass, chords, drums, tempo and key are then scored exactly.
2. **Real recordings.** 22 Creative Commons and public-domain recordings in 18
   genres (`eval/REAL_SONGS.md`, downloaded by `eval/fetch_real.js`) are scored
   without ground truth: how closely the cover's harmony matches the original,
   whether each channel's notes fit the original's harmony at that moment, how
   closely the lead follows the sung pitch, bass and drum agreement with the
   separated stems, rhythm, and listening checks such as clipping.

Latest results (CPU, Demucs on):

| Test set | Score (0–100) | Highlights |
|---|---|---|
| 14 ground-truth songs | **83.1** | bass note F1 0.88, chord root 0.90, harmony 0.87, drums 0.87, tempo 0.93 |
| 22 real recordings | **81.4** | lead on the sung pitch 0.82, harmony fit 0.80 (pulse 2) and 0.98 (triangle), no clipping |

The JavaScript version scores the same as the Python version it replaced
(82.1 and 80.9 on the same audio for both); see
[`docs/EVALUATION.md`](docs/EVALUATION.md#3-check-against-the-python-version).

## Limitations

* Very dense mixes (big orchestras, wall-of-guitar metal) separate less
  cleanly, so the harmony gets simpler and the lead can wander between parts.
* Rap is turned into the rhythm and contour of the voice on a pulse wave; it
  works, but it is not a melody.
* Songs that change tempo abruptly or use odd meters can lose the beat grid
  for a while; `--tempo` helps when the detected tempo is off by a factor.
* Only the standard chip channels are used (no DPCM samples, no expansion
  chips).
* The browser's ONNX Runtime can round a few values differently from the Node
  one, so now and then a borderline note comes out differently in the browser.

## Development

```bash
npm install
npm test                                          # unit tests against librosa/SciPy reference values
node eval/synthsongs.js --sf2 GeneralUser-GS.sf2 --out eval/data/synthetic
node eval/fetch_real.js --out eval/data/real
node eval/run_eval.js synthetic --data eval/data/synthetic
node eval/run_eval.js real --data eval/data/real
npm run web:build                                  # web/dist, as published on GitHub Pages
```

The reference values in `test/fixtures/` were made with the original Python
implementation (version 1, commit `78444ca`) and librosa (`test/python/`);
the JavaScript port reproduces them. `tools/compare/README.md` says how to
rerun the Python comparisons.

## License

MIT, see [`LICENSE`](LICENSE). The project bundles Spotify's Basic Pitch model
(Apache-2.0) and uses, unmodified, lamejs and codec-parser (LGPL-3.0) and the
mpg123-based MP3 decoder (LGPL-2.1); see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for these and every other
library. Covers you make of other people's songs are derivative works of those
songs: their licence, not this tool's, decides what you may do with them. The
sample covers in `docs/samples/` are under the CC BY 3.0 licence of their
original recordings; the credits are in [`docs/samples/README.md`](docs/samples/README.md).
