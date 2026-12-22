# chiptune-converter

Turn any song into an 8-bit, NES-style chiptune cover.

Give it an MP3 (or WAV, FLAC, OGG, M4A…) and it gives you back the same song
played on an emulated Nintendo Entertainment System sound chip: the vocal melody
on a pulse wave, the chords as fast arpeggios or the song's own riff on the
second pulse wave, the bass line on the triangle wave and the drums on the noise
channel. You also get a MIDI file of the arrangement.

```
chiptune song.mp3
# -> song_chiptune.mp3 and song_chiptune.mid
```

Everything runs locally on your computer. No account, no upload.

## Install

Python 3.10 or newer. [FFmpeg](https://ffmpeg.org/) is recommended (needed to
read MP3/M4A reliably and to write MP3).

```bash
pip install "chiptune-converter[demucs] @ git+https://github.com/synexo/chiptune-converter"
```

The `[demucs]` extra installs [Demucs](https://github.com/facebookresearch/demucs)
and PyTorch, which split the song into vocals, bass, drums and other
instruments. It is what makes the covers sound like the original, so install
it unless you really cannot. The first conversion downloads the Demucs model
(about 80 MB) once.

Without the extra, a much rougher built-in separation is used.

## Use it

```bash
chiptune song.mp3                          # song_chiptune.mp3 + song_chiptune.mid
chiptune song.mp3 -o cover.wav             # choose the output file / format
chiptune song.mp3 --preset nes-stereo      # gentle stereo spread for headphones
chiptune song.mp3 --start 30 --duration 60 # only convert one minute
chiptune song.mp3 --tempo 128              # override the detected tempo
chiptune song.mp3 --harmony arp            # pulse 2: always chord arpeggios
chiptune song.mp3 --json notes.json        # dump the arrangement (notes, chords, tempo, key)
chiptune song.mp3 --stems stems/           # also save the separated stems
chiptune --help                            # all options
```

Or use the local web page: drop a file in, listen, download.

```bash
chiptune serve        # opens http://127.0.0.1:8765
```

A 4-minute song takes roughly 2-4 minutes on a 4-core laptop CPU (much less
with a GPU). Separated stems are cached, so converting the same song again with
different options is quick.

## How it works

```
decode ─► separate (Demucs) ─► analyse ─► transcribe ─► arrange ─► 2A03 synth ─► MP3/WAV + MIDI
          vocals/bass/         tuning,     melody,      4 NES       (emulated
          drums/other          tempo,      bass,        channels    NES APU)
                               beats,      riffs,
                               key,        drums
                               chords
```

* **Separation**: Demucs v4 (`htdemucs`) splits the mix into vocals, bass,
  drums and other.
* **Analysis**: tuning offset, tempo (choosing between half/double/dotted
  readings), a beat grid that follows tempo drift, downbeats, key, and chords
  per beat (template matching smoothed with a Viterbi pass, plus power-chord
  detection).
* **Transcription**:
  * the vocal melody with pYIN pitch tracking on the vocal stem, segmented into
    notes at onsets and real pitch changes (vibrato and scoops stay inside one
    note);
  * the bass line with [Basic Pitch](https://github.com/spotify/basic-pitch)
    (bundled, run with ONNX Runtime) decoded as one low line, re-articulated at
    the bass stem's onsets so repeated notes stay separate;
  * the accompaniment's top line (riffs, piano or guitar parts, and the lead
    instrument in instrumentals) with Basic Pitch, keeping notes above the local
    accompaniment and dropping overtones;
  * drums by band-wise spectral flux on the drum stem: kick, snare, hi-hat,
    crash.
* **Arrangement** for the four NES channels:
  * **Pulse 1**: the vocal melody; where nobody sings for a while, the main
    instrumental line takes over. Moved by whole octaves into a good pulse-wave
    range, phrase by phrase.
  * **Pulse 2**: section by section, either the song's own accompaniment line or
    chord arpeggios, whichever fits the original harmony better there.
  * **Triangle**: the bass line.
  * **Noise**: the drums. With one noise channel, simultaneous hits keep the most
    important one (snare > kick > crash > hi-hat).
  * Everything is snapped to a 16th-note grid built from the detected beats.
* **Synthesis**: a vectorised emulation of the NES 2A03 APU: the real duty
  cycles, 11-bit pitch timers, the triangle's 4-bit staircase, the 15-bit noise
  LFSR in both modes, the non-linear DAC mixer and the console's output
  filters, driven at 60 Hz by a small FamiTracker-style instrument driver
  (volume/duty envelopes, arpeggios, vibrato, pitch slides). Rendering is
  oversampled and anti-aliased.

Everything lives in `src/chiptune/`; the pipeline is in `pipeline.py`.

## How good is it? (testing)

There is no single number for "a great chiptune cover", so the converter is
tested two ways. Details, per-song tables and how to rerun everything are in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

1. **Ground-truth songs.** `eval/synthsongs.py` generates 14 band-style songs
   in different genres (pop, rock, metal, EDM, hip-hop, jazz, funk, reggae,
   ballad, folk, waltz, bossa nova, blues), renders them with a General MIDI
   SoundFont, reverb and humanised timing, and keeps the notes that made them.
   The converter's melody, bass, chords, drums, tempo and key are then scored
   exactly against those notes.
2. **Real recordings.** 22 Creative Commons and public-domain recordings in 18
   genres (`eval/REAL_SONGS.md`, downloaded by `eval/fetch_real.py`) are scored
   without ground truth: how closely the cover's harmony matches the original,
   whether each channel's notes belong to the original's harmony at that
   moment, how closely the lead follows the sung pitch, bass and drum agreement
   with the separated stems, rhythm, and listening checks such as clipping.

Latest results (version 1.0.0):

| Test set | Score (0-100) | Highlights |
|---|---|---|
| 14 ground-truth songs | **82.6** | bass note F1 0.91, chord root 0.92, drum hits 0.93, tempo 0.93 |
| 22 real recordings | **80.8** | lead plays the sung pitch 82 % of the time, harmony fit 0.78 / 0.95 (pulse 2 / triangle), no clipping |

Strongest on songs with a clear lead: pop, rock, indie, folk, soul, punk,
hip-hop and vocal jazz (84-98). Weakest (64-72) on instrumental funk and
electronic music, dense metal, string orchestra and a sparse acoustic reggae
track, and on odd metres. Per-song tables are in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

## Limitations

* Very dense mixes (big orchestras, wall-of-guitar metal) separate less
  cleanly, so the harmony gets simpler and the lead can wander between parts.
* Rap is turned into the rhythm and contour of the voice on a pulse wave; it
  works, but it is not a melody.
* Songs that change tempo abruptly or use odd meters can lose the beat grid
  for a while; `--tempo` helps when the detected tempo is off by a factor.
* Only the standard 2A03 channels are used (no DPCM samples, no expansion
  chips), on purpose.

## Development

```bash
pip install -e ".[demucs,eval,dev]"
pytest
python eval/synthsongs.py --sf2 GeneralUser-GS.sf2 --out eval/data/synthetic
python eval/fetch_real.py --out eval/data/real
python eval/run_eval.py synthetic --data eval/data/synthetic
python eval/run_eval.py real --data eval/data/real
```

The earlier browser prototype (Vite + Basic Pitch + demucs-web) was replaced by
this Python implementation because the quality tools and the batch testing that
tuned it need it; `chiptune serve` gives the same drop-a-file experience in the
browser.

## License

MIT, see [`LICENSE`](LICENSE). It bundles Spotify's Basic Pitch model and
decoding code under the Apache License 2.0; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for that and for the licences
of the libraries it uses. Covers you make of other people's songs are
derivative works of those songs: their licence, not this tool's, decides what
you may do with them.
