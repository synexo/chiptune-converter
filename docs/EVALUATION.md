# Evaluation

How chiptune-converter is tested, and the latest results (version 2, the
JavaScript port; Demucs `htdemucs` exported to ONNX, run on the CPU with
onnxruntime-node, one pass with no random shift).

## 1. Ground-truth songs (synthetic)

`eval/synthsongs.js` builds 14 short songs from genre recipes: a chord
progression, a lead melody (made from chord tones and scale steps in repeated
motifs), a comping part, a bass pattern and a drum groove typical of the genre,
with swing where the genre has it. They are rendered with the GeneralUser GS
SoundFont, humanised (timing jitter, velocity changes) and given reverb, so the
separation and transcription stages work on a real mixed signal. Because the
notes are known, every part of the cover can be scored exactly.

| Measure | What it checks |
|---|---|
| melody | 50 % note F1 (onset within 100 ms, same pitch class) + 50 % frame-level pitch-class accuracy of pulse 1 against the real melody |
| bass | the same for the triangle against the real bass line |
| chords | per-frame accuracy of the detected chord root, and of root + major/minor (a power chord counts as either) |
| harmony | share of pulse-2 sounding time whose notes belong to the true chord or melody |
| drums | 60 % F1 of any hit + 40 % mean F1 of kick, snare and hi-hat (50 ms tolerance). The NES has one noise channel, so the reference keeps only the most important of simultaneous hits, exactly as the converter must |
| rhythm | tempo within 4 % (half credit for a double/half/dotted reading) + beat-tracking F-measure |
| key | MIREX key score (1 exact, 0.5 fifth, 0.3 relative, 0.2 parallel) |

The song score is the weighted mean: melody 30 %, bass 15 %, chords 15 %,
harmony 10 %, drums 15 %, rhythm 10 %, key 5 %.

Averages over the 14 songs: melody note F1 0.71 and pitch-class accuracy 0.81,
bass note F1 0.88, chord root 0.90 and major/minor 0.86, harmony 0.87, drums
any-hit F1 0.87, tempo 0.93, key 0.71.

| song | genre | score | melody | bass | chords | harmony | drums | rhythm | key |
|---|---|---|---|---|---|---|---|---|---|
| synth_ballad | ballad | 85.3 | 0.56 | 0.92 | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 |
| synth_blues | blues | 73.0 | 0.79 | 0.36 | 0.75 | 0.77 | 0.66 | 0.99 | 1.00 |
| synth_bossa | latin | 74.0 | 0.78 | 0.95 | 0.64 | 0.57 | 0.89 | 0.51 | 0.50 |
| synth_edm | electronic | 88.3 | 0.81 | 0.97 | 0.99 | 0.99 | 0.91 | 0.99 | 0.20 |
| synth_folk | folk/country | 91.1 | 0.82 | 0.93 | 0.91 | 0.90 | 1.00 | 0.99 | 1.00 |
| synth_funk | funk | 80.5 | 0.81 | 0.93 | 0.80 | 0.61 | 0.97 | 0.98 | 0.00 |
| synth_hiphop | hip-hop | 90.0 | 0.80 | 0.98 | 1.00 | 1.00 | 0.99 | 0.99 | 0.30 |
| synth_jazz | jazz | 64.5 | 0.70 | 0.93 | 0.53 | 0.69 | 0.00 | 0.98 | 1.00 |
| synth_metal | metal | 74.2 | 0.84 | 0.76 | 0.84 | 0.82 | 0.66 | 0.44 | 0.50 |
| synth_pop | pop | 94.0 | 0.83 | 0.98 | 1.00 | 1.00 | 0.98 | 0.99 | 1.00 |
| synth_pop_female | pop | 81.2 | 0.39 | 0.98 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 |
| synth_reggae | reggae | 83.8 | 0.75 | 0.93 | 0.93 | 0.98 | 0.85 | 0.58 | 1.00 |
| synth_rock | rock | 95.4 | 0.90 | 0.92 | 0.99 | 0.99 | 1.00 | 0.99 | 1.00 |
| synth_waltz | classical/waltz | 88.5 | 0.88 | 0.88 | 0.94 | 0.94 | – | 0.99 | 0.50 |
| **mean** | | **83.1** | 0.76 | 0.89 | 0.88 | 0.87 | 0.84 | 0.89 | 0.71 |

Notes: in these songs the "lead" is an instrument, not a voice, so it lands in
Demucs' *other* stem together with the accompaniment; that is the hardest case
for the melody (hip-hop's electric-piano lead and the choir lead in
`synth_pop_female` are the weakest). Odd metres and syncopated grooves
(waltz, bossa nova, the 150 BPM metal song) are where tempo detection still
picks a related but wrong tempo. In the jazz song the soft brushed kit and
ride cymbal are taken for bleed, so the cover has no drums; that is the
drum gate being too strict for very quiet kits.

## 2. Real recordings

22 openly licensed recordings in 18 genres (`eval/REAL_SONGS.md`), 60-second
excerpts, fetched by `eval/fetch_real.js` (which checks each licence on the
source before using a file). There is no ground truth, so the scores compare
the cover with the original audio and with its separated stems:

| Measure | What it checks |
|---|---|
| harmonic similarity | beat-synchronous chroma of the cover's pitched channels vs the original without drums, expressed as the margin over the best *wrong* transposition (0.35 margin or more = 1.0), so merely sounding tonal earns nothing |
| harmony fit | for pulse 2 and the triangle, the share of sounding beats whose notes are among the 4 strongest pitch classes of the original on that beat |
| melody | on songs with vocals: share of frames where the singer is clearly audible and pulse 1 plays the sung pitch class (pitch from pYIN on the vocal stem) |
| bass | pitch-class agreement of the triangle with an independent Basic Pitch transcription of the bass stem |
| drums | onset F1 of the noise channel against onsets detected in the drum stem (only when the song has drums) |
| rhythm | beat F-measure of the cover (beat-tracked on its own) against the original's beats |
| quality | no clipping, no impossible overlaps, coverage, not too many tiny notes or wild leaps |

Weights: harmonic similarity 15 %, harmony fit 15 %, melody 30 %, bass 15 %,
drums 15 %, rhythm 5 %, quality 5 %.

Honest caveats: the melody measure uses the same pitch tracker as the
converter, so it measures what segmentation, quantisation and arrangement keep
of the sung line, not pitch-tracking errors themselves; a second, independent
check (note F1 against a Basic Pitch transcription of the vocals) averages
0.44, which mostly reflects how differently two transcribers cut a sung line
into notes. Real-song scores are best read relative to each other and across
versions.

Averages: melody 0.82 with the lead playing during 95 % of clearly sung frames,
harmony fit 0.80 (pulse 2) and 0.98 (triangle), drums 0.89, no clipping
(highest peak 0.95), no channel overlaps. Songs with vocals average 83.9,
instrumentals 77.8.

| song | genre | score | harmonic_similarity | harmony_fit | melody | bass | drums | rhythm | quality |
|---|---|---|---|---|---|---|---|---|---|
| aisha_sal_diri_like_your_girls_do | r&b (vocal) | 78.5 | 0.71 | 0.85 | 0.70 | 0.73 | 0.94 | 0.93 | 1.00 |
| alan_sanderson_lost_and_found | singer-songwriter (vocal) | 68.7 | 0.50 | 0.91 | 0.73 | 0.40 | 0.97 | 0.99 | 1.00 |
| avenger_kills_law_abiding_citizen | metal | 66.3 | 0.45 | 0.91 | 0.99 | 0.35 | 0.79 | 0.15 | 1.00 |
| baked_goods_bringin_the_sauce | hip-hop | 87.8 | 0.80 | 0.92 | 0.85 | 0.85 | 0.98 | 0.98 | 1.00 |
| brahms_hungarian_dance_5 | classical (string orchestra) | 69.6 | 0.56 | 0.80 | – | 0.70 | – | 0.88 | 1.00 |
| christy_lamartine_tutto | jazz | 98.6 | 1.00 | 0.90 | – | 0.93 | 1.00 | 0.99 | 1.00 |
| come_taste_the_misery_dim_the_lights | alternative rock (vocal) | 92.0 | 1.00 | 0.97 | 0.77 | 0.89 | 0.96 | 0.99 | 1.00 |
| devon_elizabeth_outta_here | country/pop (vocal) | 87.0 | 0.90 | 0.84 | 0.70 | 0.85 | 0.98 | 0.98 | 1.00 |
| forget_the_whale_10_days | blues rock (vocal) | 91.3 | 1.00 | 0.93 | 0.80 | 0.86 | 0.91 | 0.97 | 1.00 |
| heiko_sunfyah_eines_tages | reggae (vocal) | 65.6 | 0.39 | 0.96 | 0.78 | – | – | 0.93 | 1.00 |
| josh_woodward_airplane_mode | indie rock (vocal) | 93.4 | 1.00 | 0.94 | 0.89 | 0.88 | 0.94 | 0.74 | 1.00 |
| josh_woodward_the_dreamers | pop (vocal) | 95.8 | 1.00 | 0.96 | 0.93 | 0.89 | 0.98 | 0.93 | 1.00 |
| karissa_hobbs_lets_go_fishin | folk (vocal) | 86.7 | 0.84 | 0.90 | 0.88 | 0.87 | 0.82 | 0.81 | 1.00 |
| kevin_macleod_sugar_plum_fairy | classical (orchestral) | 82.4 | 0.85 | 0.96 | 0.71 | – | – | 0.89 | 1.00 |
| kevin_macleod_vibe_ace | jazz/lounge | 76.2 | 0.66 | 0.79 | – | 0.70 | 0.81 | 0.92 | 1.00 |
| kimiko_ishizaka_goldberg_var1 | classical piano | 78.9 | 0.69 | 0.89 | – | – | – | 0.95 | 1.00 |
| king_gizzard_polygondwanaland | psychedelic rock (vocal) | 84.4 | 0.83 | 0.83 | 0.89 | 0.82 | 0.70 | 0.89 | 1.00 |
| kriss_distant_galaxy | electronic | 72.5 | 0.52 | 0.77 | – | 0.65 | 0.94 | 0.96 | 1.00 |
| mai_ya_amistad | latin (vocal) | 74.7 | 0.54 | 0.88 | 0.78 | 0.85 | 0.82 | 0.76 | 1.00 |
| prospect_of_idiots_lost_in_space | funk | 67.9 | 0.49 | 0.84 | – | 0.74 | 0.69 | 0.97 | 1.00 |
| seth_power_fire | soul (vocal) | 87.8 | 0.92 | 0.92 | 0.84 | 0.80 | 0.91 | 0.69 | 1.00 |
| vitne_lost_and_found | punk (vocal) | 84.2 | 0.86 | 0.87 | 0.91 | 0.66 | 0.93 | 0.34 | 1.00 |
| **mean** | | **81.4** | 0.75 | 0.89 | 0.82 | 0.76 | 0.89 | 0.85 | 1.00 |

## 3. Check against the Python version

Version 1 was written in Python (librosa, SciPy, PyTorch Demucs). The
JavaScript port reproduces it step by step, and was checked three ways:

* **Every stage on the same stems.** On all 22 real songs, with the same
  separated stems, the port finds the same tempo, key, beats and chords and the
  same melody, bass and accompaniment lines as Python. Across all 22 songs, one
  pulse-1 note differs, from a one-frame difference in pitch tracking.
* **Separation.** Demucs in ONNX against PyTorch: 81 to 95 dB signal-to-
  distortion on every stem, so the difference cannot be heard.
* **Scores.** Both versions scored on the same audio, with Demucs run once
  without a random shift (the published Python figures used a random shift,
  which moves single songs by a point or so):

| Set | Python | JavaScript |
|---|---|---|
| ground-truth songs, rendered by the Python generator | 82.1 | 82.1 |
| real recordings | 80.9 | 80.9 |

  Every real song is within 0.5 points. The ground-truth table above uses
  songs rendered by the JavaScript generator, which uses a different SoundFont
  player (SpessaSynth instead of FluidSynth), so single songs move in both
  directions there (mean 82.2 at the port; 82.3 now, see below).

The browser app runs the same code; a CI job converts a test file in headless
Chromium and checks that it gives the same notes as Node.

## 4. What moved the numbers

| Change | Effect |
|---|---|
| Version 2: the beat grid is moved onto the attacks, found with a finer onset envelope; it sat about 30 ms after them, and every note and drum hit snapped to it | ground truth 82.3 → 83.1 (drums 0.81 → 0.84); real songs 81.4 → 81.4; median note-start offset from the parts' attacks fell from 15–20 ms to 1–10 ms on every channel. The real-song rhythm sub-score fell on three songs because its beat tracker locked onto the cover's off-beats; that sub-measure is fragile |
| Version 2: chords and other per-beat analysis stay on their own beat when the song's first beat falls at 0 s (they were placed one beat early on 4 of the 22 test songs; the Python version had the same bug) | real songs 81.2 → 81.4; on the affected songs pulse-2 harmony fit rose sharply (0.56 → 0.94 on one), partly because the harmony-fit measure had the same misalignment |
| Version 2: bass notes start at the attack in the bass part when the note-finder reports them up to 200 ms late (synth and slid basses) | real songs 80.9 → 81.2, ground truth 82.2 → 82.3; on one song with an off-beat synth bass, bass notes on time went from 8 % to 40 % |
| Bass from Basic Pitch decoded as one low line + re-articulation at bass-stem onsets (was pYIN) | ground-truth bass note F1 0.75 → 0.91 |
| Tempo chosen among half/double/dotted candidates by on-beat vs off-beat onset strength | fixed half/double-time on slow songs |
| Chord Viterbi made less sticky (some songs were stuck on one chord), power-chord detection, triad-only arpeggios | ground-truth chords 0.85 → 0.90, harmony 0.60 → 0.89 |
| Vocal segmentation gates and split thresholds tuned on the real songs | vocal pitch agreement 0.755 → 0.775, coverage 0.87 → 0.89 |
| Pulse 2 picks the song's own accompaniment line or arpeggios per 4-bar section | pulse-2 harmony fit 0.74 → 0.78 |
| Overtone suppression and register filter for instrumental leads | fewer octave-and-a-fifth jumps |
| Drum stem gated when it is only bleed | no fake drums on orchestral/piano pieces |

Overall: ground-truth score 73.7 → 82.6 during tuning of version 1 (Python).

## 5. Diagnosing a cover

Scores say how good a cover is; `eval/diagnose.js` says which channel is at
fault. It works on any song, since it compares each chip channel with the
separated part it carries (pulse 1 with the vocals, pulse 2 with the
accompaniment, the triangle with the bass, noise with the drums), beat by beat:

| Column | What it shows |
|---|---|
| coverage | share of the beats where the part plays that the channel also plays |
| inTop3 | share of the channel's notes among the part's 3 strongest pitch classes on that beat |
| mainPitch | share of beats where the channel's main pitch class is the part's strongest |
| onTime / onTimeChance | share of note starts within 50 ms of an attack in the part, and the same with the notes moved 250 ms (what chance gives); only a clear gap between the two means something |
| offsetMs | median distance of note starts from the nearest attack (+ = late) |
| shortNotes, bigLeaps | lead notes under 120 ms, and steps larger than a fifth within a phrase |
| hitsPerSec, stemOnsetsPerSec, onsetF1 | the noise channel against the drum part |

```bash
node eval/diagnose.js song.mp3 [more songs or folders] --out /tmp/diag
node eval/run_eval.js real --data eval/data/real --diagnose   # the same table for a test set
```

How changes are made: run the report on both test sets, pick the weakest
measure across the whole set (not one song), try a change, and rerun the
scores and the report. A change stays only if the overall scores hold and the
measure it targets improves. Listening notes on covers are the final check.

Measures that were tried and dropped: matching lead note starts with onsets in
the vocal part scored about the same as chance, because sung syllables have no
clear attack, so it cannot tell good timing from bad. A whole-song comparison
of the sound itself would mostly measure that square waves do not sound like a
band; the harmonic-similarity score above compares notes instead, and serves
as the overall guard.

## Reproduce

```bash
npm ci
curl -LO https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2
node eval/synthsongs.js --sf2 GeneralUser-GS.sf2 --out eval/data/synthetic
node eval/fetch_real.js --out eval/data/real
node eval/run_eval.js synthetic --data eval/data/synthetic --out eval/out
node eval/run_eval.js real --data eval/data/real --out eval/out   # also writes the covers as MP3
```

The Demucs model (`htdemucs.onnx`) is not in the repository. Export it once
with `python tools/export_demucs_onnx.py` (needs PyTorch and `demucs`), or set
`CHIPTUNE_MODELS` to a folder that has it. Expect about 15 minutes for the
synthetic set and 35 for the real set on a 4-core CPU.
