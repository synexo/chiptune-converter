# Evaluation

How chiptune-converter is tested, and the latest results (version 1.0.0,
Demucs `htdemucs`, CPU).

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

Averages over the 14 songs: melody note F1 0.64 and pitch-class accuracy 0.76,
bass note F1 0.91, chord root 0.92 and major/minor 0.89, harmony 0.89, drums any-hit
F1 0.93, tempo 0.93, key 0.71.

| song | genre | score | melody | bass | chords | harmony | drums | rhythm | key |
|---|---|---|---|---|---|---|---|---|---|
| synth_ballad | ballad | 86.2 | 0.58 | 0.94 | 0.99 | 0.99 | 0.99 | 0.99 | 1.00 |
| synth_blues | blues | 78.8 | 0.73 | 0.66 | 0.89 | 0.89 | 0.66 | 0.98 | 1.00 |
| synth_bossa | latin | 74.6 | 0.77 | 0.92 | 0.68 | 0.66 | 0.89 | 0.50 | 0.50 |
| synth_edm | electronic | 81.9 | 0.67 | 0.93 | 0.98 | 0.98 | 0.82 | 0.99 | 0.20 |
| synth_folk | folk/country | 88.4 | 0.75 | 0.92 | 0.90 | 0.90 | 0.99 | 0.99 | 1.00 |
| synth_funk | funk | 80.0 | 0.80 | 0.89 | 0.79 | 0.61 | 0.98 | 0.99 | 0.00 |
| synth_hiphop | hip-hop | 76.4 | 0.37 | 0.94 | 0.99 | 0.99 | 1.00 | 0.99 | 0.30 |
| synth_jazz | jazz | 80.8 | 0.65 | 0.94 | 0.71 | 0.76 | 0.94 | 0.99 | 1.00 |
| synth_metal | metal | 73.9 | 0.80 | 0.75 | 0.89 | 0.87 | 0.65 | 0.44 | 0.50 |
| synth_pop | pop | 94.3 | 0.85 | 0.98 | 0.99 | 0.99 | 0.96 | 0.99 | 1.00 |
| synth_pop_female | pop | 82.6 | 0.47 | 0.97 | 0.99 | 0.99 | 0.95 | 0.99 | 1.00 |
| synth_reggae | reggae | 83.2 | 0.74 | 0.95 | 0.92 | 0.95 | 0.84 | 0.58 | 1.00 |
| synth_rock | rock | 92.1 | 0.80 | 0.93 | 0.98 | 0.98 | 0.97 | 0.99 | 1.00 |
| synth_waltz | classical/waltz | 83.5 | 0.81 | 0.93 | 0.93 | 0.93 | – | 0.71 | 0.50 |
| **mean** | | **82.6** | 0.70 | 0.90 | 0.90 | 0.89 | 0.90 | 0.87 | 0.71 |

Notes: in these songs the "lead" is an instrument, not a voice, so it lands in
Demucs' *other* stem together with the accompaniment; that is the hardest case
for the melody (hip-hop's electric-piano lead and the choir lead in
`synth_pop_female` are the weakest). Odd metres and syncopated grooves
(waltz, bossa nova, the 150 BPM metal song) are where tempo detection still
picks a related but wrong tempo.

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

Averages: melody 0.82 with the lead playing during 96 % of clearly sung frames,
harmony fit 0.78 (pulse 2) and 0.95 (triangle), drums 0.87, no clipping
(highest peak 0.92), no channel overlaps. Songs with vocals average 83.6,
instrumentals 75.9.

| song | genre | score | harmonic_similarity | harmony_fit | melody | bass | drums | rhythm | quality |
|---|---|---|---|---|---|---|---|---|---|
| aisha_sal_diri_like_your_girls_do | r&b (vocal) | 77.9 | 0.70 | 0.86 | 0.70 | 0.73 | 0.95 | 0.90 | 1.00 |
| alan_sanderson_lost_and_found | singer-songwriter (vocal) | 70.7 | 0.51 | 0.92 | 0.81 | 0.40 | 0.95 | 0.99 | 1.00 |
| avenger_kills_law_abiding_citizen | metal | 68.3 | 0.46 | 0.93 | 0.98 | 0.32 | 0.79 | 0.68 | 1.00 |
| baked_goods_bringin_the_sauce | hip-hop | 88.1 | 0.80 | 0.90 | 0.89 | 0.86 | 0.95 | 0.98 | 1.00 |
| brahms_hungarian_dance_5 | classical (string orchestra) | 68.2 | 0.55 | 0.80 | – | 0.64 | – | 0.99 | 1.00 |
| christy_lamartine_tutto | jazz | 98.2 | 1.00 | 0.89 | – | 0.92 | 1.00 | 0.99 | 1.00 |
| come_taste_the_misery_dim_the_lights | alternative rock (vocal) | 91.0 | 1.00 | 0.99 | 0.76 | 0.85 | 0.96 | 0.97 | 1.00 |
| devon_elizabeth_outta_here | country/pop (vocal) | 86.9 | 0.91 | 0.86 | 0.72 | 0.80 | 0.98 | 0.97 | 1.00 |
| forget_the_whale_10_days | blues rock (vocal) | 87.1 | 1.00 | 0.93 | 0.77 | 0.87 | 0.69 | 0.93 | 1.00 |
| heiko_sunfyah_eines_tages | reggae (vocal) | 64.2 | 0.35 | 0.56 | 0.83 | – | – | 0.77 | 1.00 |
| josh_woodward_airplane_mode | indie rock (vocal) | 92.6 | 1.00 | 0.89 | 0.83 | 0.88 | 0.94 | 0.93 | 1.00 |
| josh_woodward_the_dreamers | pop (vocal) | 94.2 | 1.00 | 0.93 | 0.92 | 0.86 | 0.94 | 0.86 | 1.00 |
| karissa_hobbs_lets_go_fishin | folk (vocal) | 84.0 | 0.82 | 0.89 | 0.85 | 0.82 | 0.77 | 0.82 | 1.00 |
| kevin_macleod_sugar_plum_fairy | classical (orchestral) | 82.9 | 0.85 | 0.95 | 0.71 | – | – | 0.99 | 1.00 |
| kevin_macleod_vibe_ace | jazz/lounge | 74.4 | 0.64 | 0.78 | – | 0.67 | 0.82 | 0.85 | 1.00 |
| kimiko_ishizaka_goldberg_var1 | classical piano | 77.6 | 0.67 | 0.83 | – | – | – | 0.99 | 1.00 |
| king_gizzard_polygondwanaland | psychedelic rock (vocal) | 83.0 | 0.83 | 0.83 | 0.85 | 0.82 | 0.69 | 0.83 | 1.00 |
| kriss_distant_galaxy | electronic | 71.1 | 0.51 | 0.77 | – | 0.62 | 0.94 | 0.96 | 1.00 |
| mai_ya_amistad | latin (vocal) | 76.3 | 0.56 | 0.89 | 0.79 | 0.86 | 0.82 | 0.87 | 1.00 |
| prospect_of_idiots_lost_in_space | funk | 66.4 | 0.47 | 0.85 | – | 0.74 | 0.67 | 0.93 | 1.00 |
| seth_power_fire | soul (vocal) | 87.1 | 0.89 | 0.93 | 0.84 | 0.77 | 0.91 | 0.81 | 1.00 |
| vitne_lost_and_found | punk (vocal) | 87.0 | 0.88 | 0.88 | 0.95 | 0.67 | 0.94 | 0.55 | 1.00 |
| **mean** | | **80.8** | 0.74 | 0.87 | 0.82 | 0.74 | 0.87 | 0.89 | 1.00 |

### What moved the numbers

| Change | Effect |
|---|---|
| Bass from Basic Pitch decoded as one low line + re-articulation at bass-stem onsets (was pYIN) | ground-truth bass note F1 0.75 → 0.91 |
| Tempo chosen among half/double/dotted candidates by on-beat vs off-beat onset strength | fixed half/double-time on slow songs |
| Chord Viterbi made less sticky (some songs were stuck on one chord), power-chord detection, triad-only arpeggios | ground-truth chords 0.85 → 0.90, harmony 0.60 → 0.89 |
| Vocal segmentation gates and split thresholds tuned on the real songs | vocal pitch agreement 0.755 → 0.775, coverage 0.87 → 0.89 |
| Pulse 2 picks the song's own accompaniment line or arpeggios per 4-bar section | pulse-2 harmony fit 0.74 → 0.78 |
| Overtone suppression and register filter for instrumental leads | fewer octave-and-a-fifth jumps |
| Drum stem gated when it is only bleed | no fake drums on orchestral/piano pieces |

Overall: ground-truth score 73.7 → 82.6 during tuning.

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
synthetic set and 45 for the real set on a 4-core CPU.
