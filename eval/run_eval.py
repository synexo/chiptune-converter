"""Run the converter over the test sets and score the results.

    python eval/run_eval.py synthetic --data eval/data/synthetic --out eval/out
    python eval/run_eval.py real --data eval/data/real --out eval/out

Writes one JSON per song, a summary table (``summary_<set>.md``/``.json``) and
the rendered covers (MP3 when ffmpeg is available) so they can be listened to.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import metrics as M  # noqa: E402
from chiptune import audio as A  # noqa: E402
from chiptune.pipeline import ConvertOptions, convert  # noqa: E402

SYN_WEIGHTS = {"melody": 0.30, "bass": 0.15, "chords": 0.15, "harmony": 0.10, "drums": 0.15,
               "rhythm": 0.10, "key": 0.05}
REAL_WEIGHTS = {"harmonic_similarity": 0.30, "melody": 0.25, "bass": 0.15, "drums": 0.15,
                "rhythm": 0.05, "quality": 0.10}


def _trip(notes):
    return [(n.start, n.end, n.pitch) for n in notes]


def score_synthetic(res, gt):
    arr = res.arrangement
    an = arr.analysis
    dur = gt["duration"]
    ch = arr.channels
    ref_mel = [tuple(x[:3]) for x in gt["notes"]["melody"]]
    ref_bass = [tuple(x[:3]) for x in gt["notes"]["bass"]]
    s = {}
    mp, mr, mf = M.note_f1(ref_mel, _trip(ch["pulse1"]), onset_tol=0.1)
    s["melody_note_f1"] = mf
    s["melody_note_precision"], s["melody_note_recall"] = mp, mr
    s["melody_chroma_acc"] = M.chroma_accuracy(ref_mel, _trip(ch["pulse1"]), dur)
    _, _, bf = M.note_f1(ref_bass, _trip(ch["triangle"]), onset_tol=0.1)
    s["bass_note_f1"] = bf
    s["bass_chroma_acc"] = M.chroma_accuracy(ref_bass, _trip(ch["triangle"]), dur)
    s["chord_root_acc"], s["chord_majmin_acc"] = M.chord_scores([tuple(c) for c in gt["chords"]], an.chords, dur)
    s["harmony_consonance"] = M.harmony_consonance(
        [(n.start, n.end, n.pitch, n.chord) for n in ch["pulse2"]], [tuple(c) for c in gt["chords"]], ref_mel, dur)
    ref_hits = [(x[0], x[2]) for x in gt["notes"]["drums"]]
    est_hits = [(n.start, n.drum) for n in ch["noise"]]
    if ref_hits:
        d = M.drum_scores(ref_hits, est_hits)
        s.update({f"drums_{k}_f1": v for k, v in d.items()})
    s["tempo"] = M.tempo_score(gt["tempo"], an.tempo)
    s["beat_f"] = M.beat_f(gt["beats"], an.beats)
    s["key"] = M.key_score(tuple(gt["key"]), (an.key_tonic, an.key_mode))
    s["est_tempo"], s["est_key"] = an.tempo, [an.key_tonic, an.key_mode]
    q = M.quality_checks(res.audio, ch, dur, arr.meta["grid_step"])
    s["quality"] = q

    parts = {
        "melody": 0.5 * s["melody_note_f1"] + 0.5 * s["melody_chroma_acc"],
        "bass": 0.5 * s["bass_note_f1"] + 0.5 * s["bass_chroma_acc"],
        "chords": 0.5 * s["chord_root_acc"] + 0.5 * s["chord_majmin_acc"],
        "harmony": s["harmony_consonance"],
        "drums": (0.6 * s.get("drums_any_f1", 0) + 0.4 * np.mean([s.get(f"drums_{k}_f1", s.get("drums_any_f1", 0))
                                                                for k in ("kick", "snare", "hat")])) if ref_hits else None,
        "rhythm": 0.5 * s["tempo"] + 0.5 * s["beat_f"],
        "key": s["key"],
    }
    s["parts"] = parts
    s["score"] = _weighted(parts, SYN_WEIGHTS)
    return s


def _weighted(parts, weights):
    tot = wsum = 0.0
    for k, w in weights.items():
        v = parts.get(k)
        if v is None:
            continue
        tot += w * float(v)
        wsum += w
    return 100.0 * tot / wsum if wsum else 0.0


def score_real(res):
    from chiptune import transcribe as T
    from chiptune.arrange import lowline, skyline

    arr = res.arrangement
    an = arr.analysis
    ch = arr.channels
    stems = res.stems
    dur = an.duration
    s = {}
    harm = stems["vocals"] + stems["bass"] + stems["other"]
    # Compare harmony using the pitched channels only (the noise channel would
    # just add a flat floor to every pitch class).
    import copy
    from chiptune.pipeline import synthesize
    pitched = copy.deepcopy(arr)
    pitched.channels["noise"] = []
    y_pitched = synthesize(pitched)
    sim, excess = M.chroma_similarity(harm.mean(axis=1), y_pitched[: harm.shape[0]].mean(axis=1), beats=an.beats)
    s["chroma_similarity"], s["chroma_excess"] = sim, excess
    import librosa as _lr
    from chiptune.analysis import _mono22, beat_sync_chroma
    full = beat_sync_chroma(_mono22(harm), np.asarray(an.beats), an.tuning)
    for chn in ("pulse1", "pulse2", "triangle"):
        s[f"fit_{chn}"] = M.fit_to_original(ch[chn], full, an.beats)

    vp = T.vocal_presence(stems["vocals"], res.mix)
    s["vocal_presence"] = vp
    if vp > 0.08:
        # (a) frame-level agreement with the sung pitch (pYIN on the vocal stem)
        from chiptune.transcribe import pitch as P
        y22 = T._22(stems["vocals"])
        times, midi, prob, rms_db = P.track(y22, 70.0, 1100.0)
        conf = (~np.isnan(midi)) & (prob > 0.5) & (rms_db > np.percentile(rms_db, 98) - 25)
        acc, cov = M.melody_f0_agreement(times, np.nan_to_num(midi - an.tuning), conf, ch["pulse1"], dur)
        s["melody_f0_acc"], s["melody_coverage"] = acc, cov
        # (b) note-level agreement with an independent transcription (Basic Pitch skyline)
        ref = skyline(T.polyphonic_notes(stems["vocals"], an, min_midi=40, max_midi=96, onset_thresh=0.45), 0.25)
        ref = [(n.start, n.end, n.pitch) for n in ref]
        s["melody_bp_chroma_acc"] = M.chroma_accuracy(ref, _trip(ch["pulse1"]), dur)
        s["melody_bp_note_f1"] = M.note_f1(ref, _trip(ch["pulse1"]), onset_tol=0.12)[2]
    if np.sqrt(np.mean(stems["bass"] ** 2)) > 2e-3:
        refb = lowline(T.polyphonic_notes(stems["bass"], an, min_midi=24, max_midi=64, onset_thresh=0.4))
        refb = [(n.start, n.end, n.pitch) for n in refb]
        s["bass_chroma_acc"] = M.chroma_accuracy(refb, _trip(ch["triangle"]), dur)
    drum_level = np.sqrt(np.mean(stems["drums"] ** 2)) / (np.sqrt(np.mean(res.mix ** 2)) + 1e-9)
    s["drum_level"] = float(drum_level)
    s["drum_onset_f1"] = (M.onset_agreement(stems["drums"], [n.start for n in ch["noise"]])
                          if drum_level > 0.12 else None)

    import librosa
    y22 = librosa.resample(res.audio.mean(axis=1), orig_sr=44100, target_sr=22050)
    _, b = librosa.beat.beat_track(y=y22, sr=22050, units="time", bpm=an.tempo)
    s["render_beat_f"] = M.beat_f(np.asarray(an.beats)[np.asarray(an.beats) >= 0], b)
    q = M.quality_checks(res.audio, ch, dur, arr.meta["grid_step"])
    s["quality"] = q
    qual = 1.0
    if q["clipped_fraction"] > 1e-4:
        qual -= 0.4
    if q.get("pulse1_short_frac", 0) > 0.5:
        qual -= 0.2
    if q.get("lead_big_leap_frac", 0) > 0.15:
        qual -= 0.2
    if q["coverage"] < 0.7:
        qual -= 0.3
    s["quality_score"] = max(0.0, qual)
    s["est_tempo"], s["est_key"] = an.tempo, [an.key_tonic, an.key_mode]
    parts = {
        # how much better the cover's chroma matches the original than any wrong
        # transposition of it would (0.35 or more = clearly the same harmony)
        "harmonic_similarity": float(np.clip(excess / 0.35, 0, 1)),
        "harmony_fit": float(np.mean([v for v in (s["fit_pulse2"], s["fit_triangle"]) if v is not None]))
        if (s["fit_pulse2"] is not None or s["fit_triangle"] is not None) else None,
        "melody": s.get("melody_f0_acc"),
        "bass": s.get("bass_chroma_acc"),
        "drums": s["drum_onset_f1"],
        "rhythm": s["render_beat_f"],
        "quality": s["quality_score"],
    }
    s["parts"] = parts
    s["score"] = _weighted(parts, REAL_WEIGHTS)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["synthetic", "real"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--separation", default="demucs")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.data, "*.wav")) + glob.glob(os.path.join(a.data, "*.mp3"))
                   + glob.glob(os.path.join(a.data, "*.ogg")) + glob.glob(os.path.join(a.data, "*.flac")))
    rows = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        res = convert(f, ConvertOptions(separation=a.separation))
        if a.set == "synthetic":
            with open(os.path.join(a.data, name + ".json")) as fh:
                gt = json.load(fh)
            s = score_synthetic(res, gt)
            s["genre"] = gt.get("genre")
        else:
            s = score_real(res)
            meta_path = os.path.join(a.data, name + ".json")
            if os.path.exists(meta_path):
                with open(meta_path) as fh:
                    s["genre"] = json.load(fh).get("genre")
        s["name"] = name
        s["seconds"] = time.time() - t0
        rows.append(s)
        with open(os.path.join(a.out, f"{a.set}_{name}.json"), "w") as fh:
            json.dump(s, fh, indent=1, default=float)
        if not a.no_audio:
            ext = ".mp3" if A.shutil.which("ffmpeg") else ".wav"
            A.save(os.path.join(a.out, f"{name}{a.tag}{ext}"), res.audio)
        print(f"{name:32s} {s.get('genre') or '':16s} score {s['score']:5.1f}  " +
              " ".join(f"{k}={v:.2f}" for k, v in s["parts"].items() if v is not None), flush=True)

    if rows:
        _summary(rows, a.set, a.out)


def _summary(rows, which, out):
    keys = list(rows[0]["parts"].keys())
    lines = [f"| song | genre | score | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 3)]
    for r in rows:
        vals = [r["parts"].get(k) for k in keys]
        lines.append(f"| {r['name']} | {r.get('genre') or ''} | {r['score']:.1f} | " +
                     " | ".join("–" if v is None else f"{v:.2f}" for v in vals) + " |")
    mean_score = float(np.mean([r["score"] for r in rows]))
    means = []
    for k in keys:
        v = [r["parts"][k] for r in rows if r["parts"].get(k) is not None]
        means.append(f"{np.mean(v):.2f}" if v else "–")
    lines.append(f"| **mean** | | **{mean_score:.1f}** | " + " | ".join(means) + " |")
    md = "\n".join(lines)
    with open(os.path.join(out, f"summary_{which}.md"), "w") as fh:
        fh.write(md + "\n")
    with open(os.path.join(out, f"summary_{which}.json"), "w") as fh:
        json.dump(rows, fh, indent=1, default=float)
    print(md)


if __name__ == "__main__":
    main()
