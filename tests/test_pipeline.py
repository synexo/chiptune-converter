"""End-to-end test on a synthetic song (no Demucs needed: uses the HPSS fallback)."""

import numpy as np
import soundfile as sf

from chiptune.export.midi import to_midi
from chiptune.pipeline import ConvertOptions, convert
from chiptune.transcribe.basic_pitch_lite import transcribe


def _tone(freq, dur, sr=44100, harmonics=4):
    t = np.arange(int(dur * sr)) / sr
    y = sum(np.sin(2 * np.pi * freq * k * t) / k for k in range(1, harmonics + 1))
    env = np.minimum(1, np.minimum(t / 0.01, (dur - t) / 0.03))
    return y * env


def _song(path, sr=44100, bpm=120):
    beat = 60 / bpm
    melody = [72, 74, 76, 77, 79, 77, 76, 74] * 2
    bass = [48, 48, 43, 43] * 4
    n = int(len(melody) * beat * sr) + sr
    y = np.zeros(n)
    for i, m in enumerate(melody):
        s = int(i * beat * sr)
        seg = _tone(440 * 2 ** ((m - 69) / 12), beat * 0.9)
        y[s:s + seg.size] += 0.25 * seg
    for i, m in enumerate(bass):
        s = int(i * beat * sr)
        seg = _tone(440 * 2 ** ((m - 69) / 12), beat * 0.9, harmonics=2)
        y[s:s + seg.size] += 0.3 * seg
    rng = np.random.default_rng(0)
    for i in range(len(melody)):
        s = int(i * beat * sr)
        click = rng.standard_normal(2000) * np.exp(-np.arange(2000) / 300)
        y[s:s + 2000] += 0.3 * click
    sf.write(path, np.stack([y, y], 1) / np.abs(y).max() * 0.8, sr)
    return melody


def test_basic_pitch_lite_transcribes_a_melody():
    sr22 = 22050
    y = np.concatenate([_tone(440 * 2 ** ((m - 69) / 12), 0.5, sr=sr22) for m in (60, 64, 67, 72)])
    notes, out = transcribe(y.astype(np.float32))
    pitches = sorted({p for _, _, p, _ in notes})
    for m in (60, 64, 67, 72):
        assert m in pitches


def test_convert_end_to_end(tmp_path):
    src = tmp_path / "song.wav"
    melody = _song(str(src))
    res = convert(str(src), ConvertOptions(separation="hpss", cache=False))
    ch = res.arrangement.channels
    assert res.audio.ndim == 2 and res.audio.shape[1] == 2
    assert np.abs(res.audio).max() <= 1.0
    assert 100 <= res.arrangement.analysis.tempo <= 140
    assert len(ch["pulse1"]) >= 8
    lead_pcs = {int(round(n.pitch)) % 12 for n in ch["pulse1"]}
    assert len(lead_pcs & {m % 12 for m in melody}) >= 4
    pm = to_midi(res.arrangement)
    assert len(pm.instruments) == 4
