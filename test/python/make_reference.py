"""Reference values from librosa/SciPy for the JavaScript port's tests.

    node test/fixtures/write_signals.js /tmp/sig
    python -I test/python/make_reference.py /tmp/sig test/fixtures/reference.json
"""
import json
import sys

import librosa
import numpy as np
import scipy.signal

sig_dir, out_path = sys.argv[1], sys.argv[2]
band = np.fromfile(f"{sig_dir}/band.f32", dtype=np.float32)
voice = np.fromfile(f"{sig_dir}/voice.f32", dtype=np.float32)
SR = 22050
ref = {}


def L(x, nd=6):
    return np.round(np.asarray(x, dtype=np.float64), nd).tolist()


S = np.abs(librosa.stft(band, n_fft=2048, hop_length=512))
ref["stft_mag_frames"] = {"frames": [0, 1, 100, S.shape[1] - 1], "values": [L(S[:, i]) for i in (0, 1, 100, S.shape[1] - 1)],
                          "n_frames": S.shape[1]}
env = librosa.onset.onset_strength(y=band, sr=SR, hop_length=512)
ref["onset_strength"] = L(env)
ref["onset_strength_low"] = L(librosa.onset.onset_strength(y=band, sr=SR, hop_length=512, fmax=200, n_mels=32))
ref["onset_detect"] = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=512, delta=0.1).tolist()
env256 = librosa.onset.onset_strength(y=voice, sr=SR, hop_length=256)
ref["onset_detect_voice"] = librosa.onset.onset_detect(onset_envelope=env256, sr=SR, hop_length=256, delta=0.12, wait=3).tolist()
Sv = np.abs(librosa.stft(voice, n_fft=2048, hop_length=256))
fr = librosa.fft_frequencies(sr=SR, n_fft=2048)
sel = fr <= 300
envb = librosa.onset.onset_strength(S=librosa.amplitude_to_db(Sv[sel], ref=np.max), sr=SR, hop_length=256)
ref["band_onset_env"] = L(envb)
tg = librosa.feature.tempo(onset_envelope=env, sr=SR, hop_length=512, aggregate=None, start_bpm=110, std_bpm=1.0)
ref["tempo_per_frame"] = L(tg)
for bpm in (117.0, 90.0):
    _, b = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=512, bpm=bpm, tightness=300, trim=False)
    ref[f"beats_{int(bpm)}_notrim"] = b.tolist()
    _, b = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=512, bpm=bpm, tightness=300)
    ref[f"beats_{int(bpm)}_trim"] = b.tolist()
ref["rms_voice"] = L(librosa.feature.rms(y=voice, frame_length=2048, hop_length=256, center=True)[0])
ref["resample_band_44_to_22"] = None
x44 = scipy.signal.resample_poly(band.astype(np.float64), 2, 1)
ref["resample_poly_up2_head"] = L(x44[:2000])
ref["resample_poly_down2"] = L(scipy.signal.resample_poly(band[:20000].astype(np.float64), 1, 2)[::7])
ref["find_peaks"] = scipy.signal.find_peaks(env, height=0.5, distance=3)[0].tolist()

with open(out_path, "w") as fh:
    json.dump(ref, fh)
print("wrote", out_path, len(json.dumps(ref)) // 1024, "KB")
