import numpy as np

from chiptune.ir import Note
from chiptune.synth import get_preset, render, sequence
from chiptune.synth.apu import CPU_HZ, FrameRegisters, pulse_timer, triangle_timer, midi_to_hz


def _dominant_hz(y, sr=44100):
    x = y[:, 0] if y.ndim == 2 else y
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, 1 / sr)
    return freqs[np.argmax(spec[freqs > 30]) + np.sum(freqs <= 30)]


def test_timers_match_hardware_formula():
    t = pulse_timer(440.0)
    assert abs(CPU_HZ / (16 * (t + 1)) - 440.0) < 1.0
    t = triangle_timer(110.0)
    assert abs(CPU_HZ / (32 * (t + 1)) - 110.0) < 0.5


def test_pulse_renders_requested_pitch():
    regs = FrameRegisters(60)
    regs.p1_period[:] = pulse_timer(midi_to_hz(69))
    regs.p1_vol[:] = 12
    y = render(regs)
    assert y.shape[1] == 2
    assert abs(_dominant_hz(y[2000:40000]) - 440.0) < 3.0


def test_triangle_renders_requested_pitch():
    regs = FrameRegisters(60)
    regs.tri_period[:] = triangle_timer(midi_to_hz(45))
    regs.tri_on[:] = 1
    y = render(regs)
    assert abs(_dominant_hz(y[2000:40000]) - 110.0) < 2.0


def test_silence_is_silent_and_output_is_bounded():
    y = render(FrameRegisters(30))
    assert np.abs(y).max() < 1e-3
    regs = FrameRegisters(30)
    regs.p1_vol[:] = regs.p2_vol[:] = regs.noise_vol[:] = 15
    regs.tri_on[:] = 1
    y = render(regs)
    assert np.abs(y).max() < 1.5


def test_sequence_monophonic_channels_and_drums():
    p = get_preset("nes")
    chans = {
        "pulse1": [Note(0.0, 0.5, 72), Note(0.5, 1.0, 76)],
        "pulse2": [Note(0.0, 1.0, 60, chord=(0, 4, 7), instrument="arp")],
        "triangle": [Note(0.0, 1.0, 36)],
        "noise": [Note(0.0, 0.3, 0, instrument="kick"), Note(0.5, 0.8, 0, instrument="snare")],
    }
    regs = sequence(chans, p["channels"], 1.2)
    assert regs.p1_vol[:25].max() > 0
    assert regs.noise_vol[:3].max() > 0
    # the arpeggio cycles through three different periods
    assert len(set(regs.p2_period[0:12].tolist())) == 3
    y = render(regs, pan=get_preset("nes-stereo")["pan"])
    assert y.shape[1] == 2 and np.isfinite(y).all()
