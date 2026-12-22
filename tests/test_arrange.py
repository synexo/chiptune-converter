from chiptune.arrange import ArrangeOptions, Grid, arrange, octave_fit, quantize, skyline
from chiptune.ir import Analysis, Note


def _analysis(duration=8.0, bpm=120.0):
    beats = [i * 60.0 / bpm for i in range(int(duration * bpm / 60) + 2)]
    return Analysis(duration=duration, tempo=bpm, beats=beats, downbeats=beats[::4],
                    chords=[(0.0, 4.0, 0, "maj"), (4.0, 8.0, 7, "maj")])


def test_quantize_snaps_to_grid_and_is_monophonic():
    g = Grid(_analysis().beats, 4, 8.0)
    notes = [Note(0.02, 0.27, 60, 0.9), Note(0.24, 0.6, 64, 0.5), Note(0.26, 0.4, 67, 0.2)]
    q = quantize(notes, g)
    for n in q:
        assert abs(n.start / 0.125 - round(n.start / 0.125)) < 1e-6
    for a, b in zip(q, q[1:]):
        assert b.start >= a.end - 1e-9


def test_octave_fit_keeps_contour():
    notes = [Note(i, i + 1, p) for i, p in enumerate([40, 43, 47, 52])]
    out = octave_fit(notes, 60, 86, 72)
    diffs = [b.pitch - a.pitch for a, b in zip(out, out[1:])]
    assert diffs == [3, 4, 5]
    assert all(60 <= n.pitch <= 86 for n in out)


def test_skyline_picks_top_line():
    poly = [Note(0, 1, 48), Note(0, 1, 52), Note(0, 0.5, 72), Note(0.5, 1, 74)]
    top = skyline(poly)
    assert [n.pitch for n in top] == [72, 74]


def test_arrange_uses_all_four_channels():
    an = _analysis()
    lines = {
        "melody": [Note(i * 0.5, i * 0.5 + 0.4, 67 + (i % 3)) for i in range(12)],
        "bass": [Note(i * 1.0, i * 1.0 + 0.9, 36) for i in range(8)],
        "drums": [Note(i * 0.5, i * 0.5 + 0.05, 0, 0.9, drum="kick" if i % 2 == 0 else "snare") for i in range(16)],
    }
    arr = arrange(an, lines, ArrangeOptions())
    ch = arr.channels
    assert ch["pulse1"] and ch["triangle"] and ch["noise"] and ch["pulse2"]
    assert all(n.chord for n in ch["pulse2"] if n.instrument == "arp")
    assert all(60 <= n.pitch <= 86 for n in ch["pulse1"])
