import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import search_space as ss, metrics as m

SR = 16000
def tone(f_fn, dur=1.5):
    t = np.arange(int(SR * dur)) / SR
    ph = 2 * np.pi * np.cumsum(f_fn(t)) / SR
    env = np.minimum(1, t * 20) * np.minimum(1, (dur - t) * 20)
    return (0.3 * (np.sin(ph) + 0.4 * np.sin(2 * ph)) * env).astype(np.float32)

def test_plan():
    p = ss.build_plan()
    assert p["n_combinations"] < p["n_combinations_raw"] and p["within_ceiling"]
    assert all(ss.is_valid(c) for c in ss.enumerate_combos(ss.SPACE))

def test_pitch_offset_recovered():
    f = lambda t: (220 + 110 * t / 1.5) * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t))
    ref = tone(f); gen = tone(lambda t: f(t) * 2 ** (25 / 1200))
    e = m.cents_error(ref, gen, SR)
    assert abs(e["median_abs_cents"] - 25) < 8, e
    assert e["glide_corr"] > 0.5, e

def test_bad_pitch_scores_lower():
    f = lambda t: 220 + 110 * t / 1.5 + 8 * np.sin(2 * np.pi * 5.5 * t)
    ref = tone(f)
    good = m.utterance_score(ref, tone(lambda t: f(t) * 2 ** (10 / 1200)), SR)
    bad = m.utterance_score(ref, tone(lambda t: f(t) * 2 ** (150 / 1200)), SR)
    assert good["pitch"] > bad["pitch"], (good, bad)

def test_worst_group():
    sc = lambda v: {"mean": v}
    r = m.worst_group_composite({"gospel_melisma": [sc(.9)], "blues_bend": [sc(.3)]})
    assert r["worst_group"] == "blues_bend" and abs(r["composite"] - (.7 * .3 + .3 * .6)) < 1e-9

def test_empty_group_ignored_and_all_empty_safe():
    sc = lambda v: {"mean": v}
    result = m.worst_group_composite({"empty": [], "usable": [sc(.25)]})
    assert result["worst_group"] == "usable" and result["composite"] == .25
    result = m.worst_group_composite({"empty": [], "nan": [sc(np.nan)]})
    assert result["worst_group"] is None and np.isnan(result["composite"])

def test_invalid_audio_shape_rejected():
    try:
        m.f0_cents(np.zeros((2, 100)), SR)
    except ValueError:
        pass
    else:
        raise AssertionError("multi-channel array must be rejected by mono metric")

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("librosa:", m.HAVE_LIBROSA)
