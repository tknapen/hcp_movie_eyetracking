import numpy as np
import pytest

from hcpet import gmregime as g


def test_pool_folds_averages_subjects_seen_in_two_folds():
    out = g.pool_folds([{"a": 0.5, "b": 0.7}, {"b": 0.9, "c": float("nan")}])
    assert out == {"a": 0.5, "b": pytest.approx(0.8)}


def test_noise_floor_is_the_sd_of_paired_seed_differences():
    a = {"s1": 0.70, "s2": 0.60, "s3": 0.80, "s4": 0.50}
    b = {"s1": 0.68, "s2": 0.63, "s3": 0.80, "s4": 0.49, "x": 0.1}
    nf = g.noise_floor(a, b)
    d = np.array([0.02, -0.03, 0.0, 0.01])
    assert nf["n"] == 4
    assert nf["sd"] == pytest.approx(np.std(d, ddof=1))
    assert nf["se"] == pytest.approx(np.std(d, ddof=1) / 2)
    with pytest.raises(ValueError):
        g.noise_floor({"a": 1.0}, {"a": 1.0})


def _noise(se):
    return {"sd": se * 5, "se": se, "n": 25}


def test_adopt_needs_a_gain_beyond_noise_floor_and_a_majority():
    ref = {f"s{i}": 0.6 for i in range(10)}
    clear = {k: v + 0.02 for k, v in ref.items()}
    v = g.adopt(clear, ref, _noise(0.004))
    assert v["adopt"]
    assert v["threshold"] == pytest.approx(0.008)
    assert v["better"] == 10
    assert not g.adopt(clear, ref, _noise(0.011))["adopt"]  # inside 2 SE
    tiny = {k: v + 0.004 for k, v in ref.items()}
    assert not g.adopt(tiny, ref, _noise(0.0001))["adopt"]  # under the +0.005 floor
    lopsided = dict(ref) | {"s0": 0.9, "s1": 0.9}  # big mean, but 2 of 10 better
    assert not g.adopt(lopsided, ref, _noise(0.001))["adopt"]
    assert not g.adopt({}, ref, _noise(0.001))["adopt"]


def test_pick_length_takes_the_shortest_within_one_se_of_the_best():
    base = {f"s{i}": 0.6 for i in range(5)}
    by = {
        1.0: base,
        2.0: {k: v + 0.010 for k, v in base.items()},
        4.0: {k: v + 0.012 for k, v in base.items()},
    }
    assert g.pick_length(by, _noise(0.005)) == 2.0
    assert g.pick_length(by, _noise(0.02)) == 1.0
    assert g.pick_length(by, _noise(0.001)) == 4.0


def test_peak_from_range_reads_the_smoothed_minimum():
    lr = np.geomspace(1e-6, 1e-3, 3000)
    loss = 3 - 0.5 * np.log10(lr / 1e-6) / 2 + np.where(lr > 2e-4, 50 * (lr - 2e-4) / 1e-4, 0)
    l_star, p_hi = g.peak_from_range(lr, loss)
    assert 1e-4 < l_star <= 2.5e-4
    assert p_hi == pytest.approx(g.P_HI_BOUNDS[0])  # L*/10 < 1.2e-4 is clipped up
    l2, p2 = g.peak_from_range(lr, 3 - np.log10(lr))  # never turns: the last lr
    assert l2 == pytest.approx(1e-3)
    assert p2 == pytest.approx(max(g.P_HI_BOUNDS[0], 1e-4))
