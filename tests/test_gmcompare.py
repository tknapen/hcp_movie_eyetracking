"""Comparing two group-median references (src/hcpet/gmcompare.py). Synthetic only."""

import numpy as np
import pytest

from hcpet.gmcompare import (
    best_lag,
    fit_single_subject_reliability,
    gain,
    spearman_brown,
    split_half_curve,
)


def test_spearman_brown_known_values():
    assert spearman_brown(0.5, 1).item() == pytest.approx(0.5)
    assert spearman_brown(0.5, 3).item() == pytest.approx(0.75)
    assert spearman_brown(0.0, 10).item() == 0.0
    assert spearman_brown(1.0, 10).item() == pytest.approx(1.0)


def test_fit_single_subject_reliability_recovers_rho1():
    n = np.array([1, 2, 4, 8])
    assert fit_single_subject_reliability(n, spearman_brown(0.3, n)) == pytest.approx(0.3, abs=1e-4)
    assert np.isnan(fit_single_subject_reliability(n, np.full(4, np.nan)))


def _stack(n_sub: int, noise: float, n_tr: int = 600, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(n_tr, 2))
    return signal[None] + noise * rng.normal(size=(n_sub, n_tr, 2))


def test_split_half_curve_rises_with_n_and_separates_noise_levels():
    mask = np.ones(600, bool)
    sizes = [1, 2, 4, 8]
    clean = split_half_curve(_stack(16, 1.0), sizes=sizes, mask=mask, n_draws=10)
    noisy = split_half_curve(_stack(16, 3.0), sizes=sizes, mask=mask, n_draws=10)
    assert np.all(np.diff(clean) > 0)
    assert np.all(clean > noisy)
    # per subject r = 1 / (1 + noise^2) for unit signal: 0.5 and 0.1
    assert fit_single_subject_reliability(np.array(sizes), clean) == pytest.approx(0.5, abs=0.06)
    assert fit_single_subject_reliability(np.array(sizes), noisy) == pytest.approx(0.1, abs=0.04)
    short = split_half_curve(_stack(5, 1.0), sizes=[2, 3], mask=mask, n_draws=3)
    assert np.isfinite(short[0])
    assert np.isnan(short[1])  # 2 x 3 > 5 subjects


def test_best_lag_finds_a_known_shift_and_its_sign():
    rng = np.random.default_rng(0)
    a = np.convolve(rng.normal(size=500), np.ones(3) / 3, mode="same")
    b = np.roll(a, 2)  # b shows at t + 2 what a shows at t
    lag, r = best_lag(a, b, np.ones(500, bool), max_lag=5)
    assert lag == 2
    assert r == pytest.approx(1.0, abs=0.02)
    assert best_lag(b, a, np.ones(500, bool), max_lag=5)[0] == -2
    assert best_lag(a, a, np.zeros(500, bool))[1] != best_lag(a, a, np.zeros(500, bool))[1]


def test_gain_is_the_regression_slope():
    x = np.linspace(-5, 5, 200)
    y = 0.8 * x + 0.3
    y[3] = np.nan
    assert gain(y, x, np.ones(200, bool)) == pytest.approx(0.8)
    assert np.isnan(gain(y, x, np.ones(200, bool), min_n=500))
