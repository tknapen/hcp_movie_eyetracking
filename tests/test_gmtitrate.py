"""Offline-target titration helpers (src/hcpet/gmtitrate.py). Synthetic only."""

import numpy as np
import pytest

from hcpet.gmcompare import spearman_brown
from hcpet.gmtitrate import (
    disattenuate,
    jackknife_se,
    match_threshold,
    n_to_match,
    percentile_rank,
)


def test_n_to_match_inverts_spearman_brown():
    n = n_to_match(0.3, 0.45, 20)
    assert spearman_brown(0.3, n) == pytest.approx(spearman_brown(0.45, 20))
    assert n_to_match(0.45, 0.45, 20) == pytest.approx(20)
    assert np.isnan(n_to_match(0.0, 0.45, 20))
    assert np.isnan(n_to_match(0.3, 1.0, 20))


def test_jackknife_se_of_a_mean_is_the_standard_error():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    loo = np.array([np.delete(x, i).mean() for i in range(x.size)])
    assert jackknife_se(loo) == pytest.approx(x.std(ddof=1) / np.sqrt(x.size))
    assert np.isnan(jackknife_se(np.array([1.0])))


def test_disattenuate_divides_by_the_root_reliability():
    assert disattenuate(np.array([0.6]), 0.81)[0] == pytest.approx(0.6 / 0.9)
    assert np.isnan(disattenuate(np.array([0.6]), 0.0)).all()


def test_match_threshold_takes_the_loosest_crossing_and_ignores_one_blip():
    thr = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    val = np.array([0.30, 0.50, 0.32, 0.40, 0.44, 0.47])  # 0.50 is a one-point blip
    assert match_threshold(thr, val, 0.42, smooth=1) == 0.4
    assert match_threshold(thr, val, 0.42, smooth=3) == 0.7  # smoothed: .40 .37 .41 .39 .44 .46
    assert np.isnan(match_threshold(thr, val, 0.9))


def test_percentile_rank_orders_ties_and_nan():
    x = np.array([3.0, 1.0, np.nan, 2.0, 2.0])
    r = percentile_rank(x)
    assert r[0] == 1.0
    assert r[1] == 0.25
    assert r[3] == r[4] == pytest.approx(0.625)
    assert np.isnan(r[2])
    assert percentile_rank(x, higher_is_better=False)[1] == 1.0
