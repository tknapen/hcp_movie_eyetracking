"""Per-run drift / jitter / validity metrics (src/hcpet/gazequality.py). Synthetic only."""

import numpy as np
import pytest

from hcpet.gazequality import (
    residual_drift,
    rest_blocks,
    rest_drift,
    rolling_nanmedian,
    valid_trend,
)


def test_rest_blocks_finds_contiguous_spans():
    seg = ["rest", "rest", "clip_0", "clip_0", "rest", "clip_1", "rest", "rest", "rest"]
    assert rest_blocks(seg) == [(0, 2), (4, 5), (6, 9)]
    assert rest_blocks(["clip_0"] * 3) == []


def test_rest_drift_recovers_a_linear_drift_of_the_fixation_position():
    n = 1200
    path = np.zeros((n, 2))
    path[:, 0] = 0.5 * np.arange(n) / 600.0  # 0.5 dva per 10 min in x
    blocks = [(0, 20), (300, 320), (600, 620), (900, 920), (1180, 1200)]
    path[310:315] = np.nan  # a block with gaps still counts (15 - 5 = 10 >= 5 left)
    d = rest_drift(path, blocks, skip=3)
    assert d["n_blocks"] == 5
    assert d["slope_x"] == pytest.approx(0.5, rel=1e-2)  # the gappy block shifts its median
    assert d["slope_y"] == pytest.approx(0.0, abs=1e-12)
    assert d["range_x"] == pytest.approx(d["block_xy"][-1, 0] - d["block_xy"][0, 0])
    assert d["first_last_x"] > 0
    few = rest_drift(path, [(0, 6)], skip=3)  # 3 TRs left < min_valid
    assert few["n_blocks"] == 0
    assert np.isnan(few["slope_x"])
    assert np.isnan(few["range_x"])


def test_rolling_nanmedian_ignores_nan_and_needs_coverage():
    x = np.arange(11, dtype=float)
    x[5] = np.nan
    r = rolling_nanmedian(x, 3)
    assert r[1] == 1.0
    assert r[5] == 5.0  # median of 4 and 6
    assert np.isnan(rolling_nanmedian(np.full(5, np.nan), 3)).all()


def test_residual_drift_separates_slow_drift_from_fast_jitter():
    rng = np.random.default_rng(0)
    n = 900
    ref = rng.normal(size=(n, 2))
    own = ref.copy()
    own[:, 0] += np.linspace(0, 1.5, n)  # 1.5 dva over 15 min in x
    own[:, 1] += 0.2 * rng.normal(size=n)  # jitter in y only
    m = np.ones(n, bool)
    d = residual_drift(own, ref, m)
    assert d["drift_slope_x"] == pytest.approx(1.0, rel=0.01)  # per 10 min
    assert d["drift_range_x"] > 1.0
    assert abs(d["drift_slope_y"]) < 0.1
    assert d["jitter_y"] > 10 * d["jitter_x"]
    assert np.isnan(residual_drift(own, ref, np.zeros(n, bool))["jitter_x"])


def test_valid_trend_detects_decay():
    v = np.linspace(1.0, 0.5, 1200)
    t = valid_trend(v)
    assert t["valid_slope"] == pytest.approx(-0.25, rel=1e-3)
    assert t["valid_first_quarter"] > t["valid_last_quarter"]
