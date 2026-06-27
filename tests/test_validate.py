"""Cross-method comparison metrics (src/hcpet/validate.py)."""

import numpy as np
import polars as pl

from hcpet.validate import cross_method_metrics


def _grid(x, y):
    n = len(x)
    return pl.DataFrame({"tr": list(range(n)), "gaze_x_dva": list(x), "gaze_y_dva": list(y)})


def test_identical_traces_are_perfect():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = rng.normal(size=200)
    m = cross_method_metrics(_grid(x, y), _grid(x, y))
    assert m["r_x"] > 0.999
    assert m["r_y"] > 0.999
    assert m["median_euclidean_error_dva"] < 1e-9
    assert m["density_cc"] > 0.999
    assert m["n_tr"] == 200.0


def test_constant_offset_keeps_correlation_but_raises_error():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    y = rng.normal(size=300)
    m = cross_method_metrics(_grid(x, y), _grid(x + 2.0, y))
    assert m["r_x"] > 0.999  # correlation is offset-invariant
    assert abs(m["rmse_x"] - 2.0) < 1e-9  # but the error captures the 2 dva shift


def test_only_common_trs_compared_and_nans_dropped():
    a = _grid([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0])
    b = pl.DataFrame(
        {
            "tr": [1, 2, 3, 4],
            "gaze_x_dva": [1.0, 2.0, float("nan"), 9.0],
            "gaze_y_dva": [1.0, 2.0, 3.0, 9.0],
        }
    )
    m = cross_method_metrics(a, b)
    # joined TRs {1,2,3}; tr=3 dropped for NaN -> 2 jointly-valid
    assert m["n_tr"] == 2.0
    assert 0.0 <= m["coverage"] <= 1.0
