"""Stage C offline helpers — synthetic only (src/hcpet/offline.py)."""

import numpy as np
import polars as pl
import pytest

from hcpet.errors import InsufficientDataError
from hcpet.offline import (
    alignment_lag_test,
    build_normative,
    movie_for_run,
    stimulus_drivenness_ceiling,
    to_second_grid,
)


def test_movie_for_run_reads_movie_file(tmp_path):
    """run->movie is read from the events.tsv movie_file (not assumed from the index)."""
    events = tmp_path / "sub-001_run-1_task-movie_events.tsv"
    events.write_text(
        "trial_nr\tonset\tmovie_file\n"
        "0\t0.1\t\n"
        "0\t29.0\t/home/x/movs/Pre_20140821_version/7T_MOVIE2_HO1.mp4\n"
    )
    assert movie_for_run(events) == "7T_MOVIE2_HO1"


def test_movie_for_run_missing_returns_none(tmp_path):
    assert movie_for_run(tmp_path / "nope.tsv") is None


def _subject_grid(seed, n=120):
    """A synthetic per-subject 1 Hz grid: shared signal + idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    shared_x = 3.0 * np.sin(2 * np.pi * t / 40.0)
    shared_y = 2.0 * np.cos(2 * np.pi * t / 55.0)
    return pl.DataFrame(
        {
            "tr": list(range(n)),
            "time_s": [float(i) for i in range(n)],
            "gaze_x_dva": shared_x + rng.normal(scale=0.5, size=n),
            "gaze_y_dva": shared_y + rng.normal(scale=0.5, size=n),
            "valid_fraction": [1.0] * n,
        }
    )


def test_build_normative_recovers_shared_signal():
    traces = [_subject_grid(s) for s in range(8)]
    cbar = build_normative(traces, "7T_MOVIE1_CC1")
    assert cbar.height == 120
    assert {"gaze_x_dva", "gaze_y_dva", "dispersion_x", "n_subjects", "movie"}.issubset(
        cbar.columns
    )
    # the median should track the shared sinusoid closely
    t = np.arange(120)
    assert (
        np.corrcoef(cbar["gaze_x_dva"].to_numpy(), 3.0 * np.sin(2 * np.pi * t / 40.0))[0, 1] > 0.95
    )


def test_build_normative_needs_two():
    with pytest.raises(InsufficientDataError):
        build_normative([_subject_grid(0)], "m")


def test_ceiling_is_high_for_consistent_subjects():
    traces = [_subject_grid(s) for s in range(10)]
    ceiling = stimulus_drivenness_ceiling(traces)
    assert ceiling["ceiling_r_x"] > 0.8
    assert ceiling["ceiling_r_y"] > 0.8


def test_alignment_lag_zero_when_aligned():
    traces = [_subject_grid(s) for s in range(6)]
    cbar = build_normative(traces, "m")
    # a fresh subject (same shared signal) vs C-bar should peak at lag 0
    assert alignment_lag_test(_subject_grid(99), cbar) == 0


def test_alignment_lag_detects_known_shift():
    traces = [_subject_grid(s) for s in range(6)]
    cbar = build_normative(traces, "m")
    # delaying the A-side by 3 TRs (value at t now comes from t-3) makes it best match
    # C-bar at lag -3 in this convention (a[t] aligns with b[t-3]).
    shifted = _subject_grid(99).with_columns(pl.col("gaze_x_dva").shift(3))
    assert alignment_lag_test(shifted, cbar) == -3


def test_to_second_grid_bins_to_seconds():
    n_ms = 5000
    trace = pl.DataFrame(
        {
            "time_s": (np.arange(n_ms) / 1000.0).tolist(),
            "gaze_x_dva": [1.0] * n_ms,
            "gaze_y_dva": [-2.0] * n_ms,
            "valid": [True] * n_ms,
        }
    )
    grid = to_second_grid(trace, n_seconds=10)
    assert grid.height == 10
    assert grid["gaze_x_dva"][0] == 1.0
    assert grid["valid_fraction"][7] == 0.0  # no samples past second 5
