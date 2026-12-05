"""Stage C offline helpers — synthetic only (src/hcpet/offline.py)."""

import numpy as np
import polars as pl
import pytest

from hcpet.errors import HcpetError, InsufficientDataError
from hcpet.eyelink import clean_run_samples
from hcpet.offline import (
    alignment_lag_test,
    build_normative,
    load_offline_samples,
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


def _offline_asc(tmp_path):
    """A binocular 1 kHz offline-rig file: 0.5 s before the movie onset, 3 s of movie.

    Left eye fixates the screen centre (960, 540) px; the right eye sits 100 px to its
    right. A left-eye blink 1700..1799 ms (EBLINK L) and a right-eye blink elsewhere.
    """
    lines = [
        "** CONVERTED FROM offline.edf",
        "** DATE: Wed Jun 12 10:00:00 2025",
        "** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED",
        "** VERSION: EYELINK II 1",
        "** SOURCE: EYELINK CL",
        "** EYELINK II CL v6.12 Feb  1 2018",
        "**",
        "MSG\t1000 DISPLAY_COORDS 0 0 1920 1080",
        "MSG\t1000 RECCFG CR 1000 1 1 LR",
        "MSG\t1000 ELCLCFG TOWER",
        "MSG\t1000 GAZE_COORDS 0.00 0.00 1919.00 1079.00",
        "START\t1000 \tLEFT\tRIGHT\tSAMPLES\tEVENTS",
        "PRESCALER\t1",
        "VPRESCALER\t1",
        "PUPIL\tAREA",
        "EVENTS\tGAZE\tLEFT\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t1",
        "SAMPLES\tGAZE\tLEFT\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t1",
    ]
    for t in range(1000, 4500):
        if t == 1500:
            lines.append(f"MSG\t{t} start_type-stim_trial-0_phase-1")
        if t == 1700:
            lines.append("SBLINK L 1700")
        if t == 3000:
            lines.append("SBLINK R 3000")
        left = "   .\t   .\t    0.0" if 1700 <= t < 1800 else "  960.0\t  540.0\t 5000.0"
        right = "   .\t   .\t    0.0" if 3000 <= t < 3050 else " 1060.0\t  540.0\t 4800.0"
        lines.append(f"{t}\t{left}\t{right}\t.....")
        if t == 1799:
            lines.append("EBLINK L 1700\t1799\t100")
        if t == 3049:
            lines.append("EBLINK R 3000\t3049\t50")
    lines.append("END\t4500 \tSAMPLES\tEVENTS\tRES\t 38.0\t 38.0")
    p = tmp_path / "sub-001_run-0_task-movie.asc"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_load_offline_samples_puts_the_run_on_the_movie_tr_grid(tmp_path):
    s = load_offline_samples(_offline_asc(tmp_path), n_tr=3)
    assert s.trialid.tolist() == [1, 2, 3]
    assert s.onset_ms.tolist() == [1500.0, 2500.0, 3500.0]
    assert s.time_ms[0] == 1000.0  # the pre-movie samples are kept for the dead zone
    assert (s.geometry.width_px, s.geometry.height_px) == (1920, 1080)
    assert s.blink_intervals == [(1700, 1799)]  # the left eye's blink only
    assert np.nanmedian(s.x_px) == 960.0
    assert np.nanmedian(s.pupil) == 5000.0


def test_load_offline_samples_right_eye_and_the_conservative_clean(tmp_path):
    asc = _offline_asc(tmp_path)
    r = load_offline_samples(asc, n_tr=3, eye="right")
    assert np.nanmedian(r.x_px) == 1060.0
    assert np.nanmedian(r.pupil) == 4800.0
    assert r.blink_intervals == [(3000, 3049)]
    run = clean_run_samples(load_offline_samples(asc, n_tr=3), n_tr=3)
    t = run.per_tr
    # TR0 = 1500..2499 ms: the left blink 1700..1799 +- 150 ms removes 400 samples
    assert t["valid_fraction"].to_list() == pytest.approx([0.6, 1.0, 1.0])
    assert t["gaze_x_dva"].to_list() == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert run.qa["usable"] is True
    assert run.qa["tr_grid"] == "markers"
    with pytest.raises(HcpetError):
        load_offline_samples(asc, n_tr=3, eye="cyclopean")
