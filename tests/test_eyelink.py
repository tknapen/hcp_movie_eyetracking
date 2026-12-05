"""Stage A pure helpers — synthetic only (src/hcpet/eyelink.py)."""

import numpy as np
import polars as pl
import pytest

from hcpet.config import ConservativeParams, QaThresholds, load_qa_config
from hcpet.eyelink import (
    UsabilityTier,
    _blink_intervals,
    clean_conservative_run,
    clean_run_samples,
    compute_qa,
    hcp_geometry,
    load_run_samples,
    parse_and_align,
    to_tr_grid,
)


def test_hcp_geometry_default_is_angular_48_px_per_deg():
    geom = hcp_geometry()
    assert abs(geom.px_per_deg_at_center() - 48.0) < 1e-9


def test_hcp_geometry_resolution_override_rescales():
    """A per-file DISPLAY_COORDS override keeps the 16 deg height (deg/px rescales)."""
    geom = hcp_geometry(header_width_px=1280, header_height_px=1024)
    assert geom.height_px == 1024
    assert abs(geom.px_per_deg_at_center() - 1024 / 16.0) < 1e-9


def test_blink_intervals_extracts_pairs():
    events = pl.DataFrame(
        {
            "name": ["fixation_eyelink", "blink_eyelink", "saccade_eyelink", "blink_eyelink"],
            "onset": [10, 100, 200, 500],
            "offset": [90, 150, 230, 560],
        }
    )
    assert _blink_intervals(events) == [(100, 150), (500, 560)]
    assert _blink_intervals(pl.DataFrame()) == []


def test_to_tr_grid_aggregates_per_tr_over_valid_samples():
    # 3 TRs x 1000 samples; tr 1 fully invalid, others valid with known medians
    rows = []
    for tr in range(3):
        for _ in range(1000):
            valid = tr != 1
            rows.append(
                {
                    "tr": tr,
                    "gaze_x_dva": float(tr),
                    "gaze_y_dva": -float(tr),
                    "valid": valid,
                    "is_blink": not valid,
                    "is_flicker": False,
                }
            )
    trace = pl.DataFrame(rows)
    grid = to_tr_grid(trace, n_tr=4)
    assert grid.height == 4
    assert grid["gaze_x_dva"][0] == 0.0
    assert grid["gaze_x_dva"][2] == 2.0
    assert grid["valid_fraction"][1] == 0.0  # all-invalid TR
    assert grid["valid_fraction"][3] == 0.0  # TR with no samples at all
    assert grid["gaze_x_dva"][1] is None  # no valid samples -> null gaze
    assert grid["gaze_x_dva"][3] is None  # no samples at all -> null gaze


# --- compute_qa: the 3-tier usability label ----------------------------------------

SR_QA = 100  # samples/TR (rate is irrelevant to compute_qa; keeps fixtures small)


def _segments(n_tr, n_rest):
    """First n_rest TRs = rest, the rest = clip_0 (content)."""
    seg = ["rest"] * n_rest + ["clip_0"] * (n_tr - n_rest)
    return pl.DataFrame(
        {
            "tr": list(range(n_tr)),
            "time_s": [float(i) for i in range(n_tr)],
            "segment": seg,
            "clip_index": [None if s == "rest" else 0 for s in seg],
        },
        schema_overrides={"tr": pl.Int64, "clip_index": pl.Int64},
    )


def _cleaned_trace(per_tr_x, per_tr_y, *, valid=True):
    n_tr = len(per_tr_x)
    tr = np.repeat(np.arange(n_tr), SR_QA)
    return pl.DataFrame(
        {
            "time_ms": np.arange(n_tr * SR_QA, dtype=float),
            "time_s": np.arange(n_tr * SR_QA, dtype=float) / SR_QA,
            "tr": tr,
            "gaze_x_dva": np.repeat(per_tr_x, SR_QA),
            "gaze_y_dva": np.repeat(per_tr_y, SR_QA),
            "is_blink": [False] * (n_tr * SR_QA),
            "is_flicker": [False] * (n_tr * SR_QA),
            "is_interpolated": [False] * (n_tr * SR_QA),
            "valid": [valid] * (n_tr * SR_QA),
        }
    )


def _normative(per_tr_x, per_tr_y):
    n_tr = len(per_tr_x)
    return pl.DataFrame({"tr": list(range(n_tr)), "gaze_x_dva": per_tr_x, "gaze_y_dva": per_tr_y})


def test_compute_qa_good_when_gates_pass_and_corr_high():
    n_tr = 40
    t = np.arange(n_tr)
    x = 3.0 * np.sin(t / 3.0)
    y = 3.0 * np.cos(t / 3.0)
    trace = _cleaned_trace(x, y)  # gaze == normative on every TR
    qa = compute_qa(trace, segments=_segments(n_tr, 10), normative=_normative(x, y))
    assert qa["tier"] == UsabilityTier.GOOD
    assert qa["valid_fraction"] == 1.0
    assert qa["on_screen_fraction"] == 1.0
    assert qa["corr_to_normative_x"] > 0.99
    assert qa["n_content_tr"] == 30  # rest TRs excluded


def test_compute_qa_unusable_when_uncorrelated():
    n_tr = 40
    t = np.arange(n_tr)
    norm_x, norm_y = 3.0 * np.sin(t / 3.0), 3.0 * np.cos(t / 3.0)
    rng = np.random.default_rng(0)
    trace = _cleaned_trace(rng.uniform(-3, 3, n_tr), rng.uniform(-3, 3, n_tr))
    qa = compute_qa(trace, segments=_segments(n_tr, 10), normative=_normative(norm_x, norm_y))
    assert qa["tier"] == UsabilityTier.UNUSABLE


def test_compute_qa_rest_garbage_does_not_sink_a_good_run():
    """REST TRs are excluded, so garbage there doesn't change the (content-only) label."""
    n_tr = 40
    t = np.arange(n_tr)
    x = 3.0 * np.sin(t / 3.0)
    y = 3.0 * np.cos(t / 3.0)
    x_trace, y_trace = x.copy(), y.copy()
    x_trace[:10] = 99.0  # off-screen garbage during rest only
    trace = _cleaned_trace(x_trace, y_trace)
    qa = compute_qa(trace, segments=_segments(n_tr, 10), normative=_normative(x, y))
    assert qa["tier"] == UsabilityTier.GOOD
    assert qa["on_screen_fraction"] == 1.0  # the off-screen rest samples are excluded


def test_compute_qa_clock_failure_blocks_good():
    n_tr = 40
    t = np.arange(n_tr)
    x, y = 3.0 * np.sin(t / 3.0), 3.0 * np.cos(t / 3.0)
    trace = _cleaned_trace(x, y)
    qa = compute_qa(trace, segments=_segments(n_tr, 10), normative=_normative(x, y), clock_ok=False)
    assert qa["tier"] != UsabilityTier.GOOD


def test_load_qa_config_matches_committed_yaml():
    qa = load_qa_config()
    assert isinstance(qa, QaThresholds)
    assert qa.valid_fraction_min == 0.70
    assert qa.corr_good_min == 0.50
    assert qa.corr_borderline_min == 0.30


def test_clean_conservative_run_on_synthetic_asc(synthetic_hcp_asc):
    """PI defaults (150 ms dead zone, > 50% valid): TR0 loses 110 ms to pre-TR0 loss + DMZ;
    TR1 loses its blink +-150 ms (60% kept); TR2 loses 301 samples around a 0/0 sample;
    TR3 has only 400 rows (40% -> NaN)."""
    run = clean_conservative_run(synthetic_hcp_asc, n_tr=4)
    t = run.per_tr
    assert t["tr"].dtype == pl.Int32
    assert t["valid_fraction"].to_list() == pytest.approx([0.89, 0.6, 0.699, 0.4])
    assert t["gaze_x_dva"].to_list()[0] == pytest.approx(1.0)
    assert t["gaze_y_dva"].to_list()[0] == pytest.approx(1.0)
    assert t["gaze_x_dva"].null_count() == 1
    assert t["gaze_x_dva_c"].to_list()[0] == pytest.approx(0.0)
    assert t["blink_fraction"].to_list() == pytest.approx([0.0, 0.1, 0.0, 0.0])
    assert t["missing_fraction"].to_list() == pytest.approx([0.0, 0.1, 0.001, 0.0])
    assert t["dmz_fraction"].to_list() == pytest.approx([0.11, 0.3, 0.3, 0.0])
    assert t["flicker_fraction"].to_list() == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert run.qa["sampling_rate_hz"] == 1000.0
    assert (run.qa["width_px"], run.qa["height_px"]) == (1024, 768)
    assert run.qa["n_markers"] == 4
    assert run.qa["clock_ok"] is True
    assert run.qa["usable"] is True
    assert run.qa["frac_tr_valid"] == pytest.approx(0.75)
    assert run.qa["removed_fraction_in_tr"] == pytest.approx(811 / 3400)
    assert run.qa["n_tr_flicker_dropped"] == 0
    assert np.isfinite(run.qa["offset_x_dva"])


def test_clean_conservative_run_with_a_250ms_dead_zone(synthetic_hcp_asc):
    """The same file at 250 ms: TR2 keeps 499/1000 samples, below the > 50% rule."""
    run = clean_conservative_run(synthetic_hcp_asc, n_tr=4, params=ConservativeParams(dmz_ms=250))
    t = run.per_tr
    assert t["valid_fraction"].to_list() == pytest.approx([0.79, 0.4, 0.499, 0.4])
    assert t["gaze_x_dva"].null_count() == 3
    assert run.qa["frac_tr_valid"] == pytest.approx(0.25)


def test_load_once_clean_many_matches_the_one_shot_wrapper(synthetic_hcp_asc):
    samples = load_run_samples(synthetic_hcp_asc)
    for p in (ConservativeParams(), ConservativeParams(dmz_ms=300, min_valid_fraction=0.75)):
        a = clean_run_samples(samples, n_tr=4, params=p)
        b = clean_conservative_run(synthetic_hcp_asc, n_tr=4, params=p)
        assert a.per_tr.equals(b.per_tr)
        assert repr(a.qa) == repr(b.qa)  # NaN-safe: dmz 300 + 75% leaves no TR here


def test_clean_conservative_run_flags_missing_markers(synthetic_hcp_asc):
    run = clean_conservative_run(
        synthetic_hcp_asc, n_tr=6, params=ConservativeParams(synthetic_tr_grid=False)
    )
    assert run.qa["n_markers"] == 4
    assert run.qa["markers_ok"] is False
    assert run.qa["tr_grid"] == "none"
    assert run.qa["usable"] is False
    assert run.per_tr["gaze_x_dva"].to_list()[4:] == [None, None]


def test_fitted_grid_past_the_recording_end_leaves_those_trs_empty(synthetic_hcp_asc):
    """Default: the 4 markers fit a grid, so the run is usable; TRs 4-5 hold no samples."""
    run = clean_conservative_run(synthetic_hcp_asc, n_tr=6)
    assert run.qa["tr_grid"] == "fitted"
    assert run.qa["grid_resid_ms"] < 0.2  # 3 TRs x the 0.058 ms clock offset
    assert run.qa["usable"] is True
    assert run.per_tr["gaze_x_dva"].to_list()[4:] == [None, None]


def _only_first_marker(src, tmp_path):
    lines = [
        ln for ln in src.read_text().splitlines() if "TRIALID" not in ln or ln.endswith("TRIALID 1")
    ]
    out = tmp_path / "one_marker_7T_MOV1_eyetrack.asc"
    out.write_text("\n".join(lines) + "\n")
    return out


def test_single_marker_run_on_a_fitted_grid_matches_the_full_marker_run(
    synthetic_hcp_asc, tmp_path
):
    """49 HCP runs carry only TRIALID 1: on the fitted grid (here at the fixture's exact
    1000 ms clock) they must clean exactly like the same run with every marker."""
    one = _only_first_marker(synthetic_hcp_asc, tmp_path)
    p = ConservativeParams(tr_clock_ms=1000.0)
    full = clean_conservative_run(synthetic_hcp_asc, n_tr=4, params=p)
    fitted = clean_conservative_run(one, n_tr=4, params=p)
    assert fitted.qa["n_markers"] == 1
    assert fitted.qa["tr_grid"] == "fitted"
    assert fitted.qa["usable"] is True
    assert fitted.per_tr.equals(full.per_tr)
    off = clean_conservative_run(one, n_tr=4, params=ConservativeParams(synthetic_tr_grid=False))
    assert off.qa["usable"] is False
    assert off.per_tr["gaze_x_dva"].null_count() == 3


def test_parse_and_align_fits_a_grid_to_a_single_marker(synthetic_hcp_asc, tmp_path):
    one = _only_first_marker(synthetic_hcp_asc, tmp_path)
    full = parse_and_align(synthetic_hcp_asc, n_tr_expected=4)
    assert full.tr_grid == "markers"
    unfit = parse_and_align(one, n_tr_expected=4)
    assert unfit.clock_ok is False
    assert unfit.samples["tr"].unique().to_list() == [0]
    fitted = parse_and_align(one, n_tr_expected=4, fit_grid=True, tr_clock_ms=1000.0)
    assert fitted.tr_grid == "fitted"
    assert fitted.clock_ok is True
    assert fitted.samples.select("time_ms", "tr").equals(full.samples.select("time_ms", "tr"))
