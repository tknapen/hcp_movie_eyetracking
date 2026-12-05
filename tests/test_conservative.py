"""Conservative cleaner + group median (src/hcpet/conservative.py). Synthetic only."""

import numpy as np
import polars as pl
import pytest

from hcpet.config import ConservativeParams
from hcpet.conservative import (
    binned_median,
    center_run,
    centre_path,
    classify_truth,
    clean_conservative,
    dmz,
    drop_flicker_trs,
    edge_mask_px,
    group_median_path,
    linear_detrend_finite,
    missing_mask,
    nominal_samples,
    pearson_finite,
    reindex_to_grid,
    replicate_label,
    sg_window_samples,
    spearman_finite,
    speed_mask,
    speed_sg,
    to_tr_grid_strict,
    tr_count,
    tr_grid,
    tr_windows,
)
from hcpet.eyelink import hcp_geometry

SR = 1000.0
GEOM = hcp_geometry(1024, 768)  # linear model, 48 px/deg, centre = (512, 384) px


def _raised_cosine(n: int, amp: float, onset: int, dur: int) -> np.ndarray:
    """Smooth saccade of ``amp`` deg starting at sample ``onset`` lasting ``dur`` samples."""
    pos = np.zeros(n)
    k = np.arange(n)
    ramp = (k - onset) / dur
    inside = (ramp >= 0) & (ramp <= 1)
    pos[inside] = amp * 0.5 * (1 - np.cos(np.pi * ramp[inside]))
    pos[k > onset + dur] = amp
    return pos


def _px(x_dva: np.ndarray, y_dva: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return GEOM.dva2pix(x_dva, y_dva)


def _fixation(n: int, x_dva: float = 1.0, y_dva: float = -1.0):
    xp, yp = _px(np.full(n, x_dva), np.full(n, y_dva))
    return np.arange(n, dtype=float), xp, yp, np.full(n, 900.0)


# --- sample level ------------------------------------------------------------------


def test_missing_mask_flags_nan_double_zero_and_bad_pupil():
    x = np.array([500.0, np.nan, 0.0, 0.0, 500.0, 500.0, 500.0])
    y = np.array([300.0, 300.0, 0.0, 300.0, 300.0, 300.0, 300.0])
    p = np.array([900.0, 900.0, 900.0, 900.0, 0.0, np.nan, -1.0])
    assert missing_mask(x, y, p).tolist() == [False, True, True, False, True, True, True]


def test_edge_mask_is_inclusive_at_zero_and_w_minus_one():
    x = np.array([0.0, 1.0, 1022.0, 1023.0, -5.0, 1500.0, 512.0, 512.0, 512.0, 512.0])
    y = np.array([384.0, 384.0, 384.0, 384.0, 384.0, 384.0, 0.0, 1.0, 766.0, 767.0])
    got = edge_mask_px(x, y, width_px=1024, height_px=768)
    assert got.tolist() == [True, False, False, True, True, True, True, False, False, True]


def test_edge_mask_exclusive_keeps_the_edge_pixel_and_ignores_nan():
    x = np.array([0.0, 1023.0, -0.5, np.nan])
    y = np.array([384.0, 384.0, 384.0, 384.0])
    got = edge_mask_px(x, y, width_px=1024, height_px=768, inclusive=False)
    assert got.tolist() == [False, False, True, False]


def test_reindex_to_grid_turns_absent_rows_into_nan():
    t = np.array([0.0, 1.0, 2.0, 5.0, 6.0])
    grid, cols = reindex_to_grid(t, {"x": np.arange(5.0)}, sampling_rate_hz=SR)
    assert grid.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert np.isnan(cols["x"][3:5]).all()
    assert cols["x"][[0, 1, 2, 5, 6]].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_reindex_to_grid_rejects_unsorted_time():
    with pytest.raises(ValueError, match="strictly increasing"):
        reindex_to_grid(np.array([0.0, 2.0, 1.0]), {"x": np.zeros(3)}, sampling_rate_hz=SR)


def test_sg_window_is_11_samples_at_1khz_and_5_at_500hz():
    assert sg_window_samples(1000.0, 11.0) == 11
    assert sg_window_samples(500.0, 11.0) == 5


def test_smooth_10deg_and_25deg_saccades_are_kept():
    """Peak ~520 deg/s (10 deg / 30 ms) and ~520 deg/s (25 deg / 75 ms): physiological."""
    n = 1000
    for amp, dur in ((10.0, 30), (25.0, 75)):
        x = _raised_cosine(n, amp, 400, dur) - amp / 2
        spd = speed_sg(x, np.zeros(n), sampling_rate_hz=SR)
        assert 400 < np.nanmax(spd) < 1000
        assert not speed_mask(spd, max_speed_deg_s=1000.0).any()


def test_instant_10deg_jump_exceeds_speed_limit():
    """A 1-ms 10 deg teleport (SG11 peak ~1360 deg/s) is not an eye movement."""
    x = np.zeros(1000)
    x[500:] = 10.0
    spd = speed_sg(x - 5.0, np.zeros(1000), sampling_rate_hz=SR)
    flagged = speed_mask(spd, max_speed_deg_s=1000.0)
    assert flagged[499] or flagged[500]
    assert not flagged[:480].any()
    assert not flagged[520:].any()


def test_single_sample_5deg_spike_is_below_the_sg_speed_limit():
    """Pinned limitation: SG11 attenuates a lone 1-sample spike to ~45*A deg/s, so spikes
    under ~22 deg are not speed-flagged. A 1-s TR median ignores one sample, so this does
    not reach the label."""
    x = np.zeros(1000)
    x[500] = 5.0
    spd = speed_sg(x, np.zeros(1000), sampling_rate_hz=SR)
    assert np.nanmax(spd) < 1000.0


def test_speed_is_nan_next_to_missing_and_never_flagged_there():
    x = np.zeros(200)
    x[100] = np.nan
    spd = speed_sg(x, np.zeros(200), sampling_rate_hz=SR)
    assert np.isnan(spd[95:106]).all()
    assert np.isfinite(spd[:95]).all()
    assert not speed_mask(spd, max_speed_deg_s=0.5).any()


@pytest.mark.parametrize("ms", [150.0, 250.0])
def test_dmz_dilates_symmetrically(ms):
    m = np.zeros(3000, dtype=bool)
    m[1500] = True
    out = dmz(m, sampling_rate_hz=SR, dmz_ms=ms)
    pad = int(ms)
    assert np.flatnonzero(out).tolist() == list(range(1500 - pad, 1500 + pad + 1))


# --- whole-recording clean (default: the PI's 150 ms dead zone) --------------------


def test_clean_blink_plus_dmz_and_no_interpolation():
    t, xp, yp, p = _fixation(4000)
    xp[2000:2100] = np.nan  # tracker loss inside the blink
    p[2000:2100] = 0.0
    tr = clean_conservative(
        t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[(2000.0, 2099.0)]
    )
    assert np.flatnonzero(tr.removed).tolist() == list(range(1850, 2250))
    assert np.isnan(tr.x_dva[1850:2250]).all()  # NaN stays NaN: nothing interpolated
    assert np.allclose(tr.x_dva[:1850], 1.0)
    assert np.allclose(tr.y_dva[2250:], -1.0)
    assert tr.blink[2000:2100].all()
    assert tr.missing[2000:2100].all()


def test_clean_dmz_follows_the_params():
    t, xp, yp, p = _fixation(4000)
    p[2000:2100] = 0.0
    tr = clean_conservative(
        t,
        xp,
        yp,
        p,
        sampling_rate_hz=SR,
        geometry=GEOM,
        blink_intervals=[],
        params=ConservativeParams(dmz_ms=250.0),
    )
    assert np.flatnonzero(tr.removed).tolist() == list(range(1750, 2350))


def test_clean_edge_samples_removed_with_dmz():
    t, xp, yp, p = _fixation(3000)
    xp[1500] = 1023.0  # on the right edge
    tr = clean_conservative(t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[])
    assert tr.edge[1500]
    assert np.flatnonzero(tr.removed).tolist() == list(range(1350, 1651))


def test_clean_jump_removed_with_dmz_but_smooth_saccade_kept():
    n = 4000
    x = _raised_cosine(n, 10.0, 800, 30) - 5.0  # real saccade at 0.8 s
    x[3000:3040] -= 8.0  # 40-ms 8 deg teleport artefact at 3.0 s (stays on screen)
    xp, yp = _px(x, np.zeros(n))
    t, p = np.arange(n, dtype=float), np.full(n, 900.0)
    tr = clean_conservative(t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[])
    assert not tr.removed[:2500].any()
    assert tr.speed[2995:3045].any()
    assert tr.removed[2850:3190].all()


def test_flicker_is_diagnostic_unless_masked_per_sample():
    n = 3000
    k = np.arange(n)
    y = np.where((k > 1000) & (k < 1300), 0.5 * np.sin(2 * np.pi * 50 * k / SR), 0.0)
    xp, yp = _px(np.zeros(n), y)
    t, p = k.astype(float), np.full(n, 900.0)
    out = {}
    for mode in ("diagnostic", "tr", "sample"):
        out[mode] = clean_conservative(
            t,
            xp,
            yp,
            p,
            sampling_rate_hz=SR,
            geometry=GEOM,
            blink_intervals=[],
            params=ConservativeParams(flicker_mode=mode),
        )
    assert out["diagnostic"].flicker.any()
    assert not out["diagnostic"].removed.any()
    assert not out["tr"].removed.any()  # "tr" acts per TR, later (clean_conservative_run)
    assert out["sample"].removed.any()


def test_absent_rows_are_missing_and_dilated():
    t, xp, yp, p = _fixation(3000)
    keep = np.ones(3000, dtype=bool)
    keep[1500:1510] = False  # the file has no rows here
    tr = clean_conservative(
        t[keep], xp[keep], yp[keep], p[keep], sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[]
    )
    assert tr.time_ms.size == 3000
    assert tr.missing[1500:1510].all()
    assert np.flatnonzero(tr.removed).tolist() == list(range(1350, 1660))


# --- TR level ------------------------------------------------------------------------


def test_tr_windows_cap_each_tr_at_one_second():
    t = np.arange(0.0, 5000.0)
    w = tr_windows(t, np.array([100.0, 1100.0, 3100.0]), tr_ms=1000.0)
    # TR1 marker is followed by a 2-s gap (dropped marker): capped at 1 s.
    # The last TR is capped at onset + 1 s rather than running to the end of the file.
    assert w.tolist() == [[100, 1100], [1100, 2100], [3100, 4100]]


def test_tr_grid_uses_the_markers_when_all_are_present():
    on = 5000.0 + 1000.0 * np.arange(4) + np.array([0.0, 17.0, -16.0, 0.0])
    g = tr_grid(np.arange(1, 5), on, n_tr=4)
    assert g.mode == "markers"
    assert g.onset_ms.tolist() == on.tolist()


def test_tr_grid_fits_from_a_single_marker():
    g = tr_grid(np.array([1]), np.array([5000.0]), n_tr=3, tr_clock_ms=1000.5)
    assert g.mode == "fitted"
    assert g.n_markers == 1
    assert g.onset_ms.tolist() == [5000.0, 6000.5, 7001.0]
    assert g.resid_max_ms == 0.0


def test_tr_grid_intercept_is_the_median_over_the_markers_present():
    # markers 1, 2, 4 of 5; marker 2 is a frame late (+17 ms)
    g = tr_grid(np.array([1, 2, 4]), np.array([0.0, 1017.0, 3000.0]), n_tr=5, tr_clock_ms=1000.0)
    assert g.mode == "fitted"
    assert g.onset_ms.tolist() == [0.0, 1000.0, 2000.0, 3000.0, 4000.0]
    assert g.resid_max_ms == 17.0


def test_tr_grid_rejects_markers_that_do_not_fit_and_can_be_switched_off():
    # marker 3 arrives 2 s late (a paused recording): no single grid fits
    bad = tr_grid(np.array([1, 2, 3]), np.array([0.0, 1000.0, 4000.0]), n_tr=5, tr_clock_ms=1000.0)
    assert bad.mode == "none"
    assert bad.resid_max_ms == 2000.0
    assert np.isnan(bad.onset_ms[3:]).all()
    off = tr_grid(np.array([1]), np.array([0.0]), n_tr=3, fit=False)
    assert off.mode == "none"
    assert off.onset_ms[0] == 0.0
    assert np.isnan(off.onset_ms[1:]).all()
    none = tr_grid(np.array([7]), np.array([0.0]), n_tr=3)
    assert none.mode == "none"
    assert none.n_markers == 0


@pytest.mark.parametrize(("n_valid", "kept"), [(499, False), (500, False), (501, True)])
def test_to_tr_grid_strict_needs_more_than_50_percent(n_valid, kept):
    """PI, 2026-12-04: only TRs with OVER 50% signal enter; exactly half is not enough."""
    x = np.full(1000, np.nan)
    x[:n_valid] = 2.0
    path, vf = to_tr_grid_strict(x, x.copy(), np.array([[0, 1000]]), nominal=1000)
    assert np.isfinite(path[0]).all() == kept
    assert vf[0] == pytest.approx(n_valid / 1000)
    if kept:
        assert path[0].tolist() == [2.0, 2.0]


def test_to_tr_grid_strict_counts_absent_rows_against_nominal():
    """400 rows present and all valid is still only 40% of a 1-s TR at 1 kHz."""
    t = np.arange(400.0)
    w = tr_windows(t, np.array([0.0]), tr_ms=1000.0)
    path, vf = to_tr_grid_strict(np.ones(400), np.ones(400), w, nominal=1000)
    assert np.isnan(path[0]).all()
    assert vf[0] == pytest.approx(0.4)


def test_to_tr_grid_strict_uses_the_median_of_valid_samples():
    x = np.concatenate([np.full(600, 1.0), np.full(300, 5.0), np.full(100, np.nan)])
    path, _ = to_tr_grid_strict(x, -x, np.array([[0, 1000]]), nominal=1000)
    assert path[0].tolist() == [1.0, -1.0]


def test_500hz_gives_the_same_tr_path_as_1khz():
    """Rate-agnostic: identical gaze sampled at 500 Hz and 1 kHz -> same TR values."""
    n_ms = 5000
    t1 = np.arange(n_ms, dtype=float)
    x1 = np.sin(2 * np.pi * t1 / 2000.0)
    p1 = np.full(n_ms, 900.0)
    p1[2000:2050] = 0.0  # 50-ms loss
    out = {}
    for sr, step in ((1000.0, 1), (500.0, 2)):
        t = t1[::step]
        xp, yp = _px(x1[::step], np.zeros(t.size))
        tr = clean_conservative(
            t, xp, yp, p1[::step], sampling_rate_hz=sr, geometry=GEOM, blink_intervals=[]
        )
        w = tr_windows(tr.time_ms, np.arange(0.0, 5000.0, 1000.0), tr_ms=1000.0)
        out[sr], _ = to_tr_grid_strict(tr.x_dva, tr.y_dva, w, nominal=nominal_samples(sr))
    assert np.array_equal(np.isnan(out[1000.0]), np.isnan(out[500.0]))
    ok = np.isfinite(out[1000.0])
    assert np.allclose(out[1000.0][ok], out[500.0][ok], atol=0.01)


def test_dmz_reaches_across_tr0_from_pre_tr0_loss():
    """Loss in the ~94 s before TRIALID 1 must still remove the start of TR 0."""
    t, xp, yp, p = _fixation(3000)
    p[900:1000] = 0.0  # loss just before the first marker at t = 1000 ms
    tr = clean_conservative(t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[])
    w = tr_windows(tr.time_ms, np.array([1000.0, 2000.0]), tr_ms=1000.0)
    assert tr_count(tr.removed, w).tolist() == [150, 0]


def test_center_run_subtracts_the_median_of_finite_trs():
    path = np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan], [5.0, 6.0]])
    centred, off = center_run(path)
    assert off.tolist() == [3.0, 4.0]
    assert centred[0].tolist() == [-2.0, -2.0]
    assert np.isnan(centred[2]).all()


def test_center_run_all_nan_is_returned_unchanged():
    centred, off = center_run(np.full((3, 2), np.nan))
    assert np.isnan(centred).all()
    assert np.isnan(off).all()


# --- across subjects -----------------------------------------------------------------


def test_linear_detrend_finite_removes_a_ramp():
    t = np.arange(10, dtype=float)
    path = np.column_stack([2 * t + 1, -t])
    path[4] = np.nan
    out = linear_detrend_finite(path)
    ok = np.isfinite(out).all(axis=1)
    assert np.allclose(out[ok], 0.0)


def test_centre_path_median_or_detrend():
    t = np.arange(10, dtype=float)
    path = np.column_stack([2 * t + 1, np.full(10, 3.0)])
    med, off = centre_path(path, method="median")
    assert off.tolist() == [10.0, 3.0]
    assert np.allclose(med[:, 1], 0.0)
    det, _ = centre_path(path, method="detrend")
    assert np.allclose(det, 0.0)


def test_group_median_handles_all_nan_trs_and_min_contrib():
    rng = np.random.default_rng(0)
    stack = rng.normal(size=(12, 5, 2))
    stack[:, 0] = np.nan  # nobody at TR 0
    stack[3:, 1] = np.nan  # only 3 subjects at TR 1
    stack[0, 2, 0] = np.nan  # a half-NaN sample does not count for either axis
    gm = group_median_path(stack, min_contrib=10)
    assert gm.n_contrib.tolist() == [0, 3, 11, 12, 12]
    assert np.isnan(gm.median[:2]).all()
    assert np.isnan(gm.mad[:2]).all()
    assert gm.median[2, 1] == pytest.approx(np.median(stack[1:, 2, 1]))
    assert gm.median[3].tolist() == pytest.approx(np.median(stack[:, 3], axis=0).tolist())


def test_replicate_label_has_no_partial_nan_tr():
    path = np.array([[1.0, 2.0], [np.nan, 3.0], [np.nan, np.nan]])
    lab = replicate_label(path, subtr_samples=10)
    assert lab.shape == (3, 10, 2)
    assert lab.dtype == np.float32
    assert (lab[0] == np.array([1.0, 2.0], dtype=np.float32)).all()
    assert np.isnan(lab[1]).all()  # the half-NaN TR is dropped whole
    assert np.isnan(lab[2]).all()
    per_tr_any = np.isnan(lab).any(axis=(1, 2))
    per_tr_all = np.isnan(lab).all(axis=(1, 2))
    assert (per_tr_any == per_tr_all).all()


# --- run level -----------------------------------------------------------------------


def _qa_table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "subject": ["a", "b", "c", "d", "e"],
            "movie": ["MOVIE1"] * 5,
            "error": ["", "", "", "HcpetError: parse", ""],
            "usable": [True, True, False, None, True],
            "frac_tr_valid": [0.8, 0.9, 0.9, None, 0.1],
        }
    )


def test_classify_truth_good_pool_is_the_default():
    good = {"a_MOVIE1", "c_MOVIE1", "d_MOVIE1", "e_MOVIE1"}
    out = classify_truth(_qa_table(), good, params=ConservativeParams())
    assert out["good"].to_list() == [True, False, True, True, True]
    assert out["truth"].to_list() == [True, False, False, False, True]
    assert out["contributor"].to_list() == [True, False, False, False, False]


def test_classify_truth_usable_pool_ignores_the_tier():
    out = classify_truth(_qa_table(), set(), params=ConservativeParams(truth_pool="usable"))
    assert out["truth"].to_list() == [True, True, False, False, True]
    assert out["contributor"].to_list() == [True, True, False, False, False]


def test_classify_truth_adds_recovered_good_runs_unless_switched_off():
    good, rec = {"a_MOVIE1"}, {"e_MOVIE1"}
    on = classify_truth(_qa_table(), good, params=ConservativeParams(), recovered_good=rec)
    assert on["recovered"].to_list() == [False, False, False, False, True]
    assert on["good"].to_list() == [True, False, False, False, True]
    assert on["truth"].to_list() == [True, False, False, False, True]
    off = classify_truth(
        _qa_table(), good, params=ConservativeParams(include_recovered=False), recovered_good=rec
    )
    assert off["good"].to_list() == [True, False, False, False, False]
    assert off["truth"].to_list() == [True, False, False, False, False]


def test_pearson_finite_requires_min_n_and_ignores_nan():
    a = np.arange(10, dtype=float)
    b = 2 * a + 1
    b[3] = np.nan
    m = np.ones(10, bool)
    assert pearson_finite(a, b, m, min_n=9) == pytest.approx(1.0)
    assert np.isnan(pearson_finite(a, b, m, min_n=10))
    assert np.isnan(pearson_finite(a, np.ones(10), m, min_n=2))  # constant: no warning, NaN


def test_spearman_finite_is_rank_based():
    a = np.arange(20, dtype=float)
    b = np.exp(a / 3.0)  # monotone, far from linear
    b[5] = np.nan
    m = np.ones(20, bool)
    assert spearman_finite(a, b, m, min_n=10) == pytest.approx(1.0)
    assert pearson_finite(a, b, m, min_n=10) < 0.9


def test_binned_median_per_bin_and_counts():
    x = np.array([0.0, 0.05, 0.3, 0.35, 0.9, np.nan])
    y = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 100.0])
    med, n = binned_median(x, y, edges=np.array([0.0, 0.1, 0.5, 1.0]))
    assert n.tolist() == [2, 2, 1]
    assert med.tolist() == [2.0, 6.0, 9.0]
    med, n = binned_median(np.array([0.2]), np.array([1.0]), edges=np.array([0.0, 0.1, 1.0]))
    assert np.isnan(med[0]) and n.tolist() == [0, 1]


def test_drop_flicker_trs_only_above_the_threshold():
    path = np.ones((4, 2))
    path[3] = np.nan
    out, dropped = drop_flicker_trs(path, np.array([0.1, 0.5, 0.51, 0.9]), max_fraction=0.5)
    assert dropped.tolist() == [False, False, True, False]  # an already-NaN TR is not "dropped"
    assert np.isfinite(out[:2]).all()
    assert np.isnan(out[2:]).all()
    assert np.isfinite(path[2]).all()  # input untouched
