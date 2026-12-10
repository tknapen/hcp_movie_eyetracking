"""Folds and scoring for group-median training (src/hcpet/gmeval.py). Synthetic only."""

import numpy as np
import polars as pl
import pytest

from hcpet.config import ConservativeParams, QaThresholds
from hcpet.gmeval import (
    amplitude_ratio,
    assign_checked_folds,
    assign_folds,
    centred_euclidean_error,
    classify_runs,
    fisher_mean,
    fold_checks,
    fold_table,
    inner_split,
    paired_wilcoxon,
    partial_r,
    pearson_finite,
    rescale_to_reference,
    residual_r,
    score_run,
    subject_bootstrap_ci,
)


def test_assign_folds_is_deterministic_balanced_and_stratified():
    subjects = [f"s{i:03d}" for i in range(23)]
    strata = ["AP+PA" if i % 3 else "AP" for i in range(23)]
    a = assign_folds(subjects, strata, k=5, seed=0)
    b = assign_folds(list(reversed(subjects)), list(reversed(strata)), k=5, seed=0)
    assert a == b  # input order does not matter
    sizes = np.bincount(list(a.values()), minlength=5)
    assert sizes.max() - sizes.min() <= 1
    for st in set(strata):
        per = np.bincount(
            [a[s] for s, t in zip(subjects, strata, strict=True) if t == st], minlength=5
        )
        assert per.max() - per.min() <= 1
    assert assign_folds(subjects, strata, k=5, seed=1) != a


def test_assign_folds_rejects_duplicates():
    with pytest.raises(ValueError, match="unique"):
        assign_folds(["a", "a"], ["x", "x"])


def _runs():
    """Phase-1 rows: a GOOD; b usable but not GOOD; c failed; d GOOD but not placed."""
    return pl.DataFrame(
        {
            "subject": ["a", "a", "b", "c", "d"],
            "movie": ["MOVIE1", "MOVIE2", "MOVIE1", "MOVIE1", "MOVIE1"],
            "encoding": ["AP", "PA", "AP", "AP", "AP"],
            "truth": [True, True, False, False, True],
            "usable": [True, True, True, False, True],
            "content_frac": [0.7, 0.4, 0.9, None, 0.6],
            "sampling_rate_hz": [1000.0, 500.0, 1000.0, 1000.0, 1000.0],
            "tr_grid": ["markers", "fitted", "markers", "markers", "markers"],
        }
    )


def _placement():
    return pl.DataFrame(
        {
            "subject": ["a", "a", "b", "d"],
            "movie": ["MOVIE1", "MOVIE2", "MOVIE1", "MOVIE1"],
            "placed": [True, True, True, False],
        }
    )


def _stage_a():
    return pl.DataFrame(
        {
            "subject": ["a", "a", "b", "c", "d"],
            "movie": ["MOVIE1", "MOVIE2", "MOVIE1", "MOVIE1", "MOVIE1"],
            "valid_fraction": [0.9, 0.9, 0.8, 0.1, 0.9],
            "interpolated_fraction": [0.1, 0.1, 0.1, 0.9, 0.1],
            "on_screen_fraction": [0.95, 0.95, 0.9, 0.2, 0.95],
            "clock_ok": [True, True, True, True, True],
        }
    )


def _classified():
    return classify_runs(
        _runs(), _placement(), _stage_a(), params=ConservativeParams(), qa=QaThresholds()
    ).sort("subject", "movie")


def test_classify_runs_applies_every_gate():
    out = _classified()
    assert out["placed"].to_list() == [True, True, True, False, False]
    assert out["pool_good"].to_list() == [True, False, False, False, False]
    assert out["pool_quality"].to_list() == [True, False, True, False, False]


def test_fold_table_covers_both_pools_and_marks_the_rest_minus_one():
    ft = fold_table(_classified(), {"a", "b", "d", "z", "130518"}, {"b"}, k=5, seed=0)
    assert ft["subject"].to_list() == ["130518", "a", "b", "c", "d", "z"]
    row = ft.filter(pl.col("subject") == "a").row(0, named=True)
    assert row["test_pool_good"] and row["test_pool_quality"]
    assert row["stratum"] == "AP|1"
    assert row["movies_tested"] == "MOVIE1"
    assert not row["has_500hz"]  # the 500 Hz run failed the content gate
    b = ft.filter(pl.col("subject") == "b").row(0, named=True)
    assert b["fold"] >= 0 and not b["test_pool_good"] and b["test_pool_quality"]
    assert b["in_prod_train"] and not b["prod_fair"]
    assert ft.filter(pl.col("fold") == -1)["subject"].to_list() == ["130518", "c", "d", "z"]
    assert not ft.filter(pl.col("subject") == "130518")["prod_fair"].item()


def _many_runs(n_subj: int = 40):
    rows = []
    for i in range(n_subj):
        for j, mv in enumerate(["MOVIE1", "MOVIE2", "MOVIE3", "MOVIE4"]):
            rows.append(
                {
                    "subject": f"s{i:03d}",
                    "movie": mv,
                    "encoding": "AP" if mv in ("MOVIE1", "MOVIE4") else "PA",
                    "pool_good": True,
                    "pool_quality": True,
                    "sampling_rate_hz": 500.0 if (i + j) % 7 == 0 else 1000.0,
                    "tr_grid": "fitted" if (i * 4 + j) % 11 == 0 else "markers",
                }
            )
    return pl.DataFrame(rows)


def test_fold_checks_flag_a_fold_without_500hz():
    runs = _many_runs().with_columns(pl.lit(1000.0).alias("sampling_rate_hz"))
    ft = fold_table(runs, set(), set(), k=5, seed=0)
    fails = fold_checks(ft, runs, k=5, min_per_movie=5, min_prod_fair=0)
    assert sum("500 Hz" in f for f in fails) == 5


def test_assign_checked_folds_is_deterministic_and_keeps_subjects_whole():
    runs = _many_runs()
    ft1, off1 = assign_checked_folds(runs, set(), set(), k=5, seed=0, min_per_movie=5)
    ft2, off2 = assign_checked_folds(runs, set(), set(), k=5, seed=0, min_per_movie=5)
    assert off1 == off2 and ft1.equals(ft2)
    assert ft1["subject"].n_unique() == ft1.height  # one fold per subject
    assert fold_checks(ft1, runs, k=5, min_per_movie=5) == []
    with pytest.raises(RuntimeError, match="no fold table"):
        assign_checked_folds(runs, set(), set(), k=5, seed=0, min_per_movie=50, max_tries=3)


def test_pearson_finite_requires_min_n_and_ignores_nan():
    a = np.arange(10, dtype=float)
    b = 2 * a + 1
    b[3] = np.nan
    m = np.ones(10, bool)
    assert pearson_finite(a, b, m, min_n=9) == pytest.approx(1.0)
    assert np.isnan(pearson_finite(a, b, m, min_n=10))


def test_centred_euclidean_error_ignores_constant_offsets():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(200, 2))
    pred = ref + np.array([3.0, -2.0])
    assert centred_euclidean_error(pred, ref, np.ones(200, bool), min_n=100) == pytest.approx(0.0)


def test_partial_and_residual_r_separate_shared_from_individual_decoding():
    rng = np.random.default_rng(1)
    med = rng.normal(size=500)
    own = med + rng.normal(size=500)
    pred_shared = med + 0.01 * rng.normal(size=500)
    pred_indiv = own + 0.01 * rng.normal(size=500)
    m = np.ones(500, bool)
    assert abs(partial_r(pred_shared, own, med, m, min_n=100)) < 0.15
    assert partial_r(pred_indiv, own, med, m, min_n=100) > 0.9
    assert residual_r(pred_indiv, own, med, m, min_n=100) > 0.9
    assert np.isnan(residual_r(med, own, med, m, min_n=100))  # pred = median: no residual


def test_score_run_reports_every_metric_and_respects_the_mask():
    rng = np.random.default_rng(2)
    own = rng.normal(size=(300, 2))
    med = own + rng.normal(size=(300, 2))
    mask = np.ones(300, bool)
    mask[:250] = False  # only 50 TRs left -> below min_n
    out = score_run(own, own, med, med, mask, min_n=100)
    assert set(out) == {
        "r_own_x",
        "r_own_y",
        "r_own",
        "euc_own",
        "r_med",
        "euc_med",
        "null_med",
        "gain_over_null",
        "resid",
        "partial",
        "r_off_pred",
        "r_off_own",
        "n_scored",
        "amp_x",
        "amp_y",
        "euc_own_rescaled",
    }
    assert np.isnan(out["r_own"])
    assert out["n_scored"] == 50
    full = score_run(own, own, med, own, np.ones(300, bool), min_n=100)
    assert full["r_own"] == pytest.approx(1.0)
    assert full["euc_own"] == pytest.approx(0.0)
    assert full["gain_over_null"] == pytest.approx(1.0 - full["null_med"])
    assert full["r_off_pred"] == pytest.approx(1.0)  # a prediction equal to the offline path


def test_amplitude_ratio_and_rescaling_expose_compressed_predictions():
    rng = np.random.default_rng(3)
    med = rng.normal(size=(400, 2)) * np.array([2.6, 1.4])
    pred = 0.5 * med + np.array([0.3, -0.2])  # right shape, half the amplitude, offset
    m = np.ones(400, bool)
    ax, ay = amplitude_ratio(pred, med, m, min_n=100)
    assert (ax, ay) == (pytest.approx(0.5), pytest.approx(0.5))
    back = rescale_to_reference(pred, med, m, min_n=100)
    assert centred_euclidean_error(back, med, m, min_n=100) == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.isnan(amplitude_ratio(pred, med, np.zeros(400, bool), min_n=100)))
    out = score_run(pred, med, med, med, m, min_n=100)
    assert out["amp_x"] == pytest.approx(0.5)
    assert out["euc_own_rescaled"] == pytest.approx(0.0, abs=1e-9)
    assert out["euc_own"] > 0.5


def test_fisher_mean():
    assert fisher_mean(np.array([0.5, 0.5, np.nan])) == pytest.approx(0.5)
    assert fisher_mean(np.array([0.0, 0.9])) > 0.45
    assert np.isnan(fisher_mean(np.array([np.nan])))


def test_subject_bootstrap_ci_brackets_the_median():
    vals = {f"s{i}": float(v) for i, v in enumerate(np.linspace(0.2, 0.8, 30))}
    lo, hi = subject_bootstrap_ci(vals, n_boot=500, seed=0)
    assert lo < 0.5 < hi


def test_subject_bootstrap_ci_does_not_depend_on_dict_order():
    rng = np.random.default_rng(3)
    vals = {f"s{i:02d}": float(v) for i, v in enumerate(rng.normal(0.03, 0.05, 40))}
    shuffled = dict(reversed(list(vals.items())))
    assert subject_bootstrap_ci(vals, n_boot=500) == subject_bootstrap_ci(shuffled, n_boot=500)


def test_paired_wilcoxon_uses_only_shared_finite_subjects():
    new = {"a": 0.9, "b": 0.8, "c": 0.7, "d": float("nan"), "e": 0.6}
    old = {"a": 0.5, "b": 0.4, "c": 0.3, "d": 0.2, "f": 0.1}
    res = paired_wilcoxon(new, old)
    assert res["n"] == 3.0
    assert res["median_diff"] == pytest.approx(0.4)
    assert res["rank_biserial"] == pytest.approx(1.0)


def _good_runs(n_subj: int) -> pl.DataFrame:
    rows = []
    for i in range(n_subj):
        for j, (mv, enc) in enumerate(
            (("MOVIE1", "AP"), ("MOVIE2", "PA"), ("MOVIE3", "PA"), ("MOVIE4", "AP"))
        ):
            if (i + j) % 5:  # not every subject has every movie, but each has some
                rows.append({"subject": f"s{i:03d}", "movie": mv, "encoding": enc})
    return pl.DataFrame(rows)


def test_inner_split_is_deterministic_sized_and_covers_every_movie():
    good = _good_runs(60)
    subjects = sorted(set(good["subject"]))
    val, offset = inner_split(good, frac=0.2, seed=7, min_runs_per_movie=3)
    assert len(val) == 12  # round(0.2 * 60)
    assert val <= set(subjects)
    assert inner_split(good, frac=0.2, seed=7, min_runs_per_movie=3) == (val, offset)
    v = good.filter(pl.col("subject").is_in(sorted(val)))
    assert all(
        v.filter(pl.col("movie") == m).height >= 3 for m in ("MOVIE1", "MOVIE2", "MOVIE3", "MOVIE4")
    )
    assert inner_split(good, frac=0.2, seed=8, min_runs_per_movie=3)[0] != val


def test_inner_split_refuses_an_impossible_constraint():
    with pytest.raises(RuntimeError, match="no inner split"):
        inner_split(_good_runs(5), frac=0.2, seed=0, min_runs_per_movie=3, max_tries=20)
