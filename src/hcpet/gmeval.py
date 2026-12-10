"""Leave-subjects-out folds and per-run scoring for group-median deepMReye training.

Pure functions only (docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md, §2-§5). The
fold table is frozen in ``data/generated/gm_cv/folds.tsv`` by ``scripts/build_gm_folds.py``;
the scores are computed by ``scripts/score_gm_cv.py``.

The PI (2026-12-05, sixth round): train on the in-scanner GOOD median only, test on GOOD
runs' own gaze, and use the offline experiment's median only as a validation reference.
"""

from collections.abc import Callable

import numpy as np
import polars as pl
from jaxtyping import Bool, Float
from numpy import ndarray as Array
from scipy.stats import rankdata, wilcoxon

from hcpet.config import ConservativeParams, QaThresholds
from hcpet.conservative import pearson_finite

__all__ = [
    "PROD_LEAKY_SUBJECTS",
    "assign_checked_folds",
    "assign_folds",
    "centred_euclidean_error",
    "classify_runs",
    "fisher_mean",
    "fold_checks",
    "fold_table",
    "paired_wilcoxon",
    "partial_r",
    "pearson_finite",
    "residual_r",
    "score_run",
    "subject_bootstrap_ci",
]

#: Subjects whose salvage runs also contributed production training runs (stageB §7.4):
#: production is not out-of-sample for them, so they never enter the fair comparison.
PROD_LEAKY_SUBJECTS = frozenset({"130518", "145834"})


def classify_runs(
    runs: pl.DataFrame,
    placement: pl.DataFrame,
    stage_a: pl.DataFrame,
    *,
    params: ConservativeParams,
    qa: QaThresholds,
) -> pl.DataFrame:
    """Add ``placed``, ``pool_good`` and ``pool_quality`` to the Phase-1 run table.

    ``runs`` is ``data/generated/gm/reference/runs.tsv`` (``subject, movie, truth, usable,
    content_frac``); ``placement`` has ``subject, movie, placed`` (the v050 box gate);
    ``stage_a`` has the Stage-A basic-gate columns ``valid_fraction, interpolated_fraction,
    on_screen_fraction, clock_ok`` (recovered runs already merged in).

    - ``pool_good``: Phase-1 ground truth (GOOD, incl. recovered) ∩ placed ∩
      ``content_frac >= test_min_content_frac``. The test pool that decides.
    - ``pool_quality``: Stage-A basic gates only (no correlation with the offline C̄) ∩
      conservative-usable ∩ placed ∩ the same content gate. Reported, never decisive.
    """
    gates = stage_a.select(
        "subject",
        "movie",
        (
            (pl.col("valid_fraction") >= qa.valid_fraction_min)
            & (pl.col("interpolated_fraction") <= qa.interpolated_fraction_max)
            & (pl.col("on_screen_fraction") >= qa.on_screen_fraction_min)
            & pl.col("clock_ok").cast(pl.Boolean)
        )
        .fill_null(False)
        .alias("basic_gates"),
    )
    content_ok = pl.col("content_frac").fill_null(0.0) >= params.test_min_content_frac
    return (
        runs.join(
            placement.select("subject", "movie", pl.col("placed").cast(pl.Boolean)),
            on=["subject", "movie"],
            how="left",
        )
        .join(gates, on=["subject", "movie"], how="left")
        .with_columns(pl.col("placed").fill_null(False), pl.col("basic_gates").fill_null(False))
        .with_columns(
            (pl.col("truth").fill_null(False) & pl.col("placed") & content_ok).alias("pool_good"),
            (
                pl.col("basic_gates")
                & pl.col("usable").fill_null(False)
                & pl.col("placed")
                & content_ok
            ).alias("pool_quality"),
        )
    )


def assign_folds(
    subjects: list[str], strata: list[str], *, k: int = 5, seed: int = 0
) -> dict[str, int]:
    """Deterministic stratified assignment of subjects to ``k`` folds.

    Within each stratum (sorted by name) the sorted subjects are shuffled with a seeded
    generator and dealt round-robin, continuing the deal across strata so fold sizes
    differ by at most one overall.
    """
    if len(subjects) != len(strata):
        raise ValueError("subjects and strata must have the same length")
    if len(set(subjects)) != len(subjects):
        raise ValueError("subjects must be unique")
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[str]] = {}
    for subj, st in zip(subjects, strata, strict=True):
        by_stratum.setdefault(st, []).append(subj)
    out: dict[str, int] = {}
    deal = 0
    for st in sorted(by_stratum):
        for subj in rng.permutation(sorted(by_stratum[st])):
            out[str(subj)] = deal % k
            deal += 1
    return out


def fold_table(
    runs: pl.DataFrame,
    all_subjects: set[str],
    prod_train: set[str],
    *,
    k: int = 5,
    seed: int = 0,
) -> pl.DataFrame:
    """One row per subject: ``fold`` (-1 if never tested), pools and provenance.

    ``runs`` comes from :func:`classify_runs` and also needs ``encoding``,
    ``sampling_rate_hz`` and ``tr_grid``. A subject is test-eligible if any of its runs
    is in either pool, so every subject of either pool is held out once per seed. Eligible
    subjects are stratified by the encodings of their test runs and their number of GOOD
    test runs.
    """
    tests = runs.filter(pl.col("pool_good") | pl.col("pool_quality"))
    per = (
        tests.group_by("subject")
        .agg(
            pl.col("encoding").unique().sort().str.join("+").alias("encodings"),
            pl.col("pool_good").sum().cast(pl.Int64).alias("n_test_runs"),
            pl.col("pool_good").any().alias("test_pool_good"),
            pl.col("pool_quality").any().alias("test_pool_quality"),
            pl.col("movie").filter(pl.col("pool_good")).sort().str.join(",").alias("movies_tested"),
            (pl.col("pool_good") & (pl.col("sampling_rate_hz") < 999)).any().alias("has_500hz"),
            (pl.col("pool_good") & (pl.col("tr_grid") != "markers")).any().alias("has_fitted_grid"),
        )
        .with_columns(
            (pl.col("encodings") + "|" + pl.col("n_test_runs").cast(pl.String)).alias("stratum")
        )
    )
    folds = assign_folds(per["subject"].to_list(), per["stratum"].to_list(), k=k, seed=seed)
    subjects = sorted(all_subjects | set(runs["subject"]))
    base = pl.DataFrame({"subject": subjects})
    return (
        base.join(per, on="subject", how="left")
        .with_columns(
            pl.col("subject")
            .replace_strict(folds, default=-1, return_dtype=pl.Int64)
            .alias("fold"),
            pl.col("n_test_runs").fill_null(0),
            pl.col("test_pool_good").fill_null(False),
            pl.col("test_pool_quality").fill_null(False),
            pl.col("movies_tested").fill_null(""),
            pl.col("encodings").fill_null(""),
            pl.col("stratum").fill_null(""),
            pl.col("has_500hz").fill_null(False),
            pl.col("has_fitted_grid").fill_null(False),
            pl.col("subject").is_in(sorted(prod_train)).alias("in_prod_train"),
        )
        .with_columns(
            (
                ~pl.col("in_prod_train") & ~pl.col("subject").is_in(sorted(PROD_LEAKY_SUBJECTS))
            ).alias("prod_fair")
        )
        .select(
            "subject",
            "fold",
            "test_pool_good",
            "test_pool_quality",
            "n_test_runs",
            "movies_tested",
            "encodings",
            "stratum",
            "has_500hz",
            "has_fitted_grid",
            "in_prod_train",
            "prod_fair",
        )
    )


def fold_checks(
    folds: pl.DataFrame,
    runs: pl.DataFrame,
    *,
    k: int,
    min_per_movie: int,
    min_prod_fair: int = 4,
) -> list[str]:
    """What a fold table fails: per fold, ≥ ``min_per_movie`` GOOD test runs in every movie,
    ≥ 1 at 500 Hz, ≥ 1 on a fitted TR grid, and ≥ ``min_prod_fair`` production-fair GOOD
    test subjects. An empty list means the table passes."""
    movies = sorted(runs["movie"].unique().to_list())
    good = runs.filter(pl.col("pool_good")).join(
        folds.select("subject", "fold"), on="subject", how="left"
    )
    fails: list[str] = []
    for f in range(k):
        g = good.filter(pl.col("fold") == f)
        for mv in movies:
            n = g.filter(pl.col("movie") == mv).height
            if n < min_per_movie:
                fails.append(f"fold {f}: {mv} has {n} GOOD test runs (< {min_per_movie})")
        if not (g["sampling_rate_hz"] < 999).any():
            fails.append(f"fold {f}: no 500 Hz test run")
        if not (g["tr_grid"] != "markers").any():
            fails.append(f"fold {f}: no fitted-grid test run")
        n_fair = folds.filter(
            (pl.col("fold") == f) & pl.col("test_pool_good") & pl.col("prod_fair")
        ).height
        if n_fair < min_prod_fair:
            fails.append(f"fold {f}: {n_fair} production-fair subjects (< {min_prod_fair})")
    return fails


def assign_checked_folds(
    runs: pl.DataFrame,
    all_subjects: set[str],
    prod_train: set[str],
    *,
    k: int,
    seed: int,
    min_per_movie: int,
    max_tries: int = 1000,
) -> tuple[pl.DataFrame, int]:
    """The first fold table, drawn with rng seed ``seed * 10_000 + offset`` for offset =
    0, 1, …, that passes :func:`fold_checks`; returns it and the offset."""
    last: list[str] = []
    for offset in range(max_tries):
        ft = fold_table(runs, all_subjects, prod_train, k=k, seed=seed * 10_000 + offset)
        last = fold_checks(ft, runs, k=k, min_per_movie=min_per_movie)
        if not last:
            return ft, offset
    raise RuntimeError(f"no fold table passes the checks in {max_tries} draws; last: {last}")


def inner_split(
    good_runs: pl.DataFrame,
    *,
    frac: float,
    seed: int,
    min_runs_per_movie: int,
    max_tries: int = 1000,
) -> tuple[set[str], int]:
    """Inner-validation subjects drawn from one outer fold's training GOOD subjects.

    ``good_runs`` (``subject, movie``) holds the GOOD runs of the fold's training subjects
    only. Draws ``round(frac * n_subjects)`` subjects with rng seed ``seed * 10_000 +
    offset`` for offset = 0, 1, …, and returns the first draw whose GOOD runs give every
    movie ≥ ``min_runs_per_movie``, with its offset. The caller removes these subjects from
    the inner training list AND from the inner median, so nothing about them leaks into
    the labels the inner model learns.
    """
    subjects = sorted(set(good_runs["subject"].to_list()))
    movies = sorted(set(good_runs["movie"].to_list()))
    n_val = round(frac * len(subjects))
    if n_val < 1:
        raise RuntimeError(f"no inner split: {len(subjects)} subjects x {frac} < 1")
    counts = good_runs.group_by("subject", "movie").len()
    for offset in range(max_tries):
        rng = np.random.default_rng(seed * 10_000 + offset)
        val = {str(s) for s in rng.choice(subjects, size=n_val, replace=False)}
        per = (
            counts.filter(pl.col("subject").is_in(sorted(val)))
            .group_by("movie")
            .agg(pl.col("len").sum())
        )
        got = dict(per.iter_rows())
        if all(got.get(m, 0) >= min_runs_per_movie for m in movies):
            return val, offset
    raise RuntimeError(
        f"no inner split with >= {min_runs_per_movie} GOOD runs per movie in {max_tries} draws"
    )


def _ok_rows(*arrays: Float[Array, "n 2"], mask: Bool[Array, " n"]) -> Bool[Array, " n"]:
    ok = mask.copy()
    for a in arrays:
        ok &= np.all(np.isfinite(a), axis=1)
    return ok


def centred_euclidean_error(
    pred: Float[Array, "n 2"], ref: Float[Array, "n 2"], mask: Bool[Array, " n"], *, min_n: int
) -> float:
    """Median over common TRs of ||(pred - med pred) - (ref - med ref)|| (dva)."""
    ok = _ok_rows(pred, ref, mask=mask)
    if ok.sum() < min_n:
        return float("nan")
    p = pred[ok] - np.median(pred[ok], axis=0)
    r = ref[ok] - np.median(ref[ok], axis=0)
    return float(np.median(np.hypot(*(p - r).T)))


def amplitude_ratio(
    pred: Float[Array, "n 2"], ref: Float[Array, "n 2"], mask: Bool[Array, " n"], *, min_n: int
) -> tuple[float, float]:
    """Per-axis SD(pred) / SD(ref) over common TRs; < 1 means compressed predictions."""
    ok = _ok_rows(pred, ref, mask=mask)
    if ok.sum() < min_n:
        return float("nan"), float("nan")
    sp, sr = np.std(pred[ok], axis=0), np.std(ref[ok], axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sr > 0, sp / sr, np.nan)
    return float(ratio[0]), float(ratio[1])


def rescale_to_reference(
    pred: Float[Array, "n 2"], ref: Float[Array, "n 2"], mask: Bool[Array, " n"], *, min_n: int
) -> Float[Array, "n 2"]:
    """``pred`` stretched per axis about its median to ``ref``'s SD on common TRs.

    With ``ref`` the fold's out-of-sample median this uses no test-subject data: it asks how
    large the error would be if the prediction had the label's amplitude. NaN if too few TRs.
    """
    ax, ay = amplitude_ratio(pred, ref, mask, min_n=min_n)
    out = np.asarray(pred, dtype=np.float64).copy()
    ok = _ok_rows(pred, ref, mask=mask)
    for a, g in ((0, ax), (1, ay)):
        if not np.isfinite(g) or g == 0:
            out[:, a] = np.nan
            continue
        c = np.median(out[ok, a])
        out[:, a] = c + (out[:, a] - c) / g
    return out


def partial_r(
    pred: Float[Array, " n"],
    own: Float[Array, " n"],
    control: Float[Array, " n"],
    mask: Bool[Array, " n"],
    *,
    min_n: int,
) -> float:
    """r(pred, own | control): correlate the residuals of both after regressing on control."""
    ok = mask & np.isfinite(pred) & np.isfinite(own) & np.isfinite(control)
    if ok.sum() < min_n:
        return float("nan")
    design = np.column_stack([np.ones(ok.sum()), control[ok]])

    def resid(v: Float[Array, " m"]) -> Float[Array, " m"]:
        beta, *_ = np.linalg.lstsq(design, v, rcond=None)
        return v - design @ beta

    return pearson_finite(resid(pred[ok]), resid(own[ok]), np.ones(ok.sum(), bool), min_n=min_n)


def residual_r(
    pred: Float[Array, " n"],
    own: Float[Array, " n"],
    median: Float[Array, " n"],
    mask: Bool[Array, " n"],
    *,
    min_n: int,
) -> float:
    """r(pred - median, own - median): individual decoding beyond the shared path."""
    return pearson_finite(pred - median, own - median, mask, min_n=min_n)


def score_run(
    pred: Float[Array, "n 2"],
    own: Float[Array, "n 2"],
    fold_median: Float[Array, "n 2"],
    offline: Float[Array, "n 2"],
    mask: Bool[Array, " n"],
    *,
    min_n: int,
) -> dict[str, float]:
    """Every per-run score of the CV design (§5, §5.1) on ``mask`` TRs.

    Correlations are per axis and then averaged; each is NaN below ``min_n`` common finite
    TRs. ``offline`` is the offline experiment's median: a validation reference only.
    """

    def r2(a: Float[Array, "n 2"], b: Float[Array, "n 2"]) -> tuple[float, float, float]:
        rx = pearson_finite(a[:, 0], b[:, 0], mask, min_n=min_n)
        ry = pearson_finite(a[:, 1], b[:, 1], mask, min_n=min_n)
        return rx, ry, float(np.mean([rx, ry]))

    def per_axis(fn: Callable[[int], float]) -> float:
        return float(np.mean([fn(a) for a in (0, 1)]))

    r_own_x, r_own_y, r_own = r2(pred, own)
    null_med = r2(fold_median, own)[2]
    amp_x, amp_y = amplitude_ratio(pred, fold_median, mask, min_n=min_n)
    rescaled = rescale_to_reference(pred, fold_median, mask, min_n=min_n)
    return {
        "r_own_x": r_own_x,
        "r_own_y": r_own_y,
        "r_own": r_own,
        "euc_own": centred_euclidean_error(pred, own, mask, min_n=min_n),
        "r_med": r2(pred, fold_median)[2],
        "euc_med": centred_euclidean_error(pred, fold_median, mask, min_n=min_n),
        "null_med": null_med,
        "gain_over_null": r_own - null_med,
        "resid": per_axis(
            lambda a: residual_r(pred[:, a], own[:, a], fold_median[:, a], mask, min_n=min_n)
        ),
        "partial": per_axis(
            lambda a: partial_r(pred[:, a], own[:, a], fold_median[:, a], mask, min_n=min_n)
        ),
        "r_off_pred": r2(pred, offline)[2],
        "r_off_own": r2(own, offline)[2],
        "n_scored": float(_ok_rows(pred, own, mask=mask).sum()),
        "amp_x": amp_x,
        "amp_y": amp_y,
        "euc_own_rescaled": centred_euclidean_error(rescaled, own, mask, min_n=min_n),
    }


def fisher_mean(values: Float[Array, " n"]) -> float:
    """Mean of correlations in Fisher-z space (NaN ignored; r clipped to ±0.999999)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return float(np.tanh(np.mean(np.arctanh(np.clip(v, -0.999999, 0.999999)))))


def subject_bootstrap_ci(
    per_subject: dict[str, float], *, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile CI of the median across subjects, resampling subjects with replacement.

    Subjects are taken in sorted order, so the CI does not depend on the dict's order."""
    v = np.array(
        [per_subject[k] for k in sorted(per_subject) if np.isfinite(per_subject[k])],
        dtype=np.float64,
    )
    if v.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.median(rng.choice(v, size=(n_boot, v.size), replace=True), axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def paired_wilcoxon(new: dict[str, float], old: dict[str, float]) -> dict[str, float]:
    """Paired Wilcoxon signed-rank over subjects present and finite in both, with the
    median difference and the matched-pairs rank-biserial correlation."""
    keys = sorted(k for k in new.keys() & old.keys() if np.isfinite(new[k]) and np.isfinite(old[k]))
    nan = float("nan")
    if len(keys) < 2:
        return {"n": float(len(keys)), "median_diff": nan, "p": nan, "rank_biserial": nan}
    d = np.array([new[k] for k in keys]) - np.array([old[k] for k in keys])
    nz = d[d != 0]
    if nz.size == 0:
        return {"n": float(len(keys)), "median_diff": 0.0, "p": 1.0, "rank_biserial": 0.0}
    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    ranks = rankdata(np.abs(nz))
    rb = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    return {
        "n": float(len(keys)),
        "median_diff": float(np.median(d)),
        "p": float(res.pvalue),
        "rank_biserial": rb,
    }
