"""Titrating the in-scanner run selection to the precision of the offline experiment.

The PI (2026-12-05): "use the offline dataset as a selection target ... titrate the in
scanner data selection such that it approximates the precision of a bespoke offline
experiment". The precision of an experiment's single run is measured as rho1, the
single-subject reliability fitted through the split-half curve of its group medians
(:func:`hcpet.gmcompare.fit_single_subject_reliability`). A selection rule ranks the usable
in-scanner runs on a quality metric that does not look at any reference; the rule is
tightened until the selected runs' rho1 reaches the offline rho1.

Pure numpy helpers; the I/O is in ``scripts/titrate_offline_target.py``.
"""

import numpy as np
from jaxtyping import Float
from numpy import ndarray as Array


def n_to_match(rho_sel: float, rho_target: float, n_target: int) -> float:
    """Runs of single-run reliability ``rho_sel`` whose average is as reliable as the
    average of ``n_target`` runs of reliability ``rho_target`` (Spearman-Brown).

    NaN when either reliability is outside (0, 1).
    """
    if not (0 < rho_sel < 1 and 0 < rho_target < 1) or n_target < 1:
        return float("nan")
    target = n_target * rho_target / (1 + (n_target - 1) * rho_target)
    return float(target * (1 - rho_sel) / (rho_sel * (1 - target)))


def jackknife_se(estimates: Float[Array, " n"]) -> float:
    """Jackknife standard error from the ``n`` leave-one-out estimates (NaN ignored)."""
    e = np.asarray(estimates, dtype=np.float64)
    e = e[np.isfinite(e)]
    n = e.size
    if n < 2:
        return float("nan")
    return float(np.sqrt((n - 1) / n * np.sum((e - e.mean()) ** 2)))


def disattenuate(r: Float[Array, "..."], reliability: float) -> Float[Array, "..."]:
    """``r / sqrt(reliability)``: r with a reference corrected for the reference's noise."""
    if not 0 < reliability <= 1:
        return np.full_like(np.asarray(r, dtype=np.float64), np.nan)
    return np.asarray(r, dtype=np.float64) / np.sqrt(reliability)


def match_threshold(
    thresholds: Float[Array, " k"],
    values: Float[Array, " k"],
    target: float,
    *,
    smooth: int = 3,
) -> float:
    """The loosest threshold at which ``values`` reaches ``target``.

    ``thresholds`` run from loosest to strictest, and ``values`` is the precision the rule
    gives at each. ``values`` is first smoothed by a centred running mean of ``smooth``
    points (NaN ignored), so that one noisy point cannot set the match. NaN when no point
    reaches the target.
    """
    t = np.asarray(thresholds, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if smooth > 1 and v.size:
        h = smooth // 2
        v = np.array([np.nanmean(v[max(0, i - h) : i + h + 1]) for i in range(v.size)])
    hit = np.flatnonzero(np.isfinite(v) & (v >= target))
    return float(t[hit[0]]) if hit.size else float("nan")


def percentile_rank(x: Float[Array, " n"], *, higher_is_better: bool = True) -> Float[Array, " n"]:
    """Rank of each value as a fraction in (0, 1], 1 = best. NaN stays NaN.

    Ties share their mean rank.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, np.nan)
    ok = np.isfinite(x)
    if not ok.any():
        return out
    v = x[ok] if higher_is_better else -x[ok]
    order = np.argsort(v, kind="stable")
    ranks = np.empty(v.size)
    ranks[order] = np.arange(1, v.size + 1)
    for u in np.unique(v):  # mean rank for ties
        tie = v == u
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    out[ok] = ranks / v.size
    return out
