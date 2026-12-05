"""Comparing two group-median gaze references (in-scanner HCP vs the offline replication).

The PI (2026-12-05) asked for a second putative training trace, the offline replication's
group median built by the same conservative pipeline, and for the two to be compared
"as an indicator for signal quality effects". The offline rig records the same movies
with a desktop EyeLink (head-stabilised, ~2 % of samples removed vs ~15 % in the scanner),
so where the two medians part, and how fast each converges with more subjects, says how
much the in-scanner signal quality costs.

Pure numpy on ``[n_sub, n_TR, 2]`` path stacks; the I/O is in
``scripts/compare_gaze_references.py``.
"""

import numpy as np
from jaxtyping import Bool, Float
from numpy import ndarray as Array
from scipy.optimize import minimize_scalar

from hcpet.conservative import group_median_path, pearson_finite


def spearman_brown(rho1: float, n: Float[Array, " k"] | float) -> Float[Array, " k"]:
    """Reliability of an ``n``-subject average when one subject's is ``rho1``."""
    n = np.asarray(n, dtype=np.float64)
    return n * rho1 / (1.0 + (n - 1.0) * rho1)


def fit_single_subject_reliability(n: Float[Array, " k"], r: Float[Array, " k"]) -> float:
    """Least-squares ``rho1`` in [0, 1] of :func:`spearman_brown` through ``(n, r)``.

    ``r`` is the correlation between the medians of two disjoint groups of ``n`` subjects
    (the reliability of an ``n``-subject median). NaN points are ignored; NaN if none.
    """
    n = np.asarray(n, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    ok = np.isfinite(n) & np.isfinite(r)
    if not ok.any():
        return float("nan")
    n, r = n[ok], r[ok]
    res = minimize_scalar(
        lambda p: float(np.sum((spearman_brown(p, n) - r) ** 2)),
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(res.x)


def split_half_curve(
    stack: Float[Array, "n_sub n_tr 2"],
    *,
    sizes: list[int],
    mask: Bool[Array, " n_tr"],
    n_draws: int = 50,
    seed: int = 0,
    min_n: int = 100,
) -> Float[Array, " k"]:
    """Mean over draws of r(median of n subjects, median of n others), per ``sizes``.

    Each draw splits a random ``2n`` of the subjects into two disjoint groups of ``n``
    and correlates their per-axis medians over the ``mask`` TRs; the result is the mean
    of x and y. NaN where ``2n`` exceeds the subjects available.
    """
    rng = np.random.default_rng(seed)
    n_sub = stack.shape[0]
    out = np.full(len(sizes), np.nan)
    for i, n in enumerate(sizes):
        if 2 * n > n_sub:
            continue
        rs = []
        for _ in range(n_draws):
            pick = rng.permutation(n_sub)[: 2 * n]
            a = group_median_path(stack[pick[:n]], min_contrib=1).median
            b = group_median_path(stack[pick[n:]], min_contrib=1).median
            rs.append(
                np.nanmean([pearson_finite(a[:, k], b[:, k], mask, min_n=min_n) for k in (0, 1)])
            )
        out[i] = float(np.nanmean(rs)) if np.isfinite(rs).any() else float("nan")
    return out


def best_lag(
    a: Float[Array, " n"],
    b: Float[Array, " n"],
    mask: Bool[Array, " n"],
    *,
    max_lag: int = 10,
    min_n: int = 100,
) -> tuple[int, float]:
    """The lag ``L`` in ``[-max_lag, max_lag]`` maximising r(a[t], b[t + L]) over ``mask``.

    Positive ``L``: ``b`` lags ``a`` (``b`` shows at ``t + L`` what ``a`` shows at ``t``).
    Returns ``(L, r at L)``; ``(0, NaN)`` if no lag has ``min_n`` finite pairs.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    best = (0, float("nan"))
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa, bb, mm = a[: a.size - lag], b[lag:], m[: a.size - lag] & m[lag:]
        else:
            aa, bb, mm = a[-lag:], b[: b.size + lag], m[-lag:] & m[: b.size + lag]
        r = pearson_finite(aa, bb, mm, min_n=min_n)
        if np.isfinite(r) and not (np.isfinite(best[1]) and r <= best[1]):
            best = (lag, r)
    return best


def gain(
    y: Float[Array, " n"], x: Float[Array, " n"], mask: Bool[Array, " n"], *, min_n: int = 100
) -> float:
    """Least-squares slope of ``y`` on ``x`` over ``mask`` where both are finite."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    ok = np.asarray(mask, dtype=bool) & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n or np.std(x[ok]) == 0:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])
