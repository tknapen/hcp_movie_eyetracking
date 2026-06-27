"""Stage D aim 1 — cross-method validation and trace fusion.

Score the three sources against one another (never letting a method validate itself),
against mandatory baselines (center-bias, static-C̄, pretrained-only), and fuse them into
one released per-subject x run trace via a QA-gated cascade. See docs/PLAN.md Stage D
aim 1 and the validation matrix.
"""

import numpy as np
import polars as pl

from hcpet.gaze import Source


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r over jointly-finite entries (NaN if < 3 valid pairs or zero variance)."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    aa, bb = a[ok], b[ok]
    if aa.std() == 0 or bb.std() == 0:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def _density_cc(
    left: np.ndarray,
    right: np.ndarray,
    *,
    bins: int = 24,
    span_dva: float = 12.0,
) -> float:
    """Correlation coefficient of two 2D gaze-density maps (the CC similarity metric).

    ``left``/``right`` are ``(n, 2)`` arrays of (x, y) dva; rows with any NaN are dropped.
    """
    edges = np.linspace(-span_dva, span_dva, bins + 1)
    maps = []
    for arr in (left, right):
        ok = np.isfinite(arr).all(axis=1)
        h, _, _ = np.histogram2d(arr[ok, 0], arr[ok, 1], bins=[edges, edges])
        maps.append(h.ravel())
    if maps[0].sum() == 0 or maps[1].sum() == 0:
        return float("nan")
    return _pearson(maps[0], maps[1])


def cross_method_metrics(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    label_left: str = "left",
    label_right: str = "right",
) -> dict[str, float]:
    """Pairwise gaze-agreement metrics for two traces on the shared 1 Hz grid.

    Both frames must carry ``tr``, ``gaze_x_dva``, ``gaze_y_dva``; they are inner-joined on
    ``tr`` so only common TRs are compared (x and y are scored **separately**, never
    pooled — they have different reliability, e.g. vertical flicker). This is the workhorse
    for comparing the two direct-eyetracking datasets (HCP A+ vs offline C̄) and, later, any
    source vs any other.

    Returns
    -------
    dict of float
        ``r_x``, ``r_y`` (per-TR Pearson), ``median_euclidean_error_dva``,
        ``rmse_x``/``rmse_y`` (dva), ``density_cc`` (2D where-people-look similarity),
        ``n_tr`` (jointly-valid TRs), and ``coverage`` (their fraction of joined TRs).
    """
    on = left.join(right, on="tr", how="inner", suffix="_r")
    if on.is_empty():
        return {"n_tr": 0.0, "coverage": 0.0}
    lx = on["gaze_x_dva"].to_numpy()
    ly = on["gaze_y_dva"].to_numpy()
    rx = on["gaze_x_dva_r"].to_numpy()
    ry = on["gaze_y_dva_r"].to_numpy()
    # one jointly-valid mask (all four coords finite) so every per-TR metric — r, error,
    # n_tr — is computed over the *same* TR subset and is mutually comparable.
    ok = np.isfinite(lx) & np.isfinite(ly) & np.isfinite(rx) & np.isfinite(ry)
    n_ok = int(ok.sum())
    dx, dy = lx[ok] - rx[ok], ly[ok] - ry[ok]
    euclid = np.sqrt(dx**2 + dy**2)
    return {
        "r_x": _pearson(lx[ok], rx[ok]),
        "r_y": _pearson(ly[ok], ry[ok]),
        "median_euclidean_error_dva": float(np.median(euclid)) if n_ok else float("nan"),
        "rmse_x": float(np.sqrt(np.mean(dx**2))) if n_ok else float("nan"),
        "rmse_y": float(np.sqrt(np.mean(dy**2))) if n_ok else float("nan"),
        "density_cc": _density_cc(np.column_stack([lx, ly]), np.column_stack([rx, ry])),
        "n_tr": float(n_ok),
        "coverage": float(n_ok / on.height),
    }


def baselines(normative: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Construct the mandatory baselines every method must beat.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): center-bias predictor, static-C̄ prior, pretrained-only
    deepMReye. Report *gain over center bias* and *gain over C̄*, not raw r (R10).
    """
    raise NotImplementedError("baselines — see docs/PLAN.md Stage D aim 1 / R10.")


def fuse_sources(
    a_plus: pl.DataFrame | None,
    deepmreye: pl.DataFrame | None,
    *,
    qa: dict[str, float],
) -> tuple[pl.DataFrame, Source]:
    """Fuse available sources into the released trace via the QA-gated cascade.

    Cascade: Tier 1 ``eyelink_inscanner`` (A+) -> Tier 2 ``deepmreye`` -> Tier 3
    ``hybrid``/``drift_corrected`` -> else ``missing``. A silent ``normative_prior``
    fallback is forbidden (docs/data_dictionary.md).

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): implement the cascade + per-TR ``source``/``confidence``
    channels; never average a 1 kHz truth with a 1 Hz estimate except at a hybrid seam.
    """
    raise NotImplementedError("source fusion cascade — see docs/PLAN.md Stage D aim 1.")
