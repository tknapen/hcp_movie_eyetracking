"""Per-run quality of the conservatively cleaned eye-tracking: drift, jitter, decay.

For the PI's data-quality report on the in-scanner ``.asc`` data (2026-12-05: "a full
report on in scanner asc data quality with things like drifts"). Everything works on the
per-TR paths of :mod:`hcpet.conservative` (dva, NaN where a TR was rejected):

- **Rest-block drift**: the HCP runs interleave movie clips with rest blocks of a blank
  screen, where gaze returns to the centre. The median *uncentred* gaze of each rest block,
  over the run, traces the slow drift of the eye-tracker calibration (head motion in the
  coil, pupil-size shifts) independently of the movie.
- **Residual drift**: the run's centred path minus the group median, smoothed over minutes:
  how far the run wanders from where everyone else looks, slowly.
- **Jitter**: the TR-to-TR change of that residual: fast, non-shared noise.
- **Validity trend**: does the fraction of valid samples decay over the run?

Slopes are in dva (or fraction) per 10 minutes. Pure numpy.
"""

import numpy as np
from jaxtyping import Bool, Float
from numpy import ndarray as Array

PER_10MIN = 600.0  # TRs of 1 s in 10 minutes


def rest_blocks(segment: list[str] | np.ndarray, *, label: str = "rest") -> list[tuple[int, int]]:
    """``[start, stop)`` TR spans of the contiguous runs of ``label``."""
    s = np.asarray(segment) == label
    edges = np.flatnonzero(np.diff(np.r_[0, s.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _slope(t: np.ndarray, v: np.ndarray, min_n: int) -> float:
    ok = np.isfinite(t) & np.isfinite(v)
    if ok.sum() < min_n or np.ptp(t[ok]) == 0:
        return float("nan")
    return float(np.polyfit(t[ok], v[ok], 1)[0]) * PER_10MIN


def rest_drift(
    path: Float[Array, "n_tr 2"],
    blocks: list[tuple[int, int]],
    *,
    skip: int = 3,
    min_valid: int = 5,
) -> dict[str, float | int | np.ndarray]:
    """Drift of the rest-block fixation position over the run.

    ``path`` is the UNCENTRED per-TR gaze. Each block's first ``skip`` TRs are dropped (the
    eyes are still returning from the movie); a block counts if ``min_valid`` TRs remain.
    Returns ``n_blocks``, ``block_tr`` (mid TR) and ``block_xy`` ([n, 2] medians), and per
    axis ``slope_{x,y}`` (dva / 10 min, >= 3 blocks), ``range_{x,y}`` (max - min of the
    block medians, >= 2 blocks) and ``first_last_{x,y}`` (last minus first block).
    """
    p = np.asarray(path, dtype=np.float64)
    mids, meds = [], []
    for a, b in blocks:
        seg = p[a + skip : b]
        ok = np.isfinite(seg).all(axis=1)
        if ok.sum() >= min_valid:
            mids.append((a + skip + b - 1) / 2.0)
            meds.append(np.median(seg[ok], axis=0))
    t = np.array(mids, dtype=np.float64)
    xy = np.array(meds, dtype=np.float64).reshape(-1, 2)
    out: dict[str, float | int | np.ndarray] = {"n_blocks": len(t), "block_tr": t, "block_xy": xy}
    for k, ax in enumerate("xy"):
        v = xy[:, k]
        out[f"slope_{ax}"] = _slope(t, v, 3)
        out[f"range_{ax}"] = float(np.ptp(v)) if v.size >= 2 else float("nan")
        out[f"first_last_{ax}"] = float(v[-1] - v[0]) if v.size >= 2 else float("nan")
    return out


def rolling_nanmedian(x: Float[Array, " n"], window: int, *, min_frac: float = 0.5) -> np.ndarray:
    """Centred running median ignoring NaN; NaN where < ``min_frac`` of the window is finite."""
    x = np.asarray(x, dtype=np.float64)
    h = window // 2
    pad = np.r_[np.full(h, np.nan), x, np.full(h, np.nan)]
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * h + 1)
    n_ok = np.isfinite(win).sum(axis=1)
    out = np.full(x.size, np.nan)
    keep = n_ok >= min_frac * (2 * h + 1)
    if keep.any():
        out[keep] = np.nanmedian(win[keep], axis=1)
    return out


def residual_drift(
    own: Float[Array, "n_tr 2"],
    ref: Float[Array, "n_tr 2"],
    mask: Bool[Array, " n_tr"],
    *,
    window: int = 121,
) -> dict[str, float]:
    """Slow and fast deviation of a run from a reference path, over ``mask`` TRs.

    ``resid = own - ref`` (both centred). Per axis: ``drift_range_{x,y}`` (5th-95th
    percentile span of the ``window``-TR running median of the residual: slow wandering),
    ``drift_slope_{x,y}`` (dva / 10 min of the residual) and ``jitter_{x,y}`` (median
    absolute TR-to-TR change of the residual: fast noise; both TRs finite and in ``mask``).
    """
    r = np.asarray(own, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    r = np.where(m[:, None], r, np.nan)
    t = np.arange(r.shape[0], dtype=np.float64)
    out: dict[str, float] = {}
    for k, ax in enumerate("xy"):
        slow = rolling_nanmedian(r[:, k], window)
        fin = slow[np.isfinite(slow)]
        out[f"drift_range_{ax}"] = (
            float(np.percentile(fin, 95) - np.percentile(fin, 5))
            if fin.size >= 10
            else float("nan")
        )
        out[f"drift_slope_{ax}"] = _slope(t, r[:, k], 100)
        d = np.abs(np.diff(r[:, k]))
        d = d[np.isfinite(d)]
        out[f"jitter_{ax}"] = float(np.median(d)) if d.size >= 50 else float("nan")
    return out


def valid_trend(valid_fraction: Float[Array, " n_tr"]) -> dict[str, float]:
    """``slope`` (fraction / 10 min), ``first_quarter`` and ``last_quarter`` mean validity."""
    v = np.asarray(valid_fraction, dtype=np.float64)
    q = max(v.size // 4, 1)
    with np.errstate(invalid="ignore"):
        return {
            "valid_slope": _slope(np.arange(v.size, dtype=np.float64), v, 10),
            "valid_first_quarter": float(np.nanmean(v[:q]))
            if np.isfinite(v[:q]).any()
            else float("nan"),
            "valid_last_quarter": float(np.nanmean(v[-q:]))
            if np.isfinite(v[-q:]).any()
            else float("nan"),
        }
