"""Conservative gaze cleaning and group-median deepMReye labels (Nau et al. 2025 style).

The PI's spec and decisions (2026-12-04; docs/stageB_groupmedian.md): remove samples that
are missing (NaN or 0/0 or pupil <= 0), on or beyond the screen edge, faster than an eye
can move, or inside a blink; dilate the union by a dead zone (DMZ) of at least 150 ms on
both sides; set them to NaN and never interpolate; resample to the TR grid keeping a TR
only if MORE than half of its *nominal* samples survive; centre each run; then take the
nanmedian across subjects. The median path, replicated over deepMReye's 10 sub-TR slots,
is the training label. Flicker (``hcpet.quality.flag_biomech_implausible``) is a
per-timepoint diagnostic unless ``ConservativeParams.flicker_mode`` opts into a mask.

Everything here is pure numpy/polars on arrays and tables. HCP ``.asc`` I/O lives in
:func:`hcpet.eyelink.clean_conservative_run`.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl
from jaxtyping import Bool, Float, Int
from numpy import ndarray as Array
from scipy.ndimage import binary_dilation
from scipy.signal import savgol_filter
from scipy.stats import rankdata

from hcpet.config import ConservativeParams
from hcpet.geometry import ScreenGeometry
from hcpet.quality import blink_mask_from_intervals, flag_biomech_implausible

# --- sample level ------------------------------------------------------------------


def reindex_to_grid(
    time_ms: Float[Array, " n"],
    values: dict[str, Float[Array, " n"]],
    *,
    sampling_rate_hz: float,
) -> tuple[Float[Array, " m"], dict[str, Float[Array, " m"]]]:
    """Place samples on a complete ``t0, t0 + 1/sr, ...`` grid; absent rows become NaN.

    A row the tracker never wrote is missing data, so it must count against a TR's
    nominal sample total and be visible to the DMZ dilation.

    Raises
    ------
    ValueError
        If ``time_ms`` is empty or not strictly increasing on the sample grid.
    """
    t = np.asarray(time_ms, dtype=np.float64)
    if t.size == 0:
        raise ValueError("no samples")
    step = 1000.0 / sampling_rate_hz
    idx = np.rint((t - t[0]) / step).astype(np.int64)
    if np.any(np.diff(idx) <= 0):
        raise ValueError("time_ms must be strictly increasing on the 1/sr grid")
    n = int(idx[-1]) + 1
    grid = t[0] + step * np.arange(n, dtype=np.float64)
    out: dict[str, Float[Array, " m"]] = {}
    for key, v in values.items():
        col = np.full(n, np.nan)
        col[idx] = np.asarray(v, dtype=np.float64)
        out[key] = col
    return grid, out


def missing_mask(
    x_px: Float[Array, " n"], y_px: Float[Array, " n"], pupil: Float[Array, " n"]
) -> Bool[Array, " n"]:
    """Tracker loss: non-finite x or y, both exactly 0, or pupil not > 0 (incl. NaN)."""
    x = np.asarray(x_px, dtype=np.float64)
    y = np.asarray(y_px, dtype=np.float64)
    p = np.asarray(pupil, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(x) | ~np.isfinite(y) | ((x == 0) & (y == 0)) | ~(p > 0)


def edge_mask_px(
    x_px: Float[Array, " n"],
    y_px: Float[Array, " n"],
    *,
    width_px: int,
    height_px: int,
    inclusive: bool = True,
) -> Bool[Array, " n"]:
    """Finite samples on (``inclusive``) or beyond the screen edge, in raw EyeLink pixels.

    Valid pixel indices are ``0 .. W-1``; "on the edge" is index 0 or W-1 (likewise y).
    Tested on the raw, un-recentred pixels so the test is model-free.
    """
    x = np.asarray(x_px, dtype=np.float64)
    y = np.asarray(y_px, dtype=np.float64)
    xmax, ymax = width_px - 1, height_px - 1
    with np.errstate(invalid="ignore"):
        if inclusive:
            out = (x <= 0) | (x >= xmax) | (y <= 0) | (y >= ymax)
        else:
            out = (x < 0) | (x > xmax) | (y < 0) | (y > ymax)
    return out & np.isfinite(x) & np.isfinite(y)


def sg_window_samples(sampling_rate_hz: float, window_ms: float, polyorder: int = 2) -> int:
    """Odd Savitzky-Golay window length for ``window_ms`` (11 at 1 kHz, 5 at 500 Hz)."""
    w = round(window_ms * sampling_rate_hz / 1000.0)
    if w % 2 == 0:
        w -= 1
    return max(w, polyorder + 1 + polyorder % 2)


def speed_sg(
    x_dva: Float[Array, " n"],
    y_dva: Float[Array, " n"],
    *,
    sampling_rate_hz: float,
    window_ms: float = 11.0,
    polyorder: int = 2,
) -> Float[Array, " n"]:
    """2-D gaze speed (deg/s) from a Savitzky-Golay first derivative.

    A sample whose window touches a NaN gets NaN speed (it is never flagged; it lies
    within half a window of a removed sample, so the DMZ removes it anyway).
    """
    x = np.asarray(x_dva, dtype=np.float64)
    y = np.asarray(y_dva, dtype=np.float64)
    w = sg_window_samples(sampling_rate_hz, window_ms, polyorder)
    nan = ~(np.isfinite(x) & np.isfinite(y))
    if x.size < w:
        return np.full(x.size, np.nan)
    dt = 1.0 / sampling_rate_hz
    vx = savgol_filter(np.where(nan, 0.0, x), w, polyorder, deriv=1, delta=dt, mode="interp")
    vy = savgol_filter(np.where(nan, 0.0, y), w, polyorder, deriv=1, delta=dt, mode="interp")
    speed = np.hypot(vx, vy)
    touched = binary_dilation(nan, structure=np.ones(w, dtype=bool)) if nan.any() else nan
    speed[touched] = np.nan
    return speed


def speed_mask(speed_deg_s: Float[Array, " n"], *, max_speed_deg_s: float) -> Bool[Array, " n"]:
    """Samples faster than the physiological ceiling (NaN speed is never flagged)."""
    s = np.asarray(speed_deg_s, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.isfinite(s) & (s > max_speed_deg_s)


def dmz(mask: Bool[Array, " n"], *, sampling_rate_hz: float, dmz_ms: float) -> Bool[Array, " n"]:
    """Dilate a removal mask by ``dmz_ms`` on both sides (on a complete sample grid)."""
    m = np.asarray(mask, dtype=bool)
    pad = round(dmz_ms * sampling_rate_hz / 1000.0)
    if pad <= 0 or not m.any():
        return m.copy()
    return binary_dilation(m, structure=np.ones(2 * pad + 1, dtype=bool))


@dataclass(frozen=True, slots=True)
class ConservativeTrace:
    """One run, on a complete sample grid, after the conservative clean.

    ``x_dva``/``y_dva`` are screen-centred dva (+y up), *not* recentred, NaN wherever
    ``removed``. The reason masks are pre-DMZ and may overlap; ``flicker`` is a
    diagnostic and only enters ``removed`` when ``flicker_mode == "sample"``.
    """

    time_ms: Float[Array, " n"]
    x_dva: Float[Array, " n"]
    y_dva: Float[Array, " n"]
    missing: Bool[Array, " n"]
    edge: Bool[Array, " n"]
    blink: Bool[Array, " n"]
    speed: Bool[Array, " n"]
    flicker: Bool[Array, " n"]
    removed: Bool[Array, " n"]

    @property
    def removed_fraction(self) -> float:
        return float(self.removed.mean()) if self.removed.size else 0.0


def clean_conservative(
    time_ms: Float[Array, " n"],
    x_px: Float[Array, " n"],
    y_px: Float[Array, " n"],
    pupil: Float[Array, " n"],
    *,
    sampling_rate_hz: float,
    geometry: ScreenGeometry,
    blink_intervals: list[tuple[float, float]],
    params: ConservativeParams | None = None,
) -> ConservativeTrace:
    """The PI's conservative clean of one whole recording (before any TR crop).

    missing | edge | blink -> NaN; 2-D SG speed on the survivors; union | speed
    (| flicker if ``flicker_mode == "sample"``) -> +-DMZ -> NaN. No interpolation, no
    recentring. ``flicker_mode == "tr"`` acts later, per TR.
    """
    params = params or ConservativeParams()
    sr = float(sampling_rate_hz)
    t, cols = reindex_to_grid(time_ms, {"x": x_px, "y": y_px, "p": pupil}, sampling_rate_hz=sr)
    x, y, p = cols["x"], cols["y"], cols["p"]
    missing = missing_mask(x, y, p)
    edge = (
        edge_mask_px(
            x,
            y,
            width_px=geometry.width_px,
            height_px=geometry.height_px,
            inclusive=params.edge_inclusive,
        )
        & ~missing
    )
    blink = blink_mask_from_intervals(t, blink_intervals, 0.0, 0.0)
    bad = missing | edge | blink
    x_dva, y_dva = geometry.pix2dva(x, y)
    x_dva = np.where(bad, np.nan, x_dva)
    y_dva = np.where(bad, np.nan, y_dva)
    speed = speed_mask(
        speed_sg(x_dva, y_dva, sampling_rate_hz=sr, window_ms=params.speed_window_ms),
        max_speed_deg_s=params.max_speed_deg_s,
    )
    flicker = flag_biomech_implausible(x_dva, y_dva, sampling_rate_hz=sr) & ~bad
    union = bad | speed
    if params.flicker_mode == "sample":
        union = union | flicker
    removed = dmz(union, sampling_rate_hz=sr, dmz_ms=params.dmz_ms)
    return ConservativeTrace(
        time_ms=t,
        x_dva=np.where(removed, np.nan, x_dva),
        y_dva=np.where(removed, np.nan, y_dva),
        missing=missing,
        edge=edge,
        blink=blink,
        speed=speed,
        flicker=flicker,
        removed=removed,
    )


# --- TR level ----------------------------------------------------------------------


def nominal_samples(sampling_rate_hz: float, tr_s: float = 1.0) -> int:
    """Samples a full TR should hold (1000 at 1 kHz, 500 at 500 Hz)."""
    return round(sampling_rate_hz * tr_s)


def tr_windows(
    time_ms: Float[Array, " n"],
    tr_onsets_ms: Float[Array, " n_tr"],
    *,
    tr_ms: float = 1000.0,
) -> Int[Array, "n_tr 2"]:
    """Half-open sample index windows ``[i0, i1)`` per TR.

    TR k spans ``[onset_k, min(onset_{k+1}, onset_k + tr_ms))``: the scanner marker opens
    it and it never exceeds one TR, so the last TR cannot swallow the recording tail and
    a dropped marker cannot merge two TRs.
    """
    t = np.asarray(time_ms, dtype=np.float64)
    on = np.asarray(tr_onsets_ms, dtype=np.float64)
    nxt = np.append(on[1:], np.inf)
    end = np.minimum(nxt, on + tr_ms)
    i0 = np.searchsorted(t, on, side="left")
    i1 = np.searchsorted(t, end, side="left")
    return np.stack([i0, i1], axis=1).astype(np.int64)


@dataclass(frozen=True, slots=True)
class TrGrid:
    """The TR onsets of one run and where they came from.

    ``mode`` is ``"markers"`` (every ``TRIALID 1..n_tr`` present: the markers are used),
    ``"fitted"`` (some missing: ``a + (k-1) tr_clock_ms``, ``a`` the median over the markers
    present), or ``"none"`` (no marker in range, the fit is off by more than the
    tolerance, or fitting is disabled). ``onset_ms`` is NaN where a TR has no onset.
    ``resid_max_ms`` is the largest |marker - grid| over the markers present (NaN for
    ``"markers"``).
    """

    onset_ms: Float[Array, " n_tr"]
    mode: str
    n_markers: int
    resid_max_ms: float


def tr_grid(
    trialid: Int[Array, " m"],
    onset_ms: Float[Array, " m"],
    *,
    n_tr: int,
    fit: bool = True,
    tr_clock_ms: float = 1000.058,
    resid_max_ms: float = 100.0,
) -> TrGrid:
    """TR onsets from the ``TRIALID`` markers, fitted to a fixed-rate grid if incomplete.

    The markers are stamped by the stimulus PC on display frames (their spacing is
    quantised at ~16.7 ms: 967 / 983 / 1000 / 1017 / 1033 ms), so each marker sits up to
    ~35 ms off the scanner's TR; a grid with the measured TR length is as accurate. With
    one marker the error is that marker's jitter plus the slope spread over the run
    (+-0.03 ms x 900 TRs, ~27 ms).
    """
    tid = np.asarray(trialid, dtype=np.int64)
    on = np.asarray(onset_ms, dtype=np.float64)
    keep = (tid >= 1) & (tid <= n_tr)
    tid, on = tid[keep], on[keep]
    onsets = np.full(n_tr, np.nan)
    if tid.size == n_tr:
        onsets[tid - 1] = on
        return TrGrid(onsets, "markers", n_tr, float("nan"))
    if not fit or tid.size == 0:
        onsets[tid - 1] = on
        return TrGrid(onsets, "none", int(tid.size), float("nan"))
    a = float(np.median(on - (tid - 1) * tr_clock_ms))
    grid = a + np.arange(n_tr) * tr_clock_ms
    resid = float(np.max(np.abs(on - grid[tid - 1])))
    if resid > resid_max_ms:
        onsets[tid - 1] = on
        return TrGrid(onsets, "none", int(tid.size), resid)
    return TrGrid(grid, "fitted", int(tid.size), resid)


def tr_count(mask: Bool[Array, " n"], windows: Int[Array, "n_tr 2"]) -> Int[Array, " n_tr"]:
    """Number of ``True`` samples inside each TR window."""
    c = np.concatenate([[0], np.cumsum(np.asarray(mask, dtype=bool), dtype=np.int64)])
    return c[windows[:, 1]] - c[windows[:, 0]]


def to_tr_grid_strict(
    x: Float[Array, " n"],
    y: Float[Array, " n"],
    windows: Int[Array, "n_tr 2"],
    *,
    nominal: int,
    min_valid_fraction: float = 0.5,
) -> tuple[Float[Array, "n_tr 2"], Float[Array, " n_tr"]]:
    """Per-TR median gaze, NaN unless ``n_valid > min_valid_fraction * nominal``.

    Strictly more than the fraction (PI, 2026-12-04: "only those TRs with over 50%
    signal"). The denominator is the *nominal* sample count, so rows the tracker never
    wrote count as invalid. Returns ``(path, valid_fraction)``, ``valid_fraction``
    clipped to 1.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(ya)
    n_valid = tr_count(valid, windows)
    path = np.full((windows.shape[0], 2), np.nan)
    for k in np.flatnonzero(n_valid > min_valid_fraction * nominal):
        i0, i1 = windows[k]
        v = valid[i0:i1]
        path[k, 0] = np.median(xa[i0:i1][v])
        path[k, 1] = np.median(ya[i0:i1][v])
    return path, np.minimum(n_valid / nominal, 1.0)


def drop_flicker_trs(
    path: Float[Array, "n_tr 2"], flicker_fraction: Float[Array, " n_tr"], *, max_fraction: float
) -> tuple[Float[Array, "n_tr 2"], Bool[Array, " n_tr"]]:
    """``flicker_mode == "tr"``: NaN every TR whose flicker fraction exceeds ``max_fraction``.

    Returns ``(path, dropped)``; ``dropped`` marks TRs that were finite and are now NaN.
    """
    p = np.asarray(path, dtype=np.float64).copy()
    with np.errstate(invalid="ignore"):
        over = np.asarray(flicker_fraction, dtype=np.float64) > max_fraction
    dropped = over & np.all(np.isfinite(p), axis=1)
    p[over] = np.nan
    return p, dropped


def center_run(path: Float[Array, "n_tr 2"]) -> tuple[Float[Array, "n_tr 2"], Float[Array, " 2"]]:
    """Subtract the run's per-axis median over finite TRs. Returns ``(centred, offset)``."""
    p = np.asarray(path, dtype=np.float64)
    ok = np.all(np.isfinite(p), axis=1)
    if not ok.any():
        return p.copy(), np.full(2, np.nan)
    offset = np.median(p[ok], axis=0)
    return p - offset, offset


# --- across subjects ---------------------------------------------------------------


def _nanmedian_quiet(a: Float[Array, "..."], axis: int) -> Float[Array, "..."]:
    """``np.nanmedian`` without the all-NaN-slice RuntimeWarning (an expected case here)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


@dataclass(frozen=True, slots=True)
class GroupMedian:
    """Across-subject per-TR median path, with its support and spread."""

    median: Float[Array, "n_tr 2"]
    n_contrib: Int[Array, " n_tr"]
    mad: Float[Array, "n_tr 2"]


def group_median_path(stack: Float[Array, "n_sub n_tr 2"], *, min_contrib: int) -> GroupMedian:
    """Marginal per-axis nanmedian across subjects; NaN where < ``min_contrib`` contribute.

    A subject contributes to a TR only if both axes are finite there. ``mad`` is the
    per-axis median absolute deviation about the median.
    """
    s = np.asarray(stack, dtype=np.float64)
    ok = np.all(np.isfinite(s), axis=2)
    s = np.where(ok[..., None], s, np.nan)
    n = ok.sum(axis=0).astype(np.int64)
    med = _nanmedian_quiet(s, axis=0)
    mad = _nanmedian_quiet(np.abs(s - med[None]), axis=0)
    low = n < min_contrib
    med[low] = np.nan
    mad[low] = np.nan
    return GroupMedian(median=med, n_contrib=n, mad=mad)


def replicate_label(
    path: Float[Array, "n_tr 2"], *, subtr_samples: int = 10
) -> Float[Array, "n_tr subtr 2"]:
    """deepMReye label ``[n_TR, subtr, 2]`` float32: each TR value in every sub-TR slot.

    A TR with either axis NaN becomes all-NaN, so deepMReye drops it whole.
    """
    p = np.asarray(path, dtype=np.float64).copy()
    p[~np.all(np.isfinite(p), axis=1)] = np.nan
    return np.repeat(p[:, None, :], subtr_samples, axis=1).astype(np.float32)


def linear_detrend_finite(path: Float[Array, "n_tr 2"]) -> Float[Array, "n_tr 2"]:
    """Remove a per-axis least-squares line fitted on finite TRs."""
    p = np.asarray(path, dtype=np.float64).copy()
    ok = np.all(np.isfinite(p), axis=1)
    if ok.sum() < 2:
        return p
    t = np.arange(p.shape[0], dtype=np.float64)
    for a in range(2):
        slope, icept = np.polyfit(t[ok], p[ok, a], 1)
        p[:, a] -= slope * t + icept
    return p


def centre_path(
    path: Float[Array, "n_tr 2"], *, method: str
) -> tuple[Float[Array, "n_tr 2"], Float[Array, " 2"]]:
    """Per-run centring (``ConservativeParams.centring``): ``"median"`` subtracts the
    per-axis median; ``"detrend"`` first removes a linear trend, then the median.

    Returns ``(centred, offset)``; ``offset`` is the median of the (detrended) path.

    Raises
    ------
    ValueError
        If ``method`` is neither ``"median"`` nor ``"detrend"``.
    """
    if method == "median":
        return center_run(path)
    if method == "detrend":
        return center_run(linear_detrend_finite(path))
    raise ValueError(f"unknown centring method {method!r}")


# --- run level ---------------------------------------------------------------------


def pearson_finite(
    a: Float[Array, " n"], b: Float[Array, " n"], mask: Bool[Array, " n"], *, min_n: int
) -> float:
    """Pearson r over ``mask`` TRs where both are finite; NaN below ``min_n`` or if constant."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return float("nan")
    a_, b_ = a[ok], b[ok]
    if np.std(a_) == 0 or np.std(b_) == 0:
        return float("nan")
    return float(np.corrcoef(a_, b_)[0, 1])


def spearman_finite(
    a: Float[Array, " n"], b: Float[Array, " n"], mask: Bool[Array, " n"], *, min_n: int
) -> float:
    """Spearman rank correlation over ``mask`` where both are finite (NaN as in Pearson)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return float("nan")
    ra = rankdata(a[ok])
    rb = rankdata(b[ok])
    return pearson_finite(ra, rb, np.ones(ra.size, dtype=bool), min_n=min_n)


def binned_median(
    x: Float[Array, " n"], y: Float[Array, " n"], *, edges: Float[Array, " k"]
) -> tuple[Float[Array, " k_1"], Int[Array, " k_1"]]:
    """Median of ``y`` per ``x`` bin (``[e_i, e_i+1)``, last bin closed) and its count.

    Pairs with a non-finite ``x`` or ``y`` are ignored; an empty bin has a NaN median.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    e = np.asarray(edges, dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya) & (xa >= e[0]) & (xa <= e[-1])
    idx = np.clip(np.searchsorted(e, xa[ok], side="right") - 1, 0, e.size - 2)
    med = np.full(e.size - 1, np.nan)
    n = np.bincount(idx, minlength=e.size - 1).astype(np.int64)
    for k in np.flatnonzero(n):
        med[k] = float(np.median(ya[ok][idx == k]))
    return med, n


def classify_truth(
    qa: pl.DataFrame,
    good_runs: set[str],
    *,
    params: ConservativeParams,
    recovered_good: set[str] | frozenset[str] = frozenset(),
) -> pl.DataFrame:
    """Add ``recovered``, ``good``, ``truth`` and ``contributor`` to the per-run QA table.

    ``qa`` needs ``subject, movie, error, usable, frac_tr_valid``; ``good_runs`` holds
    ``"<subject>_<MOVIE>"`` of the GOOD-tier runs, ``recovered_good`` those graded GOOD
    only after the HTARGET parser fix and the fitted TR grid (counted as GOOD iff
    ``include_recovered``). A run is ground ``truth`` if it cleaned without error and
    passed the clock/marker gates, and (``truth_pool == "good"``) is GOOD-tier. It
    *contributes* to the group median if it is truth and kept at least
    ``contrib_min_tr_frac`` of its TRs.
    """
    ok = (pl.col("error").fill_null("") == "") & pl.col("usable").fill_null(False)
    key = pl.concat_str("subject", "movie", separator="_")
    recovered = key.is_in(sorted(recovered_good))
    good = key.is_in(sorted(good_runs))
    if params.include_recovered:
        good = good | recovered
    in_pool = pl.col("good") if params.truth_pool == "good" else pl.lit(True)
    return (
        qa.with_columns(recovered.alias("recovered"), good.alias("good"))
        .with_columns((ok & in_pool).alias("truth"))
        .with_columns(
            (
                pl.col("truth")
                & (pl.col("frac_tr_valid").fill_null(0.0) >= params.contrib_min_tr_frac)
            ).alias("contributor")
        )
    )
