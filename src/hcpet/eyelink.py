"""Stage A — in-scanner HCP EyeLink pipeline.

Parse the HCP ``*_eyetrack.asc`` (the usable ~50%), align to fMRI via ``TRIALID``,
clean (blink/loss/flicker/drift -> dva), and aggregate onto the 1 Hz TR grid — the
inputs the downstream usability table and deepMReye labels are built from. Standardizes
on ``pymovements`` (``cili`` dropped); biomechanical flicker handling lives in
:mod:`hcpet.quality`. See docs/PLAN.md Stage A for the full design and QA thresholds.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import polars as pl
import structlog

from hcpet.config import ConservativeParams, QaThresholds
from hcpet.conservative import (
    centre_path,
    clean_conservative,
    drop_flicker_trs,
    nominal_samples,
    to_tr_grid_strict,
    tr_count,
    tr_grid,
    tr_windows,
)
from hcpet.errors import AlignmentError
from hcpet.geometry import ScreenGeometry
from hcpet.io import read_asc
from hcpet.quality import FlickerParams, clean_dva_trace
from hcpet.segments import content_tr_mask


class UsabilityTier(StrEnum):
    """Stage-A 3-tier usability label — the contract defining the deepMReye LSO split."""

    GOOD = "good"  # deepMReye training set
    USABLE_WITH_CARE = "usable_with_care"  # validation only
    UNUSABLE = "unusable"  # -> Stage B fills these in


log = structlog.get_logger()

_HCP_GEOMETRY_YAML = Path(__file__).resolve().parents[2] / "configs" / "geometry" / "hcp.yaml"


def hcp_geometry(
    header_width_px: int | None = None,
    header_height_px: int | None = None,
) -> ScreenGeometry:
    """HCP screen geometry, with the per-file ``DISPLAY_COORDS`` overriding the defaults.

    The angular model (``height_deg``) is preserved; only the pixel resolution is taken
    from the file header (so ``deg_per_px`` rescales if a run used a different resolution).
    """
    geom = ScreenGeometry.from_yaml(_HCP_GEOMETRY_YAML)
    overrides: dict[str, int] = {}
    if header_width_px:
        overrides["width_px"] = header_width_px
    if header_height_px:
        overrides["height_px"] = header_height_px
    return geom.model_copy(update=overrides) if overrides else geom


@dataclass(frozen=True, slots=True)
class AlignedRun:
    """One run's samples mapped onto the TR clock, plus alignment diagnostics.

    Attributes
    ----------
    samples : polars.DataFrame
        Columns ``time_ms``, ``time_s`` (0 at the first TR onset), ``tr`` (0-based movie
        TR index), ``x_px``, ``y_px``, ``pupil``.
    events : polars.DataFrame
        EyeLink events (passed through from the recording, ms timestamps).
    sampling_rate_hz : float
        Detected sample rate.
    n_trials : int
        Number of distinct ``TRIALID`` markers found.
    median_tr_ms : float
        Median spacing between consecutive ``TRIALID`` markers (should be ~1000 ms).
    clock_ok : bool
        Whether the marker spacing is within tolerance of 1000 ms (for a fitted grid: the
        grid fits, and with two or more markers their spacing is within tolerance).
    tr_grid : str
        ``"markers"`` (samples take the forward-filled ``TRIALID``) or ``"fitted"``
        (incomplete markers; samples take the TR of a fitted grid, see
        :func:`hcpet.conservative.tr_grid`).
    """

    samples: pl.DataFrame
    events: pl.DataFrame
    sampling_rate_hz: float
    n_trials: int
    median_tr_ms: float
    clock_ok: bool
    tr_grid: str = "markers"


def ingest(hcp_raw_root: Path, out_dir: Path) -> pl.DataFrame:
    """Discover HCP ``*_eyetrack.asc`` and build a per-run symlink intake.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): glob
    ``{sj}/unprocessed/7T/tfMRI*/LINKED_DATA/EYETRACKER/*_eyetrack.asc``; write a
    symlink intake + ``*_intake.json`` (detected geometry/eye/rate/TR count via
    :func:`hcpet.io.detect_asc_header`); record ``*_eyetrack_summary.csv`` as QA priors.
    """
    raise NotImplementedError("Stage A ingest — see docs/PLAN.md Stage A.")


def parse_and_align(
    asc_path: Path,
    *,
    n_tr_expected: int,
    clock_tol_ms: float = 5.0,
    fit_grid: bool = False,
    tr_clock_ms: float = 1000.058,
    grid_resid_max_ms: float = 100.0,
) -> AlignedRun:
    """Parse one ``.asc`` and map EyeLink samples onto the TR grid via ``TRIALID``.

    The HCP recordings emit one ``TRIALID k`` message per TR (~1000 ms apart). Each
    sample inherits the current ``TRIALID`` (forward-filled), giving its 0-based movie TR
    directly; ``time_s`` is referenced to the first marker. The marker spacing is checked
    against 1000 ms as an alignment sanity gate (a robust replacement for trusting every
    individual marker — gross dropout shows up as a bad median spacing).

    Parameters
    ----------
    asc_path : Path
        The ``.asc`` recording.
    n_tr_expected : int
        Expected number of TRs (configs/project.yaml); samples are clipped to
        ``[0, n_tr_expected)``.
    clock_tol_ms : float
        Tolerance on the median marker spacing vs 1000 ms.
    fit_grid, tr_clock_ms, grid_resid_max_ms
        If ``fit_grid`` and some of the ``n_tr_expected`` markers are missing (49 HCP runs
        carry only ``TRIALID 1``), assign samples to a TR grid fitted to the markers
        present (:func:`hcpet.conservative.tr_grid`). Runs with every marker are unchanged.

    Returns
    -------
    AlignedRun

    Raises
    ------
    AlignmentError
        If no ``TRIALID`` markers are present.
    """
    asc_path = Path(asc_path)
    rec = read_asc(asc_path, trialid=True)
    samples = rec.samples
    if "tr" not in samples.columns or samples["tr"].drop_nulls().is_empty():
        raise AlignmentError(f"no TRIALID markers in {asc_path}")

    samples = samples.with_columns(pl.col("tr").cast(pl.Int64, strict=False).alias("trialid"))
    onsets = (
        samples.drop_nulls("trialid")
        .group_by("trialid")
        .agg(pl.col("time_ms").min().alias("onset_ms"))
        .sort("trialid")
    )
    onset_ms = onsets["onset_ms"].to_numpy()
    n_trials = onsets.height
    median_tr_ms = float(np.median(np.diff(onset_ms))) if n_trials > 1 else float("nan")
    clock_ok = bool(abs(median_tr_ms - 1000.0) <= clock_tol_ms) if n_trials > 1 else False
    if not clock_ok:
        log.warning("clock_off", asc=asc_path.name, median_tr_ms=median_tr_ms, n_trials=n_trials)

    sr = float(rec.header.sampling_rate_hz or 1000.0)
    grid = tr_grid(
        onsets["trialid"].to_numpy(),
        onset_ms,
        n_tr=n_tr_expected,
        fit=fit_grid,
        tr_clock_ms=tr_clock_ms,
        resid_max_ms=grid_resid_max_ms,
    )
    if grid.mode == "fitted":
        t0_ms = float(grid.onset_ms[0])
        clock_ok = n_trials < 2 or bool(abs(median_tr_ms - 1000.0) <= clock_tol_ms)
        tr_expr = ((pl.col("time_ms") - t0_ms) / tr_clock_ms).floor().cast(pl.Int64)
    else:
        t0_ms = float(onset_ms[0])
        tr_expr = pl.col("trialid") - 1  # TRIALID is 1-based -> 0-based movie TR
    aligned = (
        samples.with_columns(
            tr_expr.alias("tr"),
            ((pl.col("time_ms") - t0_ms) / 1000.0).alias("time_s"),
        )
        .filter(pl.col("tr").is_not_null() & (pl.col("tr") >= 0) & (pl.col("tr") < n_tr_expected))
        .select("time_ms", "time_s", "tr", "x_px", "y_px", "pupil")
    )
    return AlignedRun(
        samples=aligned,
        events=rec.events,
        sampling_rate_hz=sr,
        n_trials=n_trials,
        median_tr_ms=median_tr_ms,
        clock_ok=clock_ok,
        tr_grid="fitted" if grid.mode == "fitted" else "markers",
    )


def _blink_intervals(events: pl.DataFrame) -> list[tuple[float, float]]:
    """Extract ``(onset_ms, offset_ms)`` pairs for EyeLink blink events."""
    if events.is_empty() or "name" not in events.columns:
        return []
    blinks = events.filter(pl.col("name").str.contains("blink"))
    return list(zip(blinks["onset"].to_list(), blinks["offset"].to_list(), strict=False))


@dataclass(frozen=True, slots=True)
class CleanResult:
    """Cleaned 1 kHz trace + the masks that produced it."""

    trace: pl.DataFrame
    valid_fraction: float
    flicker_fraction: float
    blink_fraction: float


def clean(
    aligned: AlignedRun,
    *,
    geometry: ScreenGeometry | None = None,
    flicker: FlickerParams | None = None,
    blink_pad_before_ms: float = 100.0,
    blink_pad_after_ms: float = 150.0,
    interp_max_gap_ms: float = 250.0,
) -> CleanResult:
    """px->dva then the shared blink/loss/flicker clean (docs/PLAN.md Stage A "Clean").

    Converts the aligned pixel samples to dva (HCP geometry), then defers to
    :func:`hcpet.quality.clean_dva_trace`: union of EyeLink blink events (padded), tracker
    loss, and biomechanical **flicker** (stricter on the vertical axis) -> interpolation
    of gaps <= ``interp_max_gap_ms`` -> per-run median recentre (drift).

    Returns
    -------
    CleanResult
    """
    geom = geometry or hcp_geometry()
    s = aligned.samples
    time_ms = s["time_ms"].to_numpy().astype(np.float64)
    x_px = s["x_px"].to_numpy().astype(np.float64)
    y_px = s["y_px"].to_numpy().astype(np.float64)

    # dva on the raw trace (NaN preserved) so the flicker detector sees real eye units
    x_dva, y_dva = geom.pix2dva(x_px, y_px)
    cleaned = clean_dva_trace(
        x_dva,
        y_dva,
        time_ms=time_ms,
        sampling_rate_hz=aligned.sampling_rate_hz,
        blink_intervals=_blink_intervals(aligned.events),
        flicker=flicker,
        blink_pad_before_ms=blink_pad_before_ms,
        blink_pad_after_ms=blink_pad_after_ms,
        interp_max_gap_ms=interp_max_gap_ms,
    )
    trace = s.with_columns(
        pl.Series("gaze_x_dva", cleaned.x_dva),
        pl.Series("gaze_y_dva", cleaned.y_dva),
        pl.Series("is_blink", cleaned.is_blink),
        pl.Series("is_flicker", cleaned.is_flicker),
        pl.Series("is_interpolated", cleaned.is_interpolated),
        pl.Series("valid", cleaned.valid),
    ).select(
        "time_ms",
        "time_s",
        "tr",
        "gaze_x_dva",
        "gaze_y_dva",
        "pupil",
        "is_blink",
        "is_flicker",
        "is_interpolated",
        "valid",
    )
    return CleanResult(
        trace=trace,
        valid_fraction=cleaned.valid_fraction,
        flicker_fraction=cleaned.flicker_fraction,
        blink_fraction=cleaned.blink_fraction,
    )


def to_tr_grid(trace: pl.DataFrame, n_tr: int) -> pl.DataFrame:
    """Aggregate the 1 kHz cleaned trace onto the 1 Hz TR grid.

    Per TR: median gaze x/y (dva, over valid samples), valid fraction, blink fraction,
    flicker fraction. One row per TR in ``[0, n_tr)`` (TRs with no valid samples get null
    gaze and ``valid_fraction`` 0).
    """
    per_tr = trace.group_by("tr").agg(
        pl.col("gaze_x_dva").filter(pl.col("valid")).median().alias("gaze_x_dva"),
        pl.col("gaze_y_dva").filter(pl.col("valid")).median().alias("gaze_y_dva"),
        pl.col("valid").mean().alias("valid_fraction"),
        pl.col("is_blink").mean().alias("blink_fraction"),
        pl.col("is_flicker").mean().alias("flicker_fraction"),
    )
    grid = pl.DataFrame({"tr": list(range(n_tr))}, schema={"tr": pl.Int64})
    return (
        grid.join(per_tr, on="tr", how="left")
        .with_columns(
            pl.col("tr").cast(pl.Float64).alias("time_s"),
            pl.col("valid_fraction").fill_null(0.0),
            pl.col("blink_fraction").fill_null(0.0),
            pl.col("flicker_fraction").fill_null(0.0),
        )
        .sort("tr")
    )


def _screen_half_extent_dva(geom: ScreenGeometry) -> tuple[float, float]:
    """Half-width / half-height of the screen in dva (for the on-screen-fraction gate)."""
    cx, cy = geom.width_px / 2.0, geom.height_px / 2.0
    x_edge, _ = geom.pix2dva(np.array([float(geom.width_px)]), np.array([cy]))
    _, y_edge = geom.pix2dva(np.array([cx]), np.array([0.0]))
    return float(abs(x_edge[0])), float(abs(y_edge[0]))


def compute_qa(
    trace: pl.DataFrame,
    *,
    segments: pl.DataFrame | None = None,
    normative: pl.DataFrame | None = None,
    thresholds: QaThresholds | None = None,
    geometry: ScreenGeometry | None = None,
    clock_ok: bool = True,
) -> dict[str, object]:
    """Per-run QA metrics + the 3-tier usability label, on **movie-content TRs only**.

    All fractions are computed over the samples whose TR is a clip / validation-clip TR
    (REST excluded) when ``segments`` is given. ``corr_to_normative`` is the per-TR Pearson
    correlation of this run's 1 Hz gaze against the Stage-C C̄ (x and y separately), over
    content TRs — the discriminating GOOD metric. The label follows :class:`QaThresholds`
    (docs/PLAN.md Stage A): GOOD needs the basic gates *and* ``corr >= corr_good_min`` on
    both axes; USABLE-WITH-CARE needs the basic gates and ``corr >= corr_borderline_min``;
    else UNUSABLE.

    Parameters
    ----------
    trace : polars.DataFrame
        Cleaned 1 kHz trace (from :func:`clean`).
    segments : polars.DataFrame, optional
        Per-TR segment table (:func:`hcpet.segments.build_segment_table`); restricts QA to
        movie-content TRs. If ``None``, all TRs are used.
    normative : polars.DataFrame, optional
        Stage-C C̄ on the 1 Hz grid (``tr``, ``gaze_x_dva``, ``gaze_y_dva``).
    thresholds : QaThresholds, optional
        Gates (default :class:`QaThresholds`).
    geometry : ScreenGeometry, optional
        For the on-screen bound (default HCP geometry).
    clock_ok : bool
        Whether the TRIALID clock fit passed (from :class:`AlignedRun`).

    Returns
    -------
    dict
        ``valid_fraction``, ``interpolated_fraction``, ``on_screen_fraction``,
        ``blink_fraction``, ``flicker_fraction``, ``corr_to_normative_x/y`` (NaN if no
        ``normative``), ``n_content_tr``, ``clock_ok``, and ``tier`` (a
        :class:`UsabilityTier` value).
    """
    thresholds = thresholds or QaThresholds()
    geom = geometry or hcp_geometry()
    half_w, half_h = _screen_half_extent_dva(geom)

    t = trace
    if segments is not None:
        content = segments.filter(content_tr_mask(segments))["tr"]
        t = trace.filter(pl.col("tr").is_in(content))

    valid = t["valid"].to_numpy()
    n = valid.size
    vx = t["gaze_x_dva"].to_numpy()
    vy = t["gaze_y_dva"].to_numpy()
    on_screen = np.isfinite(vx) & np.isfinite(vy) & (np.abs(vx) <= half_w) & (np.abs(vy) <= half_h)
    n_valid = int(valid.sum())
    metrics: dict[str, object] = {
        "valid_fraction": float(valid.mean()) if n else 0.0,
        "interpolated_fraction": float(t["is_interpolated"].to_numpy().mean()) if n else 0.0,
        "on_screen_fraction": float(on_screen.sum() / n_valid) if n_valid else 0.0,
        "blink_fraction": float(t["is_blink"].to_numpy().mean()) if n else 0.0,
        "flicker_fraction": float(t["is_flicker"].to_numpy().mean()) if n else 0.0,
        "n_content_tr": int(t["tr"].n_unique()) if n else 0,
        "clock_ok": bool(clock_ok),
    }

    corr_x = corr_y = float("nan")
    if normative is not None:
        grid = to_tr_grid(trace, n_tr=normative.height)
        if segments is not None:
            keep = segments.filter(content_tr_mask(segments))["tr"]
            grid = grid.filter(pl.col("tr").is_in(keep))
            nrm = normative.filter(pl.col("tr").is_in(keep))
        else:
            nrm = normative
        for axis, store in (("x", "corr_x"), ("y", "corr_y")):
            a = grid[f"gaze_{axis}_dva"].to_numpy()
            b = nrm[f"gaze_{axis}_dva"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")
            if store == "corr_x":
                corr_x = r
            else:
                corr_y = r
    metrics["corr_to_normative_x"] = corr_x
    metrics["corr_to_normative_y"] = corr_y

    basic_ok = (
        metrics["valid_fraction"] >= thresholds.valid_fraction_min
        and metrics["interpolated_fraction"] <= thresholds.interpolated_fraction_max
        and metrics["on_screen_fraction"] >= thresholds.on_screen_fraction_min
        and clock_ok
    )
    # both axes must reach the threshold; a NaN axis (no overlap) cannot qualify as GOOD
    corr_min = (
        min(corr_x, corr_y) if (np.isfinite(corr_x) and np.isfinite(corr_y)) else float("nan")
    )
    if basic_ok and np.isfinite(corr_min) and corr_min >= thresholds.corr_good_min:
        tier = UsabilityTier.GOOD
    elif basic_ok and np.isfinite(corr_min) and corr_min >= thresholds.corr_borderline_min:
        tier = UsabilityTier.USABLE_WITH_CARE
    else:
        tier = UsabilityTier.UNUSABLE
    metrics["tier"] = tier
    return metrics


def process_run(
    asc_path: Path,
    *,
    n_tr_expected: int,
) -> tuple[AlignedRun, CleanResult, pl.DataFrame]:
    """Convenience: parse+align -> clean -> TR grid for one HCP run."""
    aligned = parse_and_align(asc_path, n_tr_expected=n_tr_expected)
    cleaned = clean(aligned)
    grid = to_tr_grid(cleaned.trace, n_tr=n_tr_expected)
    return aligned, cleaned, grid


# --- conservative clean for group-median training (docs/stageB_groupmedian.md) ------


@dataclass(frozen=True, slots=True)
class RunSamples:
    """One parsed HCP recording: everything the conservative clean needs, parsed once.

    The whole recording (including the ~94 s before ``TRIALID 1``), the per-file screen
    geometry, the EyeLink blink events and the ``TRIALID`` onsets (sorted, 1-based).
    """

    asc: str
    time_ms: np.ndarray
    x_px: np.ndarray
    y_px: np.ndarray
    pupil: np.ndarray
    sampling_rate_hz: float
    geometry: ScreenGeometry
    blink_intervals: list[tuple[float, float]]
    trialid: np.ndarray
    onset_ms: np.ndarray


@dataclass(frozen=True, slots=True)
class ConservativeRun:
    """One HCP run after the conservative clean: the per-TR table and run-level QA.

    ``per_tr`` columns: ``tr`` (Int32), ``gaze_x_dva``/``gaze_y_dva`` (uncentred),
    ``gaze_x_dva_c``/``gaze_y_dva_c`` (centred by ``params.centring``), ``valid_fraction``
    (of the nominal samples), the per-reason fractions ``missing``/``edge``/``blink``/
    ``speed``/``dmz``/``flicker`` (``dmz`` = removed only by the dilation) and
    ``flicker_dropped`` (the TR was dropped by ``flicker_mode == "tr"``).
    """

    per_tr: pl.DataFrame
    qa: dict[str, float | int | bool | str]


def trialid_onsets(samples: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """``(trialid, onset_ms)`` per ``TRIALID`` marker, sorted by trialid (1-based)."""
    onsets = (
        samples.with_columns(pl.col("tr").cast(pl.Int64, strict=False).alias("trialid"))
        .drop_nulls("trialid")
        .group_by("trialid")
        .agg(pl.col("time_ms").min().alias("onset_ms"))
        .sort("trialid")
    )
    return (
        onsets["trialid"].to_numpy().astype(np.int64),
        onsets["onset_ms"].to_numpy().astype(np.float64),
    )


def load_run_samples(asc_path: Path) -> RunSamples:
    """Parse one HCP ``.asc`` for the conservative clean (the slow step; do it once).

    Raises
    ------
    AlignmentError
        If the file has no ``TRIALID`` marker or a sampling rate other than 500/1000 Hz.
    """
    asc_path = Path(asc_path)
    rec = read_asc(asc_path, trialid=True)
    s = rec.samples
    if "tr" not in s.columns or s["tr"].drop_nulls().is_empty():
        raise AlignmentError(f"no TRIALID markers in {asc_path}")
    sr = float(rec.header.sampling_rate_hz or 0.0)
    if sr not in (500.0, 1000.0):
        raise AlignmentError(f"unexpected sampling rate {sr} Hz in {asc_path}")
    trialid, onset_ms = trialid_onsets(s)
    return RunSamples(
        asc=asc_path.name,
        time_ms=s["time_ms"].to_numpy().astype(np.float64),
        x_px=s["x_px"].to_numpy().astype(np.float64),
        y_px=s["y_px"].to_numpy().astype(np.float64),
        pupil=s["pupil"].to_numpy().astype(np.float64),
        sampling_rate_hz=sr,
        geometry=hcp_geometry(rec.header.display_width_px, rec.header.display_height_px),
        blink_intervals=_blink_intervals(rec.events),
        trialid=trialid,
        onset_ms=onset_ms,
    )


def clean_run_samples(
    samples: RunSamples,
    *,
    n_tr: int,
    params: ConservativeParams | None = None,
    tr_s: float = 1.0,
) -> ConservativeRun:
    """Clean a parsed recording with ``params`` and bin it to ``n_tr`` TRs.

    Masking happens on the whole recording before the TR crop, so the DMZ sees loss
    before TR 0. TR k (0-based) opens at ``TRIALID k+1``. If markers are missing and
    ``params.synthetic_tr_grid``, the TRs follow a grid fitted to the markers present
    (:func:`hcpet.conservative.tr_grid`); otherwise a TR whose marker is absent is all-NaN.
    ``qa["usable"]`` is ``clock_ok and markers_ok`` for a run with every marker, and for a
    fitted grid that the grid fits (and, with two or more markers, ``clock_ok``).
    """
    params = params or ConservativeParams()
    sr = samples.sampling_rate_hz
    onset_ms, trialid = samples.onset_ms, samples.trialid
    median_tr_ms = float(np.median(np.diff(onset_ms))) if onset_ms.size > 1 else float("nan")
    clock_ok = bool(abs(median_tr_ms - 1000.0 * tr_s) <= params.clock_tol_ms)
    grid = tr_grid(
        trialid,
        onset_ms,
        n_tr=n_tr,
        fit=params.synthetic_tr_grid,
        tr_clock_ms=params.tr_clock_ms,
        resid_max_ms=params.grid_resid_max_ms,
    )
    n_markers = grid.n_markers
    markers_ok = grid.mode == "markers"
    usable = (markers_ok and clock_ok) or (grid.mode == "fitted" and (n_markers < 2 or clock_ok))

    trace = clean_conservative(
        samples.time_ms,
        samples.x_px,
        samples.y_px,
        samples.pupil,
        sampling_rate_hz=sr,
        geometry=samples.geometry,
        blink_intervals=samples.blink_intervals,
        params=params,
    )
    nominal = nominal_samples(sr, tr_s)
    windows = np.zeros((n_tr, 2), dtype=np.int64)
    have = np.isfinite(grid.onset_ms)
    windows[have] = tr_windows(trace.time_ms, grid.onset_ms[have], tr_ms=1000.0 * tr_s)

    def frac(mask: np.ndarray) -> np.ndarray:
        return tr_count(mask, windows) / nominal

    path, valid_fraction = to_tr_grid_strict(
        trace.x_dva,
        trace.y_dva,
        windows,
        nominal=nominal,
        min_valid_fraction=params.min_valid_fraction,
    )
    flicker_fraction = frac(trace.flicker)
    dropped = np.zeros(n_tr, dtype=bool)
    if params.flicker_mode == "tr":
        path, dropped = drop_flicker_trs(
            path, flicker_fraction, max_fraction=params.flicker_tr_max_fraction
        )
    centred, offset = centre_path(path, method=params.centring)
    union = trace.missing | trace.edge | trace.blink | trace.speed
    if params.flicker_mode == "sample":
        union = union | trace.flicker

    per_tr = pl.DataFrame(
        {
            "tr": np.arange(n_tr),
            "gaze_x_dva": path[:, 0],
            "gaze_y_dva": path[:, 1],
            "gaze_x_dva_c": centred[:, 0],
            "gaze_y_dva_c": centred[:, 1],
            "valid_fraction": valid_fraction,
            "missing_fraction": frac(trace.missing),
            "edge_fraction": frac(trace.edge),
            "blink_fraction": frac(trace.blink),
            "speed_fraction": frac(trace.speed),
            "dmz_fraction": frac(trace.removed & ~union),
            "flicker_fraction": flicker_fraction,
            "flicker_dropped": dropped,
        },
        schema_overrides={"tr": pl.Int32},
    ).with_columns(pl.col(pl.Float64).fill_nan(None))
    in_tr = tr_count(np.ones(trace.removed.size, dtype=bool), windows).sum()
    qa: dict[str, float | int | bool | str] = {
        "asc": samples.asc,
        "sampling_rate_hz": sr,
        "width_px": samples.geometry.width_px,
        "height_px": samples.geometry.height_px,
        "n_markers": n_markers,
        "median_tr_ms": median_tr_ms,
        "clock_ok": clock_ok,
        "markers_ok": markers_ok,
        "tr_grid": grid.mode,
        "grid_resid_ms": grid.resid_max_ms,
        "usable": usable,
        "removed_fraction_in_tr": float(tr_count(trace.removed, windows).sum() / max(in_tr, 1)),
        "frac_tr_valid": float(np.all(np.isfinite(path), axis=1).mean()),
        "n_tr_flicker_dropped": int(dropped.sum()),
        "offset_x_dva": float(offset[0]),
        "offset_y_dva": float(offset[1]),
    }
    return ConservativeRun(per_tr=per_tr, qa=qa)


def clean_conservative_run(
    asc_path: Path,
    *,
    n_tr: int,
    params: ConservativeParams | None = None,
    tr_s: float = 1.0,
) -> ConservativeRun:
    """Parse one HCP ``.asc``, clean the WHOLE recording conservatively, then bin to TRs.

    ``load_run_samples`` + ``clean_run_samples``; see those for the rules.

    Raises
    ------
    AlignmentError
        If the file has no ``TRIALID`` marker or a sampling rate other than 500/1000 Hz.
    """
    return clean_run_samples(load_run_samples(asc_path), n_tr=n_tr, params=params, tr_s=tr_s)
