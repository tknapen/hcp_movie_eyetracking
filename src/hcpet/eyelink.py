"""Stage A — in-scanner HCP EyeLink pipeline.

Parse the HCP ``*_eyetrack.asc`` (the usable ~50%), align to fMRI via ``TRIALID``,
clean (blink/loss/flicker/drift -> dva), and aggregate onto the 1 Hz TR grid — the
inputs the downstream usability table and deepMReye labels are built from. Standardizes
on ``pymovements`` (``cili`` dropped); biomechanical flicker handling lives in
:mod:`hcpet.quality`. See docs/PLAN.md Stage A for the full design and QA thresholds.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import structlog

from hcpet.errors import AlignmentError
from hcpet.geometry import ScreenGeometry
from hcpet.io import read_asc
from hcpet.quality import FlickerParams, clean_dva_trace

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
        Whether the marker spacing is within tolerance of 1000 ms.
    """

    samples: pl.DataFrame
    events: pl.DataFrame
    sampling_rate_hz: float
    n_trials: int
    median_tr_ms: float
    clock_ok: bool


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

    t0_ms = float(onset_ms[0])
    sr = float(rec.header.sampling_rate_hz or 1000.0)
    aligned = (
        samples.with_columns(
            (pl.col("trialid") - 1).alias("tr"),  # TRIALID is 1-based -> 0-based movie TR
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


def compute_qa(trace: pl.DataFrame, *, normative: pl.DataFrame | None = None) -> dict[str, float]:
    """Compute per-run QA metrics (the basis for the 3-tier usability label).

    Parameters
    ----------
    trace : polars.DataFrame
        A cleaned 1 kHz trace (from :func:`clean`).
    normative : polars.DataFrame, optional
        Stage-C C̄ on the TR grid; if given, ``corr_to_normative`` (x and y) is computed
        — the discriminating GOOD metric. Deferred when absent.

    Returns
    -------
    dict of float
        ``valid_fraction``, ``interpolated_fraction``, ``blink_fraction``,
        ``flicker_fraction``, and (if ``normative`` given) ``corr_to_normative_x/y``.

    Notes
    -----
    The full 3-tier label and ``configs/qa.yaml`` thresholds (on-screen fraction, clock
    fit, etc.) are applied by the Stage-A driver; this returns the raw metrics.
    TODO(tknapen, 2026-06): wire ``corr_to_normative`` once Stage C C̄ exists.
    """
    valid = trace["valid"].to_numpy()
    metrics = {
        "valid_fraction": float(valid.mean()) if valid.size else 0.0,
        "interpolated_fraction": float(trace["is_interpolated"].to_numpy().mean())
        if trace.height
        else 0.0,
        "blink_fraction": float(trace["is_blink"].to_numpy().mean()) if trace.height else 0.0,
        "flicker_fraction": float(trace["is_flicker"].to_numpy().mean()) if trace.height else 0.0,
    }
    if normative is not None:
        tr_grid = to_tr_grid(trace, n_tr=normative.height)
        for axis in ("x", "y"):
            a = tr_grid[f"gaze_{axis}_dva"].to_numpy()
            b = normative[f"gaze_{axis}_dva"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            metrics[f"corr_to_normative_{axis}"] = (
                float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")
            )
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
