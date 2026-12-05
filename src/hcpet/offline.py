"""Stage C — offline binocular replication + normative trace.

Parse the offline EyeLink (21 subjects x 4 runs, HV13-calibrated, binocular), align to the
movie file, and build the per-movie normative "where people look" trace ``C̄`` (the Stage-A
``corr_to_normative`` target + a Stage-D stimulus prior). Also proves HCP<->offline
movie-version alignment via the repeated-validation-clip lag test. See docs/PLAN.md Stage C.

The offline rig has measured geometry (1920x1080, distance 165 cm => the tangent dva
model), so unlike HCP its ``pix2dva`` is fully physical. Cleaning reuses the cohort-
agnostic :func:`hcpet.quality.clean_dva_trace` (same biomechanical flicker handling as
Stage A), so the two direct-eyetracking datasets are processed identically.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import structlog

from hcpet.errors import AlignmentError, HcpetError, InsufficientDataError
from hcpet.eyelink import RunSamples
from hcpet.geometry import ScreenGeometry
from hcpet.io import read_asc
from hcpet.quality import FlickerParams, clean_dva_trace

log = structlog.get_logger()

_OFFLINE_GEOMETRY_YAML = (
    Path(__file__).resolve().parents[2] / "configs" / "geometry" / "offline.yaml"
)
# The movie content onset is the inner movie session's stimulus phase,
# ``start_type-stim_trial-0_phase-1`` — which comes ~25 s AFTER the run starts: a 24 s
# start fixation (``start_duration``) + a 1 s fix-pre (``fix_movie_interval``). The
# earlier ``trial-1_phase-1`` marks the *start fixation*, not the movie, so keying it
# leaves a constant ~25 TR offset vs the in-scanner HCP movie clock. ``phase-2`` of the
# same inner trial marks the movie end (movie_duration s later) — used as a sanity check.
_MOVIE_ONSET_RE = re.compile(r"^MSG\s+(\d+)\s+start_type-stim_trial-0_phase-1\b")
_MOVIE_END_RE = re.compile(r"^MSG\s+(\d+)\s+start_type-stim_trial-0_phase-2\b")
_MOVIE_FILE_RE = re.compile(r"(7T_MOVIE\d_[A-Z]+\d)", re.IGNORECASE)


def offline_geometry() -> ScreenGeometry:
    """The offline rig screen geometry (physical/tangent model, ~81 px/deg)."""
    return ScreenGeometry.from_yaml(_OFFLINE_GEOMETRY_YAML)


def _blink_intervals(events: pl.DataFrame) -> list[tuple[float, float]]:
    """Extract ``(onset_ms, offset_ms)`` pairs for EyeLink blink events."""
    if events.is_empty() or "name" not in events.columns:
        return []
    blinks = events.filter(pl.col("name").str.contains("blink"))
    return list(zip(blinks["onset"].to_list(), blinks["offset"].to_list(), strict=False))


def movie_onset_ms(asc_path: Path, *, expected_duration_s: float | None = None) -> float:
    """EyeLink-clock time (ms) of the **movie content** onset (``stim_trial-0_phase-1``).

    This is the inner movie session's stimulus phase, i.e. *after* the 24 s start fixation
    + 1 s fix-pre — the marker that aligns with the in-scanner HCP movie clock. If the
    movie-end marker (``phase-2``) is present and ``expected_duration_s`` is given, the
    onset→end span is checked against it as an alignment sanity gate.

    Raises
    ------
    AlignmentError
        If the movie-onset marker is absent.
    """
    asc_path = Path(asc_path)
    onset: float | None = None
    end: float | None = None
    with asc_path.open("r", errors="replace") as fh:
        for line in fh:
            if onset is None and (m := _MOVIE_ONSET_RE.match(line)) is not None:
                onset = float(m.group(1))
            elif onset is not None and (m := _MOVIE_END_RE.match(line)) is not None:
                end = float(m.group(1))
                break
    if onset is None:
        raise AlignmentError(f"no movie-onset marker (stim_trial-0_phase-1) in {asc_path}")
    if end is not None and expected_duration_s is not None:
        span_s = (end - onset) / 1000.0
        if abs(span_s - expected_duration_s) > 2.0:
            log.warning(
                "movie_span_off", asc=asc_path.name, span_s=span_s, expected_s=expected_duration_s
            )
    return onset


def movie_for_run(events_tsv: Path) -> str | None:
    """Read which HCP movie a run showed from its exptools2 ``_events.tsv`` ``movie_file``.

    The offline run index does *not* trivially map to MOVIE{N} (e.g. ``run-1`` showed
    ``7T_MOVIE2_HO1``), so the mapping is read from the data rather than assumed
    (docs/PLAN.md Stage C). Returns the movie key (e.g. ``"7T_MOVIE2_HO1"``) or ``None``.
    """
    events_tsv = Path(events_tsv)
    if not events_tsv.is_file():
        return None
    try:
        df = pl.read_csv(events_tsv, separator="\t", infer_schema_length=2000)
    except (OSError, pl.exceptions.PolarsError):
        return None
    if "movie_file" not in df.columns:
        return None
    for val in df["movie_file"].drop_nulls().to_list():
        if (m := _MOVIE_FILE_RE.search(str(val))) is not None:
            return m.group(1).upper()
    return None


@dataclass(frozen=True, slots=True)
class OfflineRun:
    """A cleaned offline run on the movie-second clock.

    Attributes
    ----------
    trace : polars.DataFrame
        Per-sample: ``time_ms``, ``time_s`` (0 at movie onset), ``gaze_x_dva``,
        ``gaze_y_dva``, ``is_blink``, ``is_flicker``, ``is_interpolated``, ``valid``.
    eye : str
        Which eye policy produced it (``left``/``right``/``cyclopean``).
    onset_ms : float
        Movie-onset EyeLink time.
    valid_fraction : float
    flicker_fraction : float
    """

    trace: pl.DataFrame
    eye: str
    onset_ms: float
    valid_fraction: float
    flicker_fraction: float


def salvage_truncated_run(edf_tmp: Path, out_asc: Path) -> Path:
    """Salvage a truncated run (sub-005/sub-010 run-1) and mark it ``partial``.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): run :func:`hcpet.io.edf_to_asc` on the ``.edf.tmp``;
    if no ``END`` line, append a synthetic one; flag the run ``partial``. These are
    NOT cleanly recoverable (docs/PLAN.md, verified fact 5).
    """
    raise NotImplementedError("Stage C salvage — see docs/PLAN.md Stage C.")


def parse_offline(
    asc_path: Path,
    *,
    eye: str = "left",
    movie_duration_s: float | None = None,
    geometry: ScreenGeometry | None = None,
    flicker: FlickerParams | None = None,
) -> OfflineRun:
    """Parse one offline (binocular) ``.asc``, clean it, and align to the movie file.

    Pipeline: pick the eye policy (``left`` — the calibrated active eye — / ``right`` /
    ``cyclopean`` mean) -> ``pix2dva`` with the offline geometry -> the shared
    :func:`hcpet.quality.clean_dva_trace` (blink/loss/flicker) -> reference ``time_s`` to
    the movie-content onset (``start_type-stim_trial-0_phase-1``) and clip to the window.

    Parameters
    ----------
    asc_path : Path
        The offline ``.asc``.
    eye : {"left", "right", "cyclopean"}
        Eye policy (record which was used). ``left`` is the calibrated active eye.
    movie_duration_s : float, optional
        If given, samples are clipped to ``[0, movie_duration_s)`` after onset.
    geometry, flicker
        Overrides (default: offline geometry / default flicker params).

    Returns
    -------
    OfflineRun

    Raises
    ------
    HcpetError
        On an unknown eye policy.
    AlignmentError
        If the movie-onset marker is missing.
    """
    if eye not in ("left", "right", "cyclopean"):
        raise HcpetError(f"unknown eye policy: {eye!r}")
    asc_path = Path(asc_path)
    onset = movie_onset_ms(asc_path, expected_duration_s=movie_duration_s)
    rec = read_asc(asc_path)
    s = rec.samples
    geom = geometry or offline_geometry()

    xl = s["x_px"].to_numpy().astype(np.float64)
    yl = s["y_px"].to_numpy().astype(np.float64)
    if eye == "left":
        x_px, y_px = xl, yl
    else:
        xr = s["x_px_right"].to_numpy().astype(np.float64)
        yr = s["y_px_right"].to_numpy().astype(np.float64)
        if eye == "right":
            x_px, y_px = xr, yr
        else:  # cyclopean: average the eyes (NaN where either is missing)
            x_px, y_px = (xl + xr) / 2.0, (yl + yr) / 2.0

    time_ms = s["time_ms"].to_numpy().astype(np.float64)
    x_dva, y_dva = geom.pix2dva(x_px, y_px)
    cleaned = clean_dva_trace(
        x_dva,
        y_dva,
        time_ms=time_ms,
        sampling_rate_hz=geom.sampling_rate_hz,
        blink_intervals=_blink_intervals(rec.events),
        flicker=flicker,
    )
    trace = pl.DataFrame(
        {
            "time_ms": time_ms,
            "time_s": (time_ms - onset) / 1000.0,
            "gaze_x_dva": cleaned.x_dva,
            "gaze_y_dva": cleaned.y_dva,
            "is_blink": cleaned.is_blink,
            "is_flicker": cleaned.is_flicker,
            "is_interpolated": cleaned.is_interpolated,
            "valid": cleaned.valid,
        }
    ).filter(pl.col("time_s") >= 0.0)
    if movie_duration_s is not None:
        trace = trace.filter(pl.col("time_s") < movie_duration_s)
    return OfflineRun(
        trace=trace,
        eye=eye,
        onset_ms=onset,
        valid_fraction=float(trace["valid"].to_numpy().mean()) if trace.height else 0.0,
        flicker_fraction=float(trace["is_flicker"].to_numpy().mean()) if trace.height else 0.0,
    )


def load_offline_samples(asc_path: Path, *, n_tr: int, eye: str = "left") -> RunSamples:
    """Parse one offline run for the conservative clean, on the HCP TR grid.

    The offline counterpart of :func:`hcpet.eyelink.load_run_samples`, so the PI's
    conservative cleaner (:func:`hcpet.eyelink.clean_run_samples`) runs unchanged on both
    datasets. The offline rig has no scanner: TR ``k`` (1-based) opens ``(k-1) * 1000`` ms
    after the movie-content onset (``start_type-stim_trial-0_phase-1``), which is the HCP
    movie clock at lag 0 (scripts/validate_stages.py). The whole recording is kept, so the
    dead zone sees loss before the movie starts. Screen edges are the full 1920x1080
    display (PI, 2026-12-05: full screen, not the 1536x1080 movie frame), and gaze is
    converted with the rig's physical (tangent) geometry.

    Parameters
    ----------
    asc_path : Path
        The offline binocular ``.asc``.
    n_tr : int
        TRs (= movie seconds) of the HCP run this movie belongs to.
    eye : {"left", "right"}
        Which eye. ``left`` is the calibrated active eye (as for C̄).

    Raises
    ------
    HcpetError
        On an unknown eye.
    AlignmentError
        If the movie-onset marker is missing.
    """
    if eye not in ("left", "right"):
        raise HcpetError(f"unknown eye: {eye!r} (left | right)")
    asc_path = Path(asc_path)
    onset = movie_onset_ms(asc_path, expected_duration_s=float(n_tr))
    rec = read_asc(asc_path)
    s = rec.samples
    sfx = "" if eye == "left" else "_right"
    pupil = s["pupil"]
    if pupil.dtype == pl.List(pl.Float64):
        pupil = pupil.list.get(0 if eye == "left" else 1, null_on_oob=True)
    ev = rec.events
    if not ev.is_empty() and "eye" in ev.columns:
        ev = ev.filter(pl.col("eye") == eye)
    sr = float(rec.header.sampling_rate_hz or offline_geometry().sampling_rate_hz)
    return RunSamples(
        asc=asc_path.name,
        time_ms=s["time_ms"].to_numpy().astype(np.float64),
        x_px=s[f"x_px{sfx}"].to_numpy().astype(np.float64),
        y_px=s[f"y_px{sfx}"].to_numpy().astype(np.float64),
        pupil=pupil.to_numpy().astype(np.float64),
        sampling_rate_hz=sr,
        geometry=offline_geometry(),
        blink_intervals=_blink_intervals(ev),
        trialid=np.arange(1, n_tr + 1, dtype=np.int64),
        onset_ms=onset + 1000.0 * np.arange(n_tr, dtype=np.float64),
    )


def to_second_grid(trace: pl.DataFrame, n_seconds: int) -> pl.DataFrame:
    """Resample a cleaned offline trace onto the 1 Hz movie-second grid (matches the TR grid).

    Per second: median valid gaze x/y (dva), valid fraction. One row per second in
    ``[0, n_seconds)``.
    """
    binned = (
        trace.filter(pl.col("time_s") >= 0)
        .with_columns(pl.col("time_s").floor().cast(pl.Int64).alias("tr"))
        .group_by("tr")
        .agg(
            pl.col("gaze_x_dva").filter(pl.col("valid")).median().alias("gaze_x_dva"),
            pl.col("gaze_y_dva").filter(pl.col("valid")).median().alias("gaze_y_dva"),
            pl.col("valid").mean().alias("valid_fraction"),
        )
    )
    grid = pl.DataFrame({"tr": list(range(n_seconds))}, schema={"tr": pl.Int64})
    return (
        grid.join(binned, on="tr", how="left")
        .with_columns(
            pl.col("tr").cast(pl.Float64).alias("time_s"),
            pl.col("valid_fraction").fill_null(0.0),
        )
        .sort("tr")
    )


def build_normative(traces: list[pl.DataFrame], movie: str) -> pl.DataFrame:
    """Build the per-movie normative trace ``C̄`` (robust group median) + dispersion.

    Parameters
    ----------
    traces : list of polars.DataFrame
        Per-subject 1 Hz grids (from :func:`to_second_grid`) for the same movie.
    movie : str
        Movie key (stored in the result for provenance).

    Returns
    -------
    polars.DataFrame
        ``tr``, ``time_s``, ``gaze_x_dva``/``gaze_y_dva`` (median across subjects),
        ``dispersion_x``/``dispersion_y`` (MAD across subjects), ``n_subjects`` (valid per
        TR), ``movie``.

    Raises
    ------
    InsufficientDataError
        If fewer than two traces are supplied.
    """
    if len(traces) < 2:
        raise InsufficientDataError(f"need >=2 subject traces to build C-bar for {movie}")
    n = min(t.height for t in traces)
    xs = np.vstack([t["gaze_x_dva"].to_numpy()[:n] for t in traces])
    ys = np.vstack([t["gaze_y_dva"].to_numpy()[:n] for t in traces])
    with np.errstate(invalid="ignore"):
        med_x = np.nanmedian(xs, axis=0)
        med_y = np.nanmedian(ys, axis=0)
        mad_x = np.nanmedian(np.abs(xs - med_x), axis=0)
        mad_y = np.nanmedian(np.abs(ys - med_y), axis=0)
    n_subj = np.sum(np.isfinite(xs), axis=0)
    return pl.DataFrame(
        {
            "tr": list(range(n)),
            "time_s": [float(i) for i in range(n)],
            "gaze_x_dva": med_x,
            "gaze_y_dva": med_y,
            "dispersion_x": mad_x,
            "dispersion_y": mad_y,
            "n_subjects": n_subj,
            "movie": [movie] * n,
        }
    )


def stimulus_drivenness_ceiling(traces: list[pl.DataFrame]) -> dict[str, float]:
    """Leave-one-subject-out C-vs-C̄ ceiling (the reference for every X-vs-C̄ metric).

    For each subject, correlate their 1 Hz trace against the group median of the *others*
    (x and y separately); return the mean across subjects. This is the best a per-subject
    trace can do against the normative, so cross-method numbers are reported relative to it.

    Raises
    ------
    InsufficientDataError
        If fewer than three traces are supplied.
    """
    if len(traces) < 3:
        raise InsufficientDataError("need >=3 subject traces for a leave-one-out ceiling")
    n = min(t.height for t in traces)
    xs = np.vstack([t["gaze_x_dva"].to_numpy()[:n] for t in traces])
    ys = np.vstack([t["gaze_y_dva"].to_numpy()[:n] for t in traces])
    r_x: list[float] = []
    r_y: list[float] = []
    for i in range(len(traces)):
        others = np.arange(len(traces)) != i
        for arr, acc in ((xs, r_x), (ys, r_y)):
            with np.errstate(invalid="ignore"):
                ref = np.nanmedian(arr[others], axis=0)
            ok = np.isfinite(arr[i]) & np.isfinite(ref)
            if ok.sum() > 2:
                acc.append(float(np.corrcoef(arr[i][ok], ref[ok])[0, 1]))
    return {
        "ceiling_r_x": float(np.mean(r_x)) if r_x else float("nan"),
        "ceiling_r_y": float(np.mean(r_y)) if r_y else float("nan"),
    }


def alignment_lag_test(
    a_plus: pl.DataFrame, normative: pl.DataFrame, *, max_lag_tr: int = 10
) -> int:
    """Validation-clip lag test gating cross-cohort metrics (peak at lag 0, +/-1 TR).

    Cross-correlates the A+ (HCP) 1 Hz gaze against the offline C̄ over ``+/- max_lag_tr``
    and returns the lag (in TRs) of peak correlation. Stage-C driver asserts ``|lag| <= 1``.
    """
    a = a_plus["gaze_x_dva"].to_numpy()
    b = normative["gaze_x_dva"].to_numpy()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    best_lag, best_r = 0, -np.inf
    for lag in range(-max_lag_tr, max_lag_tr + 1):
        if lag < 0:
            aa, bb = a[-lag:], b[: n + lag]
        else:
            aa, bb = a[: n - lag], b[lag:]
        ok = np.isfinite(aa) & np.isfinite(bb)
        if ok.sum() > 2:
            r = float(np.corrcoef(aa[ok], bb[ok])[0, 1])
            if r > best_r:
                best_r, best_lag = r, lag
    return best_lag
