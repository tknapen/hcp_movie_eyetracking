"""Stage D aim 2 — eye-movement confound regressors.

Build TR-resolution nuisance regressors (gaze x/y, speed, saccade-rate, blink, pupil)
from the richest available source per subject, and quantify their effect on movie-driven
analyses (ISC / connectivity / encoding). See docs/PLAN.md Stage D aim 2.
"""

import polars as pl


def build_nuisance_regressors(trace: pl.DataFrame, *, source: str) -> pl.DataFrame:
    """Build the per-TR nuisance design from a fused gaze trace.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): gaze x/y + speed always; saccade-rate/blink/pupil from
    A/C where available; for deepMReye-only subjects, a coarse per-TR gaze-velocity proxy
    (validated against true saccade rate on A+). Pupil only within-run z-scored.
    """
    raise NotImplementedError("nuisance regressors — see docs/PLAN.md Stage D aim 2.")


def delta_isc(bold, *, with_nuisance, without_nuisance) -> dict[str, float]:
    """Quantify ISC change after eye-movement regression (the MVP fMRI result).

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): CIFTI grayordinates; localize confounded regions
    (early visual, MT, FEF). The cleanest single defensible result (docs/PLAN.md MVP).
    """
    raise NotImplementedError("delta-ISC analysis — see docs/PLAN.md Stage D aim 2.")
