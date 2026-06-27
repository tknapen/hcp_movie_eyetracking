"""Stage C — offline binocular replication + normative trace.

Parse the offline EyeLink (21 subjects x 4 runs, HV13-calibrated), align to the movie
file, and build the per-movie normative "where people look" trace ``C̄`` (the Stage-A
``corr_to_normative`` target + a Stage-D stimulus prior). Also proves HCP<->offline
movie-version alignment via the repeated-validation-clip lag test. See docs/PLAN.md Stage C.
"""

from pathlib import Path

import polars as pl


def salvage_truncated_run(edf_tmp: Path, out_asc: Path) -> Path:
    """Salvage a truncated run (sub-005/sub-010 run-1) and mark it ``partial``.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): run :func:`hcpet.io.edf_to_asc` on the ``.edf.tmp``;
    if no ``END`` line, append a synthetic one; flag the run ``partial``. These are
    NOT cleanly recoverable (docs/PLAN.md, verified fact 5).
    """
    raise NotImplementedError("Stage C salvage — see docs/PLAN.md Stage C.")


def parse_offline(asc_path: Path):
    """Parse one offline (binocular) ``.asc`` and align to the movie file.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): pymovements+hedfpy; eye policy = better eye or
    cyclopean mean (record which); align via ``start_type-stim_..._phase-1`` onset; trim
    the 24 s pre/post fixation; px->dva with the *offline* geometry.
    """
    raise NotImplementedError("Stage C offline parse — see docs/PLAN.md Stage C.")


def build_normative(traces: list[pl.DataFrame], movie: str) -> pl.DataFrame:
    """Build the per-movie normative trace ``C̄`` + inter-subject dispersion.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): robust group median across subjects on the 1 Hz movie
    grid, at native + TR resolution.
    """
    raise NotImplementedError("Stage C normative trace — see docs/PLAN.md Stage C.")


def stimulus_drivenness_ceiling(traces: list[pl.DataFrame]) -> dict[str, float]:
    """Compute the C-vs-C̄ leave-one-subject-out ceiling for cross-method metrics.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): every X-vs-C̄ number is reported relative to this.
    """
    raise NotImplementedError("Stage C ceiling — see docs/PLAN.md Stage C.")


def alignment_lag_test(a_plus: pl.DataFrame, normative: pl.DataFrame) -> int:
    """Validation-clip lag test gating all cross-cohort metrics (peak at lag 0, +/-1 TR).

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): cross-correlate A+ vs C̄ on the validation clip; raise
    :class:`hcpet.errors.AlignmentError` if the peak lag exceeds +/-1 TR.
    """
    raise NotImplementedError("Stage C alignment test — see docs/PLAN.md Stage C/R4.")
