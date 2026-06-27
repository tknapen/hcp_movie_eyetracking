"""Per-movie clip / REST / validation-clip timeline.

A shared upstream dependency for Stages A, C, and D: a per-movie segment table
(clip onsets, ~20 s REST text screens, the repeated validation clip) on the canonical
1 Hz (TR) movie clock. Built once here so the stages don't re-invent it inconsistently
(docs/PLAN.md, Stage 0c).
"""

from pathlib import Path

import polars as pl

from hcpet.gaze import Segment, clip_label

# Per-TR segment table columns.
SEGMENT_COLUMNS = ("tr", "time_s", "segment", "clip_index")


def build_segment_table(movie: str, n_tr: int, *, cut_list: Path | None = None) -> pl.DataFrame:
    """Build the per-TR segment table for one HCP movie run.

    Parameters
    ----------
    movie : str
        Movie key, e.g. ``"MOVIE3_CC2"``.
    n_tr : int
        Number of TRs in the run (921/918/915/901).
    cut_list : Path, optional
        Published HCP clip on/off table. If ``None``, raises (the cut list is required).

    Returns
    -------
    polars.DataFrame
        One row per TR with columns ``(tr, time_s, segment, clip_index)``.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): parse the published HCP cut list into per-TR
    ``clip_<k>`` / ``rest`` / ``validation_clip`` labels (TR = 1 s, so ``time_s == tr``),
    then verify boundaries empirically via group-ISC drops at rest onsets.
    See :func:`hcpet.segments.verify_boundaries`.
    """
    raise NotImplementedError(
        "movie cut-list parsing — see docs/PLAN.md Stage 0c. "
        f"(movie={movie}, n_tr={n_tr}, cut_list={cut_list})"
    )


def verify_boundaries(segments: pl.DataFrame, group_gaze: pl.DataFrame) -> dict[str, float]:
    """Empirically verify clip/REST boundaries via group gaze-ISC drops.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): confirm ISC drops at each ``rest`` onset and that the
    ``validation_clip`` repeats, returning per-boundary confidence.
    """
    raise NotImplementedError("boundary verification — see docs/PLAN.md Stage 0c.")


__all__ = ["SEGMENT_COLUMNS", "Segment", "build_segment_table", "clip_label", "verify_boundaries"]
