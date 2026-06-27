"""The canonical ``GazeTrace`` representation, defined once.

Every stage (A/B/C/D) imports the column spec and enums from here rather than
re-defining them — this is the project's top correctness safeguard
(docs/data_dictionary.md). Traces are stored as Parquet internally and exported to
BIDS BEP020 for release.
"""

from enum import StrEnum
from pathlib import Path

import polars as pl

from hcpet.errors import BIDSValidationError


class Source(StrEnum):
    """Provenance of a (per-TR) gaze value."""

    EYELINK_INSCANNER = "eyelink_inscanner"
    DEEPMREYE = "deepmreye"
    OFFLINE = "offline"
    HYBRID = "hybrid"
    NORMATIVE_PRIOR = "normative_prior"


class Eye(StrEnum):
    """Which eye the trace represents."""

    LEFT = "left"
    RIGHT = "right"
    MONO = "mono"
    CYCLOPEAN = "cyclopean"


class Segment(StrEnum):
    """Per-TR stimulus segment label."""

    REST = "rest"
    VALIDATION_CLIP = "validation_clip"
    # clip segments are "clip_0", "clip_1", ... (see ``clip_label``)


class Version(StrEnum):
    """HCP movie version."""

    PRE = "pre"
    POST = "post"


def clip_label(index: int) -> str:
    """Segment label for the i-th movie clip, e.g. ``clip_3``."""
    return f"clip_{index}"


# Canonical column -> polars dtype. Native (1 kHz) traces add the event-flag columns;
# the TR (1 Hz) trace uses the same names where present. Optional columns may be absent
# for sources that cannot produce them (e.g. deepMReye has no pupil/events).
CANONICAL_DTYPES: dict[str, pl.DataType | type[pl.DataType]] = {
    "tr": pl.Int32,
    "time_s": pl.Float64,
    "gaze_x_dva": pl.Float64,
    "gaze_y_dva": pl.Float64,
    "confidence": pl.Float64,
    "source": pl.Categorical,
    "eye": pl.Categorical,
    "segment": pl.Categorical,
    "version": pl.Categorical,
}
OPTIONAL_DTYPES: dict[str, pl.DataType | type[pl.DataType]] = {
    "pupil": pl.Float64,
    "is_blink": pl.Boolean,
    "is_saccade": pl.Boolean,
    "is_interpolated": pl.Boolean,
}
REQUIRED_COLUMNS: tuple[str, ...] = tuple(CANONICAL_DTYPES)


def validate_gaze_frame(df: pl.DataFrame) -> None:
    """Validate that ``df`` conforms to the canonical schema.

    Parameters
    ----------
    df : polars.DataFrame
        Candidate gaze frame.

    Raises
    ------
    BIDSValidationError
        If a required column is missing or has the wrong dtype.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise BIDSValidationError(f"gaze frame missing required columns: {missing}")
    for col, dtype in CANONICAL_DTYPES.items():
        if df.schema[col] != dtype:
            raise BIDSValidationError(
                f"column '{col}' has dtype {df.schema[col]}, expected {dtype}"
            )


def write_parquet(df: pl.DataFrame, path: Path) -> None:
    """Validate and write a gaze frame to Parquet (the internal interchange format)."""
    validate_gaze_frame(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


def read_parquet(path: Path) -> pl.DataFrame:
    """Read and validate a gaze frame from Parquet."""
    df = pl.read_parquet(path)
    validate_gaze_frame(df)
    return df


def to_bids_physio(df: pl.DataFrame, out_dir: Path, *, entities: dict[str, str]) -> Path:
    """Export a gaze frame to a BIDS BEP020 ``_physio.tsv.gz`` + ``.json`` pair.

    Parameters
    ----------
    df : polars.DataFrame
        A validated gaze frame.
    out_dir : Path
        Destination ``func`` directory.
    entities : dict
        BIDS entities (``sub``, ``task``, ``run``, ``recording``).

    Returns
    -------
    Path
        The written ``.tsv.gz`` path.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): emit columns ``timestamp,x_coordinate,y_coordinate,...``
    and the sidecar (``SamplingFrequency``, ``StartTime``, ``RecordedEye``, ``Columns``,
    ``Sources``) per BEP020; see docs/data_dictionary.md.
    """
    raise NotImplementedError("BIDS BEP020 export — see docs/PLAN.md Stage D aim 1.")
