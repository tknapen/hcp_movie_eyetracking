"""The canonical ``GazeTrace`` representation, defined once.

Every stage (A/B/C/D) imports the column spec and enums from here rather than
re-defining them — this is the project's top correctness safeguard
(docs/data_dictionary.md). Traces are stored as Parquet internally and exported to
BIDS BEP020 for release.
"""

import gzip
import json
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


#: BEP020 physio column order. ``timestamp`` first, then the eye-tracking channels; the
#: provenance channels (source/confidence/segment) ride along so every sample is auditable.
PHYSIO_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "x_coordinate",
    "y_coordinate",
    "confidence",
    "source",
    "segment",
)
#: Internal canonical name -> BEP020 column name.
_PHYSIO_RENAME = {
    "time_s": "timestamp",
    "gaze_x_dva": "x_coordinate",
    "gaze_y_dva": "y_coordinate",
}


def bids_basename(entities: dict[str, str]) -> str:
    """``sub-100610_task-movie2_recording-gaze1Hz`` style stem from BIDS entities.

    Entities are emitted in BIDS order; unknown keys are appended in the order given so
    callers can add e.g. ``desc``.
    """
    order = ["sub", "ses", "task", "acq", "dir", "run", "recording", "desc"]
    known = [f"{k}-{entities[k]}" for k in order if k in entities]
    extra = [f"{k}-{v}" for k, v in entities.items() if k not in order]
    if not known and not extra:
        raise BIDSValidationError("no BIDS entities given")
    return "_".join(known + extra)


def to_bids_physio(
    df: pl.DataFrame,
    out_dir: Path,
    *,
    entities: dict[str, str],
    sampling_frequency: float = 1.0,
    start_time: float = 0.0,
    recorded_eye: str = Eye.MONO.value,
    metadata: dict | None = None,
) -> Path:
    """Export a gaze frame to a BIDS BEP020 ``_physio.tsv.gz`` + ``.json`` pair.

    Parameters
    ----------
    df : polars.DataFrame
        A validated gaze frame (see :func:`validate_gaze_frame`).
    out_dir : Path
        Destination ``func`` directory; created if absent.
    entities : dict
        BIDS entities, e.g. ``{"sub": "100610", "task": "movie2", "recording": "gaze1Hz"}``.
    sampling_frequency : float
        Samples per second — 1.0 for the TR grid, 1000.0 for a native EyeLink trace.
    start_time : float
        Seconds between the first fMRI volume and the first sample (BEP020 ``StartTime``).
    recorded_eye : str
        One of :class:`Eye`.
    metadata : dict, optional
        Extra sidecar keys (pipeline version, model hash, QA thresholds, ...). Merged last,
        so callers can override any default.

    Returns
    -------
    Path
        The written ``.tsv.gz`` path.

    Notes
    -----
    Gaze is released in **degrees of visual angle, screen-centred, +y up** — not pixels —
    because that is the only frame comparable across the two cohorts (docs/PLAN.md). The
    sidecar says so explicitly, so downstream users cannot mistake it for pixels. Missing
    samples are written as ``n/a``; BEP020 tsv.gz files are headerless, with the column
    names carried by the sidecar's ``Columns``.
    """
    validate_gaze_frame(df)
    out_dir.mkdir(parents=True, exist_ok=True)

    have = [c for c in _PHYSIO_RENAME if c in df.columns]
    table = df.rename({c: _PHYSIO_RENAME[c] for c in have})
    extra = [
        c for c in ("pupil", "is_blink", "is_saccade", "is_interpolated") if c in table.columns
    ]
    columns = [c for c in PHYSIO_COLUMNS if c in table.columns] + extra
    table = table.select(columns).with_columns(pl.col(pl.Categorical).cast(pl.String))

    stem = bids_basename(entities)
    tsv_path = out_dir / f"{stem}_physio.tsv.gz"
    # gzip explicitly rather than relying on polars' extension handling, which varies by
    # version; mtime=0 keeps the bytes reproducible for a given frame.
    body = table.write_csv(separator="\t", include_header=False, null_value="n/a")
    with gzip.GzipFile(tsv_path, "wb", mtime=0) as fh:
        fh.write(body.encode())

    sidecar: dict = {
        "SamplingFrequency": sampling_frequency,
        "StartTime": start_time,
        "Columns": columns,
        "RecordedEye": recorded_eye,
        "PhysioType": "eyetrack",
        "x_coordinate": {
            "Description": "Horizontal gaze position, screen-centred (positive = right).",
            "Units": "degrees of visual angle",
        },
        "y_coordinate": {
            "Description": "Vertical gaze position, screen-centred (positive = up).",
            "Units": "degrees of visual angle",
        },
        "confidence": {
            "Description": (
                "Per-sample confidence. For deepMReye this is the model's own predicted "
                "error (lower = more confident); for EyeLink it is the valid-sample fraction."
            )
        },
        "source": {
            "Description": "Provenance of the sample.",
            "Levels": {s.value: s.name.replace("_", " ").lower() for s in Source},
        },
        "segment": {"Description": "Stimulus segment: clip_<i>, rest, or validation_clip."},
    }
    sidecar.update(metadata or {})
    (out_dir / f"{stem}_physio.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return tsv_path
