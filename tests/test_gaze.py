"""Canonical GazeTrace schema validation + Parquet round-trip."""

import polars as pl
import pytest

from hcpet.errors import BIDSValidationError
from hcpet.gaze import Segment, Source, clip_label, read_parquet, validate_gaze_frame, write_parquet


def test_valid_frame_passes(valid_gaze_frame):
    validate_gaze_frame(valid_gaze_frame)  # should not raise


def test_missing_column_raises(valid_gaze_frame):
    bad = valid_gaze_frame.drop("gaze_x_dva")
    with pytest.raises(BIDSValidationError, match="missing required columns"):
        validate_gaze_frame(bad)


def test_wrong_dtype_raises(valid_gaze_frame):
    bad = valid_gaze_frame.with_columns(pl.col("tr").cast(pl.Float64))
    with pytest.raises(BIDSValidationError, match="dtype"):
        validate_gaze_frame(bad)


def test_parquet_roundtrip(tmp_path, valid_gaze_frame):
    path = tmp_path / "sub-001_run-1_gaze.parquet"
    write_parquet(valid_gaze_frame, path)
    back = read_parquet(path)
    assert back.height == valid_gaze_frame.height
    assert set(back.columns) == set(valid_gaze_frame.columns)


def test_enums_and_labels():
    assert Source.DEEPMREYE == "deepmreye"
    assert Segment.VALIDATION_CLIP == "validation_clip"
    assert clip_label(3) == "clip_3"
