"""Canonical GazeTrace schema validation + Parquet round-trip + BEP020 export."""

import gzip
import json

import polars as pl
import pytest

from hcpet.errors import BIDSValidationError
from hcpet.gaze import (
    Segment,
    Source,
    bids_basename,
    clip_label,
    read_parquet,
    to_bids_physio,
    validate_gaze_frame,
    write_parquet,
)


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


def test_bids_basename_orders_entities():
    stem = bids_basename({"recording": "gaze1Hz", "sub": "100610", "task": "movie2"})
    assert stem == "sub-100610_task-movie2_recording-gaze1Hz"


def test_bids_basename_requires_entities():
    with pytest.raises(BIDSValidationError, match="no BIDS entities"):
        bids_basename({})


def test_to_bids_physio_writes_pair_and_sidecar(tmp_path, valid_gaze_frame):
    out = to_bids_physio(
        valid_gaze_frame,
        tmp_path / "func",
        entities={"sub": "100610", "task": "movie2", "recording": "gaze1Hz"},
        metadata={"PipelineVersion": "test"},
    )
    assert out.name == "sub-100610_task-movie2_recording-gaze1Hz_physio.tsv.gz"
    sidecar = json.loads(
        out.with_name(out.name.replace("_physio.tsv.gz", "_physio.json")).read_text()
    )
    # BEP020 essentials
    assert sidecar["SamplingFrequency"] == 1.0
    assert sidecar["Columns"][:3] == ["timestamp", "x_coordinate", "y_coordinate"]
    assert sidecar["x_coordinate"]["Units"] == "degrees of visual angle"
    assert sidecar["PipelineVersion"] == "test"  # caller metadata is merged
    # headerless tsv.gz whose row count and column count match the frame + Columns
    body = gzip.decompress(out.read_bytes()).decode().strip().split("\n")
    assert len(body) == valid_gaze_frame.height
    assert len(body[0].split("\t")) == len(sidecar["Columns"])


def test_to_bids_physio_writes_missing_as_na(tmp_path, valid_gaze_frame):
    frame = valid_gaze_frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(None)
        .otherwise(pl.col("gaze_x_dva"))
        .alias("gaze_x_dva")
    )
    out = to_bids_physio(frame, tmp_path / "func", entities={"sub": "1", "task": "movie1"})
    first = gzip.decompress(out.read_bytes()).decode().split("\n")[0].split("\t")
    assert first[1] == "n/a"


def test_to_bids_physio_rejects_invalid_frame(tmp_path, valid_gaze_frame):
    with pytest.raises(BIDSValidationError):
        to_bids_physio(valid_gaze_frame.drop("source"), tmp_path / "func", entities={"sub": "1"})
