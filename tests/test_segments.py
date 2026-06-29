"""Movie segment timeline (src/hcpet/segments.py) — synthetic, data-free."""

import polars as pl

from hcpet.segments import (
    _label_segments,
    build_segment_table,
    content_tr_mask,
    verify_boundaries,
)


def test_label_segments_tags_clips_rests_and_validation():
    """A REST/clip/REST/.../validation/REST layout is labelled correctly."""
    total = 918.0
    rests = [(0.0, 20.0), (250.0, 270.0), (520.0, 540.0), (795.0, 815.0), (898.0, 918.0)]
    out = _label_segments(rests, total)
    kinds = [seg for seg, _, _ in out]
    assert kinds == [
        "rest",
        "clip_0",
        "rest",
        "clip_1",
        "rest",
        "clip_2",
        "rest",
        "validation_clip",
        "rest",
    ]
    # the validation clip is the ~83 s final clip (815..898)
    val = next((s, e) for seg, s, e in out if seg == "validation_clip")
    assert abs((val[1] - val[0]) - 83.0) < 1.0


def test_label_segments_no_validation_when_final_clip_not_83s():
    """If the last clip isn't ~83 s, it is a normal clip, not the validation clip."""
    rests = [(0.0, 20.0), (300.0, 320.0)]
    out = _label_segments(rests, 600.0)  # final clip 320..600 = 280 s
    assert not any(seg == "validation_clip" for seg, _, _ in out)
    assert out[-1][0] == "clip_1"


def _write_cutlist(path):
    path.write_text(
        "segment\tonset_s\toffset_s\n"
        "rest\t0.0\t20.0\n"
        "clip_0\t20.0\t250.0\n"
        "rest\t250.0\t270.0\n"
        "validation_clip\t270.0\t353.0\n"
        "rest\t353.0\t373.0\n"
    )


def test_build_segment_table_assigns_per_tr_labels(tmp_path):
    cut = tmp_path / "MOVIEX.tsv"
    _write_cutlist(cut)
    tab = build_segment_table("MOVIEX", 373, cut_list=cut)
    assert tab.height == 373
    assert list(tab.columns) == ["tr", "time_s", "segment", "clip_index"]
    assert tab["segment"][0] == "rest"  # TR 0 midpoint 0.5
    assert tab["segment"][100] == "clip_0"  # midpoint 100.5
    assert tab["clip_index"][100] == 0
    assert tab["segment"][300] == "validation_clip"
    assert tab["clip_index"][300] is None
    # rest TR count = 20 + 20 + 20 = 60
    assert tab.filter(pl.col("segment") == "rest").height == 60


def test_content_tr_mask_excludes_rest(tmp_path):
    cut = tmp_path / "MOVIEX.tsv"
    _write_cutlist(cut)
    tab = build_segment_table("MOVIEX", 373, cut_list=cut)
    with_val = content_tr_mask(tab, include_validation=True)
    without_val = content_tr_mask(tab, include_validation=False)
    assert with_val.sum() == 373 - 60  # everything but rest
    assert without_val.sum() == 373 - 60 - 83  # also drop the 83 s validation clip


def test_verify_boundaries_detects_speed_contrast(tmp_path):
    """The group-median C̄ moves during clips (high speed) and sits still during REST."""
    import numpy as np

    cut = tmp_path / "MOVIEX.tsv"
    _write_cutlist(cut)
    tab = build_segment_table("MOVIEX", 373, cut_list=cut)
    # synthetic C̄: fast stimulus-driven motion during clip/validation, near-still in REST
    seg = tab["segment"].to_list()
    x, y, pos = [], [], 0.0
    for s in seg:
        pos += 1.0 if (s.startswith("clip_") or s == "validation_clip") else 0.02
        x.append(np.sin(pos))
        y.append(np.cos(pos))
    normative = pl.DataFrame({"tr": tab["tr"], "gaze_x_dva": x, "gaze_y_dva": y})
    v = verify_boundaries(tab, normative)
    assert v["separated"] == 1.0
    assert v["speed_ratio"] > 1.5  # clip speed >> rest speed
