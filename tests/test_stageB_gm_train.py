"""Pure parts of scripts/stageB_gm_train.py (the deepmreye-env trainer).

The script imports TensorFlow/deepMReye only inside main(), so its module level loads in
the analysis env and the paper's settings can be pinned here.
"""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "stageB_gm_train", Path(__file__).resolve().parents[1] / "scripts" / "stageB_gm_train.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
train = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train)


def test_arm_a_is_the_nau_2025_recipe():
    a = train.ARMS["A"]
    assert (a["epochs"], a["steps"], a["lr"], a["dropout_rate"]) == (1, 5000, 2e-6, 0.0)
    assert a["augment"] == [[5, 5, 5], 5, 0.2]  # rotation must be a length-3 sequence
    assert a["decay"] is False
    assert train.BATCH == 8


def test_pretrained_arm_never_fits():
    assert train.ARMS["pretrained"]["steps"] == 0


def test_only_trace_a_is_trained():
    assert train.TRACE == "A"  # PI, 2026-12-05: train on the in-scanner GOOD median only


def test_run_lists_and_out_dir_follow_the_cv_layout(tmp_path):
    tr, tst = train.run_lists(tmp_path, 1, "3")
    assert tr == tmp_path / "train_runs" / "seed1" / "fold3_all.csv"
    assert tst == tmp_path / "test_runs" / "seed1" / "fold3.csv"
    assert train.run_lists(tmp_path, 0, "all") == (tmp_path / "train_runs" / "all_all.csv", None)
    assert train.out_dir(tmp_path, "A", "", 0, "2") == tmp_path / "A_all_A" / "seed0" / "fold2"
    assert train.out_dir(tmp_path, "pretrained", "x", 0, "2") == (
        tmp_path / "pretrained_x" / "seed0" / "fold2"
    )


def test_load_runs_rejects_missing_columns(tmp_path):
    p = tmp_path / "runs.csv"
    p.write_text("subject,movie,encoding,box\n100610,MOVIE1,AP,/x.p\n")
    with pytest.raises(SystemExit, match="missing columns"):
        train.load_runs(p)
    p.write_text("subject,movie,encoding,box,label\n")
    with pytest.raises(SystemExit, match="no runs"):
        train.load_runs(p)
    p.write_text("subject,movie,encoding,box,label\n100610,MOVIE1,AP,/x.p,/y.npy\n")
    assert train.load_runs(p)[0]["label"] == "/y.npy"
