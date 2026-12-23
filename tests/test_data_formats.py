"""New code does not persist derived data as .npy, .npz or pickle (persisting-data skill).

The files in ``LEGACY`` predate the rule and are exempt by a project override (CLAUDE.md):
finished training results depend on their outputs. The list may only shrink.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNED = re.compile(r"\bnp\.save(z|z_compressed)?\(|\bpickle\.dump\(|\bjoblib\.dump\(")
LEGACY = {
    "scripts/analysis_testretest.py",
    "scripts/build_box_review.py",
    "scripts/build_combined_reference.py",
    "scripts/build_eyelink_traces.py",
    "scripts/build_gaze_reference.py",
    "scripts/build_gm_cv.py",
    "scripts/build_labels_allmovies.py",
    "scripts/stageB_apply_all.py",
    "scripts/stageB_apply_ap.py",
    "scripts/stageB_gm_train.py",
    "scripts/stageB_prep_labels.py",
    "scripts/stageB_prod_prep.py",
    "scripts/stageB_production.py",
    "scripts/stageB_production_mm.py",
    "scripts/sweep_conservative.py",
    "scripts/titrate_offline_target.py",
    "scripts/topup_reextract_predict.py",
    "src/hcpet/deepmreye.py",
}


def writers() -> set[str]:
    files = [f for d in ("src", "scripts", "workflow") for f in (ROOT / d).rglob("*.py")]
    return {
        f.relative_to(ROOT).as_posix()
        for f in files
        if BANNED.search(f.read_text(encoding="utf-8"))
    }


def test_no_new_file_writes_a_banned_format() -> None:
    assert writers() - LEGACY == set(), "save arrays as netCDF and tables as parquet"


def test_migrated_files_leave_the_legacy_list() -> None:
    assert LEGACY - writers() == set(), "remove migrated files from LEGACY"
