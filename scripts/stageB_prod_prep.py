"""Stage B production prep (analysis env): labels for the GOOD cohort + reuse existing masks.

Reads data/generated/stageB_prod/cohort.csv (subject, role in {train, heldout_good,
salvage_noeyelink}), all MOVIE2. For the GOOD roles runs Stage A and writes the
``[n_TR,10,2]`` label + cleaned trace to data/generated/stageB_prod/. Reuses any deepMReye
``mask_*.p`` already computed (stageB_smoke/, stageB_qc/) by symlinking them in, and writes
``epis_todo.txt`` — the VOLUME EPIs still needing preprocessing (deepmreye env, next).

    uv run python scripts/stageB_prod_prep.py
"""

from pathlib import Path

import numpy as np
import polars as pl

from hcpet.config import load_project_config
from hcpet.deepmreye import gaze_to_label_tensor
from hcpet.eyelink import clean, parse_and_align

PROD = Path("data/generated/stageB_prod")
REUSE_DIRS = [Path("data/generated/stageB_smoke"), Path("data/generated/stageB_qc")]
RUN_DIR, MOV, N_TR = "tfMRI_MOVIE2_PA", "MOV2", 918  # this cohort is MOVIE2


def main() -> int:
    root = load_project_config().paths.hcp_raw_root
    cohort = pl.read_csv(PROD / "cohort.csv")
    todo = []
    for row in cohort.iter_rows(named=True):
        subj, role = str(row["subject"]), row["role"]
        base = f"{subj}_7T_{RUN_DIR}"
        # GOOD roles: build the EyeLink label (training target / accuracy reference)
        if role in ("train", "heldout_good"):
            asc = (
                root
                / subj
                / "unprocessed"
                / "7T"
                / RUN_DIR
                / "LINKED_DATA"
                / "EYETRACKER"
                / f"{subj}_7T_{MOV}_eyetrack.asc"
            )
            cleaned = clean(parse_and_align(asc, n_tr_expected=N_TR))
            np.save(PROD / f"{subj}_MOVIE2.labels.npy", gaze_to_label_tensor(cleaned.trace, N_TR))
            cleaned.trace.write_parquet(PROD / f"{subj}_MOVIE2.trace.parquet")
        # reuse an existing mask if we already computed it, else queue the EPI
        mask = PROD / f"mask_{base}.p"
        if not mask.exists():
            found = next(
                (d / f"mask_{base}.p" for d in REUSE_DIRS if (d / f"mask_{base}.p").is_file()), None
            )
            if found:
                mask.symlink_to(found.resolve())
            else:
                todo.append(str(root / subj / "unprocessed" / "7T" / RUN_DIR / f"{base}.nii.gz"))
        print(f"  {subj} [{role}]  mask={'yes' if mask.exists() else 'TODO'}", flush=True)
    (PROD / "epis_todo.txt").write_text("\n".join(todo) + ("\n" if todo else ""))
    print(
        f"\nmasks reused: {cohort.height - len(todo)} | EPIs to preprocess: {len(todo)} -> {PROD / 'epis_todo.txt'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
