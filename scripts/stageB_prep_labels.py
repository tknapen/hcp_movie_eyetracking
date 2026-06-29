"""Stage B smoke-test prep (analysis env): build deepMReye labels for the GOOD cohort.

Reads ``data/generated/smoke_cohort.csv`` (subject,movie), runs Stage A on each run
(parse+align+clean), and writes the ``[n_TR, 10, 2]`` dva label tensor to
``data/generated/stageB_smoke/<sub>_<movie>.labels.npy`` (+ the cleaned trace parquet). Also
prints the VOLUME-EPI paths to preprocess next (in the deepmreye env). The labels are the
high-quality in-scanner EyeLink gaze — the *calibration/training target* for deepMReye.

    uv run python scripts/stageB_prep_labels.py
"""

from pathlib import Path

import numpy as np
import polars as pl

from hcpet.config import load_project_config
from hcpet.deepmreye import gaze_to_label_tensor
from hcpet.eyelink import clean, parse_and_align

OUT = Path("data/generated/stageB_smoke")
# movie key -> (run dir, MOV tag, n_tr)
MOVIES = {
    "MOVIE1": ("tfMRI_MOVIE1_AP", "MOV1", 921),
    "MOVIE2": ("tfMRI_MOVIE2_PA", "MOV2", 918),
    "MOVIE3": ("tfMRI_MOVIE3_PA", "MOV3", 915),
    "MOVIE4": ("tfMRI_MOVIE4_AP", "MOV4", 901),
}


def main() -> int:
    root = load_project_config().paths.hcp_raw_root
    cohort = pl.read_csv("data/generated/smoke_cohort.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    epis = []
    for row in cohort.iter_rows(named=True):
        subj, movie = str(row["subject"]), row["movie"]
        run_dir, mov, n_tr = MOVIES[movie]
        base = f"{subj}_7T_{run_dir}"  # EPI/SBRef basename, e.g. 100610_7T_tfMRI_MOVIE2_PA
        asc = (
            root
            / subj
            / "unprocessed"
            / "7T"
            / run_dir
            / "LINKED_DATA"
            / "EYETRACKER"
            / f"{subj}_7T_{mov}_eyetrack.asc"
        )
        aligned = parse_and_align(asc, n_tr_expected=n_tr)
        cleaned = clean(aligned)
        labels = gaze_to_label_tensor(cleaned.trace, n_tr)  # [n_TR,10,2] dva, +y up
        tag = f"{subj}_{movie}"
        np.save(OUT / f"{tag}.labels.npy", labels)
        cleaned.trace.write_parquet(OUT / f"{tag}.trace.parquet")
        finite = np.isfinite(labels).all(-1).any(-1).mean()
        print(
            f"{tag}: labels {labels.shape}  finite-TRs={finite:.2f}  valid={cleaned.valid_fraction:.2f}"
        )
        epis.append(str(root / subj / "unprocessed" / "7T" / run_dir / f"{base}.nii.gz"))
    (OUT / "epis.txt").write_text("\n".join(epis) + "\n")
    print(f"\n{len(epis)} EPIs to preprocess -> {OUT / 'epis.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
