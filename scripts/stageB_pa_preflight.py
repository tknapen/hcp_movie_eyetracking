"""Fieldmap-coverage pre-flight for the PA corrected-on-corrected experiment (analysis env).

For every unique (subject, movie) in the frozen stageB_pa cohort, checks that the three
topup inputs exist under the HCP raw root: SpinEchoFieldMap_PA, SpinEchoFieldMap_AP, and
the PA movie EPI. Writes data/generated/stageB_pa_corr/preflight_fieldmaps.csv and prints
a summary. Run BEFORE committing ~8 h of topup — many misses would shrink the corrected
arm below the baseline's training set and bias the comparison.

    uv run python scripts/stageB_pa_preflight.py
"""

import csv
import os
import sys
from pathlib import Path


def tank_root() -> Path:
    """Old lab-server /tank vs the VU cluster mount of the same storage."""
    tank = Path(os.environ.get("HCPET_TANK", "/tank"))
    return tank if tank.is_dir() else Path("/research/FGB-CognitivePsychology-Knapen")


def main() -> int:
    root = tank_root() / "shared/2021/visual/HCP_movie_unprocessed"
    cohort = Path("data/generated/stageB_pa/cohort.csv")
    if not cohort.is_file():
        print(f"FATAL: {cohort} missing (the frozen stageB_pa cohort)")
        return 1
    out = Path("data/generated/stageB_pa_corr")
    out.mkdir(parents=True, exist_ok=True)

    runs = sorted({(r["subject"], r["movie"]) for r in csv.DictReader(cohort.open())})
    rows = []
    for subj, movie in runs:
        d = root / subj / "unprocessed" / "7T" / f"tfMRI_{movie}_PA"
        rows.append(
            {
                "subject": subj,
                "movie": movie,
                "fmap_pa": (d / f"{subj}_7T_SpinEchoFieldMap_PA.nii.gz").is_file(),
                "fmap_ap": (d / f"{subj}_7T_SpinEchoFieldMap_AP.nii.gz").is_file(),
                "epi": (d / f"{subj}_7T_tfMRI_{movie}_PA.nii.gz").is_file(),
            }
        )

    csv_path = out / "preflight_fieldmaps.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["subject", "movie", "fmap_pa", "fmap_ap", "epi"])
        w.writeheader()
        w.writerows(rows)

    missing = [r for r in rows if not (r["fmap_pa"] and r["fmap_ap"] and r["epi"])]
    print(f"raw root: {root}")
    print(f"cohort runs: {len(rows)} | complete topup inputs: {len(rows) - len(missing)}")
    for r in missing:
        gaps = [k for k in ("fmap_pa", "fmap_ap", "epi") if not r[k]]
        print(f"  MISSING {r['subject']} {r['movie']}: {', '.join(gaps)}")
    print(f"-> {csv_path}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
