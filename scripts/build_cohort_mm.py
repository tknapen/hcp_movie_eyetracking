"""Build the multi-movie training cohort (analysis env).

Leave-SUBJECT-out so a held-out subject's runs never leak into training. From the GOOD run_table:
~15% of GOOD subjects (deterministic) -> heldout_good (all their runs, all movies), the rest ->
train. The 8 no-EyeLink salvage subjects (MOVIE2) are re-tested for the salvage question. Writes
data/generated/stageB_mm/cohort_mm.csv (subject, movie, direction, role).

    uv run python scripts/build_cohort_mm.py
"""

from pathlib import Path

import polars as pl

OUT = Path("data/generated/stageB_mm")
DIR = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
SALVAGE = ["102311", "128935", "130518", "131217", "145834", "146937", "150423", "169343"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    good = pl.read_csv("results/dashboard/run_table.csv").filter(pl.col("tier") == "good")
    subjects = sorted({str(s) for s in good["subject"].to_list()})
    heldout = {
        s for i, s in enumerate(subjects) if i % 7 == 3
    }  # deterministic ~14% leave-subject-out
    rows = []
    for r in good.iter_rows(named=True):
        subj, mv = str(r["subject"]), r["movie"]
        if mv not in DIR:
            continue
        rows.append(
            {
                "subject": subj,
                "movie": mv,
                "direction": DIR[mv],
                "role": "heldout_good" if subj in heldout else "train",
            }
        )
    # re-test the same no-EyeLink subjects on MOVIE2
    rows.extend(
        {"subject": s, "movie": "MOVIE2", "direction": "PA", "role": "salvage_noeyelink"}
        for s in SALVAGE
    )
    df = pl.DataFrame(rows)
    df.write_csv(OUT / "cohort_mm.csv")
    n = df.group_by("role").len().sort("role")
    print(f"cohort_mm.csv: {df.height} runs")
    print(n)
    print(f"heldout subjects ({len(heldout)}): {sorted(heldout)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
