"""Build fully-separate AP-only and PA-only cohorts (analysis env).

Phase-encoding-split pipelines: AP = MOVIE1+MOVIE4, PA = MOVIE2+MOVIE3. Same leave-SUBJECT-out
holdout set is used in both encodings so held-out recovery is comparable within-subject across
encodings. The 8 no-EyeLink salvage subjects are predicted with the matching-encoding model:
their MOVIE1/MOVIE4 runs go in the AP cohort, their MOVIE2 run in the PA cohort. Writes
data/generated/stageB_ap/cohort.csv and data/generated/stageB_pa/cohort.csv.

    uv run python scripts/build_cohort_encoding.py
"""

from pathlib import Path

import polars as pl

DIR = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
ENCODING = {"AP": ["MOVIE1", "MOVIE4"], "PA": ["MOVIE2", "MOVIE3"]}
SALVAGE = ["102311", "128935", "130518", "131217", "145834", "146937", "150423", "169343"]
SALVAGE_MOVIES = {
    "AP": ["MOVIE1", "MOVIE4"],
    "PA": ["MOVIE2"],
}  # where salvage masks exist/are being built


def main() -> int:
    good = pl.read_csv("results/dashboard/run_table.csv").filter(pl.col("tier") == "good")
    subjects = sorted({str(s) for s in good["subject"].to_list()})
    heldout = {
        s for i, s in enumerate(subjects) if i % 7 == 3
    }  # same leave-subject-out set both encodings
    for enc, movies in ENCODING.items():
        rows = []
        for r in good.iter_rows(named=True):
            subj, mv = str(r["subject"]), r["movie"]
            if mv not in movies:
                continue
            rows.append(
                {
                    "subject": subj,
                    "movie": mv,
                    "direction": DIR[mv],
                    "role": "heldout_good" if subj in heldout else "train",
                }
            )
        rows.extend(
            {"subject": s, "movie": mv, "direction": DIR[mv], "role": "salvage_noeyelink"}
            for s in SALVAGE
            for mv in SALVAGE_MOVIES[enc]
        )
        out = Path(f"data/generated/stageB_{enc.lower()}")
        out.mkdir(parents=True, exist_ok=True)
        df = pl.DataFrame(rows)
        df.write_csv(out / "cohort.csv")
        n = df.group_by("role").len().sort("role")
        print(f"=== {enc} cohort ({df.height} runs) -> {out}/cohort.csv ===")
        print(n)
    print(f"\nheldout subjects ({len(heldout)}): {sorted(heldout)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
