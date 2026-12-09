"""Scan every extracted eyeball box for spatial/registration quality (analysis env).

Writes data/generated/regqa/boxes.parquet — one row per mask, with the placement metrics
from hcpet.regqa (edge_frac, bilaterality, blob structure, motion localisation, centroid).
Covers the full 725-run cohort plus the topup-corrected arm, so the same runs can be
compared before/after correction.

    uv run python scripts/analysis_regqa.py [--jobs 16] [--arms mcsdc,...]

--arms rescans only the named arms and keeps every other arm's rows from the existing table.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import polars as pl

from hcpet import regqa

OUT = Path("data/generated/regqa")
# stageB_all holds the full cohort; the corrected arm is scanned separately and tagged.
SOURCES = {
    "uncorrected": "stageB_all",  # production, linear Similarity registration
    "reregistered": "stageB_all_syn",  # Affine + SyNAggro re-extraction, deepMReye 0.3
    "v050": "stageB_all_v050",  # the same registration, cut by deepMReye 0.5.0
    "topup_corrected": "stageB_pa_corr/masks",
    "mcsdc": "stageB_all_mcsdc",  # realigned + topup, one resampling (docs/preproc7t.md)
}


def main(argv: list[str]) -> int:
    jobs = int(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else 16
    only = set(argv[argv.index("--arms") + 1].split(",")) if "--arms" in argv else None
    if only and (unknown := only - SOURCES.keys()):
        raise SystemExit(f"unknown arms {sorted(unknown)}; known: {sorted(SOURCES)}")
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    if only and (OUT / "boxes.parquet").is_file():
        kept = pl.read_parquet(OUT / "boxes.parquet").filter(~pl.col("arm").is_in(sorted(only)))
        print(f"  keeping {kept.height} rows of arms {sorted(set(kept['arm']))}", flush=True)
        frames.append(kept)
    for arm, dirname in SOURCES.items():
        if only and arm not in only:
            continue
        paths = sorted((regqa.GEN / dirname).glob("mask_*.p"))
        if not paths:
            print(f"  {arm}: no masks under {dirname}; skip", flush=True)
            continue
        t0 = time.time()
        print(f"  {arm}: scanning {len(paths)} masks from {dirname} (jobs={jobs}) ...", flush=True)
        table = regqa.scan(paths, jobs=jobs)
        frames.append(table.with_columns(pl.lit(arm).alias("arm")))
        print(f"  {arm}: done in {time.time() - t0:.0f}s", flush=True)
    if not frames:
        print("no masks found at all")
        return 1
    allrows = pl.concat(frames, how="diagonal_relaxed")
    allrows.write_parquet(OUT / "boxes.parquet")

    print(f"\n{allrows.height} boxes -> {OUT / 'boxes.parquet'}")
    for arm in allrows["arm"].unique().sort():
        sub = allrows.filter(pl.col("arm") == arm)
        deg = int(sub["degenerate"].sum())
        print(f"\n=== {arm}: {sub.height} boxes ({deg} degenerate/empty)")
        print(regqa.gate_summary(sub, by="encoding"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
