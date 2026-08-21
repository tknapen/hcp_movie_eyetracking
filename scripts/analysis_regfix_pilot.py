"""Score a registration-fix pilot: does a richer ANTs transform re-place the box?

Compares boxes re-extracted by scripts/stageB_regfix_pilot.py against the production
(Similarity-transform) boxes for the same runs, and shows each run's known gaze recovery
so a placement gain can be read against the outcome it should improve.

    uv run python scripts/analysis_regfix_pilot.py [variant]     # default: affine_syn
"""

from __future__ import annotations

import sys

import polars as pl

from hcpet import padecision as pad
from hcpet import regqa


def main(argv: list[str]) -> int:
    variant = argv[1] if len(argv) > 1 else "affine_syn"
    paths = regqa.find_masks(f"regfix_pilot/{variant}")
    if not paths:
        print(f"no masks under data/generated/regfix_pilot/{variant}")
        return 1
    new = regqa.scan(paths, jobs=min(8, len(paths))).select(
        ["subject", "movie", "edge_frac", "balance", "top2_frac", "placed"]
    )
    old = (
        pl.read_parquet(regqa.GEN / "regqa" / "boxes.parquet")
        .filter(pl.col("arm") == "uncorrected")
        .select(["subject", "movie", "edge_frac", "balance", "placed"])
    )
    known = []
    for d in ("stageB_mm", "stageB_pa"):
        v = pad.load_validation(d)
        if v is not None:
            known.append(
                v.filter((pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite()).select(
                    ["subject", "movie", "r_aplus"]
                )
            )
    rec = (
        pl.concat(known).unique(subset=["subject", "movie"])
        if known
        else pl.DataFrame(schema={"subject": pl.String, "movie": pl.String, "r_aplus": pl.Float64})
    )
    j = old.join(new, on=["subject", "movie"], suffix="_new").join(
        rec, on=["subject", "movie"], how="left"
    )

    print(f"REGISTRATION FIX PILOT — Similarity (production) vs {variant}\n")
    print(f"{'run':22s} {'r_aplus':>8s} {'edge OLD':>9s} {'edge NEW':>9s}  placed")
    for r in j.sort("edge_frac", descending=True).iter_rows(named=True):
        rr = f"{r['r_aplus']:+.2f}" if r["r_aplus"] is not None else "  n/a"
        arrow = f"{r['placed']!s:5s} -> {r['placed_new']!s:5s}"
        print(
            f"{r['subject'] + ' ' + r['movie']:22s} {rr:>8s} "
            f"{r['edge_frac']:9.3f} {r['edge_frac_new']:9.3f}  {arrow}"
        )
    print(
        f"\nwell-placed:      {j['placed'].sum()}/{j.height}  ->  {j['placed_new'].sum()}/{j.height}"
    )
    print(f"median edge_frac: {j['edge_frac'].median():.3f}  ->  {j['edge_frac_new'].median():.3f}")
    print(f"median balance:   {j['balance'].median():.3f}  ->  {j['balance_new'].median():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
