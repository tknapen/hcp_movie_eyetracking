"""Export the box-placement metric as plain CSV for the deepmreye env (analysis env).

The QA scan writes Parquet, which the deepmreye env cannot read (polars needs numpy>=2,
deepMReye pins numpy<2). scripts/stageB_apply_all.py needs the placement gate at predict
time, so hand it across the env boundary as a CSV — the same file-handoff pattern the rest
of the Stage-A/B boundary uses.

    uv run python scripts/export_placement_table.py [--arm reregistered]
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from hcpet import regqa

OUT = regqa.GEN / "regqa" / "placement.csv"


def main(argv: list[str]) -> int:
    arm = argv[argv.index("--arm") + 1] if "--arm" in argv else "reregistered"
    src = regqa.GEN / "regqa" / "boxes.parquet"
    if not src.is_file():
        print(f"FATAL: {src} missing — run scripts/analysis_regqa.py first")
        return 1
    table = pl.read_parquet(src).filter(pl.col("arm") == arm)
    if not table.height:
        print(f"FATAL: no rows for arm={arm!r} in {src}")
        return 1
    out = table.select(["subject", "movie", "encoding", "edge_frac", "placed"]).sort(
        ["subject", "movie"]
    )
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(OUT)
    n_placed = int(out["placed"].sum())
    print(
        f"{out.height} rows (arm={arm}) -> {OUT}; {n_placed} well-placed "
        f"({n_placed / out.height:.1%}) at edge_frac <= {regqa.EDGE_FRAC_GATE}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
