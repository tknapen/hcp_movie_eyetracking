"""One pooled model vs the AP/PA pair — can we harmonize? (analysis env)

The encoding split was introduced because PA recovery collapsed; that turned out to be a
registration failure, now fixed. This asks whether a single model trained on all four
movies matches the two encoding-specific models, per encoding, on the same held-out runs.
If it does, the pooled model becomes the single production pipeline.

    uv run python scripts/analysis_harmonize_compare.py
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from hcpet import padecision as pad

POOLED = "stageB_mm_syn"
PER_ENC = {"AP": "stageB_ap_syn", "PA": "stageB_pa_syn"}
#: How far below the per-encoding model the pooled one may sit and still be adopted.
TOLERANCE = 0.05


def _held(dirname: str, encoding: str) -> pl.DataFrame | None:
    table = pad.load_validation(dirname)
    if table is None or "r_aplus" not in table.columns:
        return None
    return table.filter(
        (pl.col("role") == "heldout_good")
        & (pl.col("encoding") == encoding)
        & pl.col("r_aplus").is_finite()
    ).select(["subject", "movie", "r_aplus"])


def main() -> int:
    pooled_all = pad.load_validation(POOLED)
    if pooled_all is None:
        print(f"pooled arm {POOLED} not scored yet — run stage 6 then 7")
        return 1

    verdicts = []
    for enc, per_dir in PER_ENC.items():
        a, b = _held(per_dir, enc), _held(POOLED, enc)
        print(f"\n===== {enc}: per-encoding ({per_dir}) vs pooled ({POOLED}) =====")
        if a is None or b is None or not a.height or not b.height:
            print("   one arm has no scored held-out runs; skip")
            continue
        j = a.join(b, on=["subject", "movie"], suffix="_pooled")
        if not j.height:
            print("   no runs scored in both; skip")
            continue
        per = j["r_aplus"].to_numpy()
        pool = j["r_aplus_pooled"].to_numpy()
        delta = float(np.median(pool) - np.median(per))
        verdicts.append((enc, delta, j.height))
        print(
            f"   held-out median r: per-encoding {np.median(per):+.3f} -> "
            f"pooled {np.median(pool):+.3f}   (delta {delta:+.3f}, n={j.height} paired)"
        )
        for r in j.sort("r_aplus").iter_rows(named=True):
            d = r["r_aplus_pooled"] - r["r_aplus"]
            print(
                f"     {r['subject']} {r['movie']}: {r['r_aplus']:+.3f} -> "
                f"{r['r_aplus_pooled']:+.3f}  ({d:+.3f})"
            )

    if not verdicts:
        print("\nnothing comparable yet")
        return 1
    worst = min(d for _, d, _ in verdicts)
    print("\n" + "=" * 70)
    for enc, d, n in verdicts:
        print(f"  {enc}: pooled - per-encoding = {d:+.3f} (n={n})")
    if worst >= -TOLERANCE:
        print(
            f"\nHARMONIZE: the pooled model is within {TOLERANCE:.2f} of the per-encoding pair "
            "on every encoding — adopt it as the single production model."
        )
    else:
        print(
            f"\nKEEP SEPARATE: pooling costs more than {TOLERANCE:.2f} on at least one "
            "encoding — stay with the AP/PA pair."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
