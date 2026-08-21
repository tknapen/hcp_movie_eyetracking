"""Manipulation check: did re-registration actually repair the eyeball boxes? (analysis env)

Reads data/generated/regqa/boxes.parquet (written by scripts/analysis_regqa.py) and compares
the re-registered arm against the production one, per phase-encoding direction. Exits
non-zero unless PA placement clears the threshold and AP has not regressed — so the
retraining pipeline cannot spend GPU hours on boxes that were never verified.

    uv run python scripts/analysis_regqa_gate.py [--pa-min 0.80] [--ap-tolerance 0.02]
"""

from __future__ import annotations

import sys

import polars as pl

from hcpet import regqa

OLD_ARM, NEW_ARM = "uncorrected", "reregistered"


def _frac(table: pl.DataFrame, encoding: str) -> float:
    row = regqa.gate_summary(table, by="encoding").filter(pl.col("encoding") == encoding)
    return float(row["frac_placed"][0]) if row.height else float("nan")


def main(argv: list[str]) -> int:
    pa_min = float(argv[argv.index("--pa-min") + 1]) if "--pa-min" in argv else 0.80
    ap_tol = float(argv[argv.index("--ap-tolerance") + 1]) if "--ap-tolerance" in argv else 0.02

    path = regqa.GEN / "regqa" / "boxes.parquet"
    if not path.is_file():
        print(f"   FATAL: {path} missing — run scripts/analysis_regqa.py first")
        return 1
    boxes = pl.read_parquet(path)
    old = boxes.filter(pl.col("arm") == OLD_ARM)
    new = boxes.filter(pl.col("arm") == NEW_ARM)
    if not new.height:
        print(f"   FATAL: no '{NEW_ARM}' arm in boxes.parquet — the new boxes were never scanned")
        return 1

    n_err = int((new["error"] != "").sum()) if "error" in new.columns else 0
    n_degenerate = int(new["degenerate"].sum())
    print(
        f"   re-registered boxes scanned: {new.height} ({n_degenerate} degenerate, {n_err} unreadable)"
    )
    for name, arm in ((f"OLD ({OLD_ARM})", old), (f"NEW ({NEW_ARM})", new)):
        print(f"   {name}")
        print(regqa.gate_summary(arm, by="encoding"))

    ap_old, pa_old = _frac(old, "AP"), _frac(old, "PA")
    ap_new, pa_new = _frac(new, "AP"), _frac(new, "PA")
    print(
        f"   placed: AP {ap_old:.1%} -> {ap_new:.1%} | PA {pa_old:.1%} -> {pa_new:.1%}"
        f"  (need PA >= {pa_min:.0%}, AP no worse than -{ap_tol:.0%})"
    )

    problems = []
    if not (pa_new >= pa_min):
        problems.append(f"PA placement {pa_new:.1%} < {pa_min:.0%}")
    if not (ap_new >= ap_old - ap_tol):
        problems.append(f"AP placement regressed {ap_old:.1%} -> {ap_new:.1%}")
    if n_err:
        problems.append(f"{n_err} boxes unreadable (truncated pickles?)")
    if problems:
        print("   GATE FAIL: " + "; ".join(problems))
        return 1
    print("   GATE PASS: re-registration repaired placement without regressing AP")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
