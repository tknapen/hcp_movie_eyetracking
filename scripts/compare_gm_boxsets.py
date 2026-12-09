"""Raw-EPI boxes vs realigned + topup-corrected boxes: the same CV recipe, paired (analysis env).

Reads the scored CV of each box set (score_gm_cv.py's run_scores.tsv) and compares, per
encoding, a model on the old boxes (default: stage 2b's A_all_R_lr6e-5 on stageB_all_v050,
cut from the raw EPIs) with its twin on the new boxes (A_all_R_lr6e-5_mcsdc on
stageB_all_mcsdc, docs/preproc7t.md). GOOD test pool, movie-content TRs, per subject the
Fisher mean over that encoding's runs, on the runs scored in BOTH sets (the placement gates
differ), seed-matched. Also the pretrained baseline on both box sets, and each model's gain
over the median-as-prediction null (the null does not depend on the boxes).

    uv run python scripts/compare_gm_boxsets.py [--seed 0] \\
        [--old gm_cv:A_all_R_lr6e-5] [--new gm_cv_mcsdc:A_all_R_lr6e-5_mcsdc] \\
        [--old-pre gm_cv:pretrained] [--new-pre gm_cv_mcsdc:pretrained_mcsdc]

Writes data/generated/gm_cv_mcsdc/scores/boxset_compare.tsv and prints the table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.gmeval import fisher_mean, paired_wilcoxon, subject_bootstrap_ci

GEN = Path("data/generated")
SUBJ = {"subject": pl.String}
KEYS = ["seed", "fold", "subject", "movie", "encoding"]


def load(spec: str, seed: int) -> pl.DataFrame:
    cv, model = spec.split(":")
    runs = pl.read_csv(
        GEN / cv / "scores" / "run_scores.tsv", separator="\t", schema_overrides=SUBJ
    )
    sel = runs.filter(
        pl.col("pool_good") & (pl.col("scope") == "content") & (pl.col("seed") == seed)
    )
    out = sel.filter(pl.col("model") == model).select(*KEYS, "r_own")
    if out.is_empty():
        raise SystemExit(f"no rows for {spec} seed {seed}")
    null = sel.filter(pl.col("model") == "median").select(*KEYS, pl.col("r_own").alias("r_null"))
    return out.join(null, on=KEYS, how="left")


def per_subject(df: pl.DataFrame, col: str) -> dict[str, float]:
    return {
        str(s): fisher_mean(g[col].to_numpy())
        for (s,), g in df.group_by("subject")
        if np.isfinite(g[col].to_numpy()).any()
    }


def compare(old: pl.DataFrame, new: pl.DataFrame, what: str) -> list[dict[str, object]]:
    both = old.join(new, on=KEYS, suffix="_new").filter(
        pl.col("r_own").is_finite() & pl.col("r_own_new").is_finite()
    )
    rows = []
    for enc in ("all", "AP", "PA"):
        sel = both if enc == "all" else both.filter(pl.col("encoding") == enc)
        a, b = per_subject(sel, "r_own_new"), per_subject(sel, "r_own")
        null = per_subject(sel, "r_null")
        res = paired_wilcoxon(a, b)
        keys = sorted(a.keys() & b.keys())
        lo, hi = subject_bootstrap_ci({k: a[k] - b[k] for k in keys})
        g_new = paired_wilcoxon(a, null)
        g_old = paired_wilcoxon(b, null)
        rows.append(
            {
                "model": what,
                "encoding": enc,
                "n_subjects": len(keys),
                "n_runs": sel.height,
                "median_old": float(np.median([b[k] for k in keys])),
                "median_new": float(np.median([a[k] for k in keys])),
                "median_diff": res["median_diff"],
                "ci_lo": lo,
                "ci_hi": hi,
                "p": res["p"],
                "n_better": int(sum(a[k] > b[k] for k in keys)),
                "median_null": float(np.median([null[k] for k in keys if k in null])),
                "gain_old": g_old["median_diff"],
                "p_gain_old": g_old["p"],
                "gain_new": g_new["median_diff"],
                "p_gain_new": g_new["p"],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--old", default="gm_cv:A_all_R_lr6e-5")
    ap.add_argument("--new", default="gm_cv_mcsdc:A_all_R_lr6e-5_mcsdc")
    ap.add_argument("--old-pre", default="gm_cv:pretrained")
    ap.add_argument("--new-pre", default="gm_cv_mcsdc:pretrained_mcsdc")
    ap.add_argument(
        "--out", type=Path, default=GEN / "gm_cv_mcsdc" / "scores" / "boxset_compare.tsv"
    )
    args = ap.parse_args(argv)
    rows = compare(load(args.old, args.seed), load(args.new, args.seed), "R fine-tuned")
    try:
        rows += compare(load(args.old_pre, args.seed), load(args.new_pre, args.seed), "pretrained")
    except SystemExit as e:
        print(f"(pretrained skipped: {e})")
    tab = pl.DataFrame(rows).with_columns(pl.lit(args.seed).alias("seed"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tab.write_csv(args.out, separator="\t")
    with pl.Config(tbl_rows=20, tbl_cols=20, float_precision=3):
        print(tab)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
