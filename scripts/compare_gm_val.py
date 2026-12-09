"""Paired inner-validation comparison of group-median decoders (analysis env).

Scores each model's saved best-checkpoint inner-validation predictions
(data/generated/stageB_gm/<model>/seed<s>/fold<k>/pred_val/) per subject against own gaze,
exactly as the trainer's val_scores() does (r per axis, mean of x and y, Fisher-z mean over a
subject's runs), and tests every model against a reference with a paired Wilcoxon test.
Only INNER-validation subjects are used: the outer test subjects play no part.

Stage 2d's pre-registered rule (docs/stageB_groupmedian.md, "Stage 2d"): a per-encoding
model is worth a 5-fold run only if, on the encoding it was trained for, its median paired
gain over the pooled reference is >= +0.03 with at least 9 of 12 subjects better.

    uv run python scripts/compare_gm_val.py --ref A_all_R_lr6e-5 \
        --models A_all_R_PAonly A_all_R_PAft --encoding PA
    uv run python scripts/compare_gm_val.py --cv-dir data/generated/gm_cv_mcsdc \
        --ref A_all_R_lr6e-5_mcsdc --models A_all_R_APonly_mcsdc --encoding AP
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.gmeval import paired_wilcoxon

ROOT = Path("data/generated/stageB_gm")
CV = Path("data/generated/gm_cv")  # --cv-dir: gm_cv_mcsdc for the realigned + topup boxes
MIN_GAIN, MIN_BETTER = 0.03, 9


def _trainer():  # the scoring helpers live in the deepmreye-env trainer; TF loads only in main()
    spec = importlib.util.spec_from_file_location(
        "stageB_gm_train", Path(__file__).resolve().parent / "stageB_gm_train.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def subject_scores(
    model: str, val: pl.DataFrame, seed: int, fold: int, encoding: str, min_n: int = 100
) -> dict[str, float]:
    """Per-subject Fisher-z mean r vs own gaze on ``encoding`` runs ("all" for every run)."""
    tr = _trainer()
    d = ROOT / model / f"seed{seed}" / f"fold{fold}" / "pred_val"
    per: dict[str, list[float]] = {}
    rows = val if encoding == "all" else val.filter(pl.col("encoding") == encoding)
    for r in rows.iter_rows(named=True):
        f = d / f"pred_{r['subject']}_{r['movie']}.npy"
        if not f.is_file():
            raise SystemExit(f"{model}: missing {f}")
        p, own, m = np.load(f), np.load(r["own"]), np.load(r["content"]).astype(bool)
        n = min(len(p), len(own), len(m))
        rr = float(np.mean([tr._r(p[:n, a], own[:n, a], m[:n], min_n) for a in (0, 1)]))
        per.setdefault(r["subject"], []).append(rr)
    return {s: tr._fz(v) for s, v in per.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--encoding", choices=("all", "AP", "PA"), default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument(
        "--cv-dir", type=Path, default=CV, help="CV tree with inner/ (default: %(default)s)"
    )
    ap.add_argument("--out", type=Path, default=None, help="TSV path (default: <cv-dir>/scores/)")
    args = ap.parse_args(argv)
    val = pl.read_csv(
        args.cv_dir / "inner" / f"seed{args.seed}" / f"fold{args.fold}" / "val.csv",
        schema_overrides={"subject": pl.String},
    )
    ref = subject_scores(args.ref, val, args.seed, args.fold, args.encoding)
    rows = []
    for m in args.models:
        sc = subject_scores(m, val, args.seed, args.fold, args.encoding)
        keys = sorted(set(sc) & set(ref))
        d = np.array([sc[k] - ref[k] for k in keys])
        w = paired_wilcoxon(sc, ref)
        better = int((d > 0).sum())
        passes = w["median_diff"] >= MIN_GAIN and better >= MIN_BETTER
        rows.append(
            {
                "model": m,
                "ref": args.ref,
                "encoding": args.encoding,
                "n": len(keys),
                "median_model": float(np.median([sc[k] for k in keys])),
                "median_ref": float(np.median([ref[k] for k in keys])),
                "median_diff": w["median_diff"],
                "better": better,
                "p": w["p"],
                "rank_biserial": w["rank_biserial"],
                "rule": "PASS" if passes else "fail",
            }
        )
    tab = pl.DataFrame(rows)
    out = (
        args.out
        or args.cv_dir / "scores" / f"stage2d_seed{args.seed}_fold{args.fold}_{args.encoding}.tsv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tab.write_csv(out, separator="\t")
    with pl.Config(tbl_cols=20, tbl_width_chars=200, float_precision=3):
        print(tab)
    print(
        f"rule: median paired gain >= +{MIN_GAIN} and >= {MIN_BETTER} subjects better "
        f"(on {args.encoding}) -> wrote {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
