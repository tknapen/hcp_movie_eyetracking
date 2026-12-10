"""Two-seed ensemble of a group-median decoder, scored on held-out subjects (analysis env).

Each CV seed splits the subjects into 5 folds differently, so every subject is an outer test
subject once per seed, of a model that never trained on them. Averaging those models'
predictions is therefore a legitimate ensemble for that subject (decisions_to_review ★★22).
The null is the matching average of the two fold medians. Per run: gmeval.score_run on GOOD
runs and movie-content TRs, exactly as score_gm_cv.py; per subject: Fisher-z mean over runs;
then medians over subjects and paired Wilcoxon tests.

    uv run python scripts/score_gm_ensemble.py --model A_all_R_lr6e-5 --seeds 0 1
    uv run python scripts/score_gm_ensemble.py --model A_all_R_lr6e-5_mcsdc \
        --cv-dir data/generated/gm_cv_mcsdc
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

from hcpet import segments
from hcpet.config import load_conservative_config
from hcpet.gmeval import paired_wilcoxon, score_run

GEN = Path("data/generated")
CV = GEN / "gm_cv"
ROOT = GEN / "stageB_gm"
OFFLINE = GEN / "gm_offline" / "reference" / "median"
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
COLS = ("r_own", "r_own_x", "r_own_y", "euc_own", "gain_over_null", "partial", "amp_x", "amp_y")


def load(path: Path, n: int) -> np.ndarray:
    p = np.load(path).astype(np.float64)
    out = np.full((n, 2), np.nan)
    out[: min(n, len(p))] = p[:n]
    return out


def own_path(subject: str, movie: str) -> np.ndarray:
    return (
        pl.read_parquet(GEN / "gm" / "conservative" / movie / f"{subject}.parquet")
        .select("gaze_x_dva_c", "gaze_y_dva_c")
        .fill_null(np.nan)
        .to_numpy()
        .astype(np.float64)
    )


def fz(c: str) -> pl.Expr:
    return pl.col(c).clip(-0.999999, 0.999999).arctanh().mean().tanh()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="A_all_R_lr6e-5")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--cv-dir", type=Path, default=CV, help="CV directory (test runs, medians, scores/)"
    )
    args = ap.parse_args(argv)
    cv = args.cv_dir
    min_n = load_conservative_config().min_scored_trs
    tests = pl.read_csv(
        cv / "test_runs.tsv", separator="\t", schema_overrides={"subject": pl.String}
    ).filter(pl.col("pool_good") & pl.col("seed").is_in(args.seeds))
    content = {
        m: segments.content_tr_mask(segments.build_segment_table(m, n)).to_numpy()
        for m, n in NTR.items()
    }
    fold = {(r["seed"], r["subject"], r["movie"]): r["fold"] for r in tests.iter_rows(named=True)}
    runs = tests.select("subject", "movie", "encoding").unique().sort("subject", "movie")
    rows, missing = [], 0
    for t in runs.iter_rows(named=True):
        sub, mv, n = t["subject"], t["movie"], NTR[t["movie"]]
        preds, meds = {}, []
        for s in args.seeds:
            k = fold.get((s, sub, mv))
            f = ROOT / args.model / f"seed{s}" / f"fold{k}" / "pred" / f"pred_{sub}_{mv}.npy"
            if k is None or not f.is_file():
                break
            preds[f"seed{s}"] = load(f, n)
            meds.append(np.load(cv / "medians" / "A" / f"seed{s}" / f"fold{k}" / f"{mv}.npy"))
        if len(preds) != len(args.seeds):
            missing += 1
            continue
        med = np.mean(meds, axis=0)
        preds["ensemble"] = np.mean(list(preds.values()), axis=0)
        preds["median"] = med
        own, off = own_path(sub, mv), np.load(OFFLINE / f"{mv}.npy")
        for name, p in preds.items():
            sc = score_run(p, own, med, off, content[mv], min_n=min_n)
            rows.append(t | {"model": name} | {c: sc[c] for c in COLS})
    if not rows:
        raise SystemExit(f"no runs with predictions for all of seeds {args.seeds}")
    df = pl.DataFrame(rows)
    out = (
        args.out
        or cv / "scores" / f"ensemble_{args.model}_seeds{''.join(map(str, args.seeds))}.tsv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(out, separator="\t")
    print(
        f"{df['subject'].n_unique()} subjects, {runs.height - missing} runs "
        f"({missing} without every seed's prediction) -> {out}"
    )
    singles = [f"seed{s}" for s in args.seeds]
    for enc in ("all", "AP", "PA"):
        sel = df if enc == "all" else df.filter(pl.col("encoding") == enc)
        subj = sel.group_by("model", "subject").agg(fz("r_own").alias("r"))
        by = {
            m: dict(subj.filter(pl.col("model") == m).select("subject", "r").iter_rows())
            for m in subj["model"].unique()
        }
        single = {
            k: float(
                np.tanh(
                    np.mean([np.arctanh(np.clip(by[m][k], -0.999999, 0.999999)) for m in singles])
                )
            )
            for k in by["ensemble"]
        }
        line = f"{enc:>3}: " + "  ".join(
            f"{m} {np.median(list(by[m].values())):.3f}" for m in [*singles, "ensemble", "median"]
        )
        print(line)
        for a, b, bn in (
            (by["ensemble"], by["median"], "null"),
            (by["ensemble"], single, "mean of single seeds"),
        ):
            w = paired_wilcoxon(a, b)
            d = np.array([a[k] - b[k] for k in sorted(set(a) & set(b))])
            print(
                f"     ensemble - {bn}: median {w['median_diff']:+.3f}, {int((d > 0).sum())}/{len(d)} better, "
                f"Wilcoxon p = {w['p']:.3g}, rank-biserial {w['rank_biserial']:+.2f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
