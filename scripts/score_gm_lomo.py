"""Stage 2c: score the leave-one-movie-out decoders against the in-movie decoder (analysis env).

For every outer test run of the fold (GOOD runs, movie-content TRs), compares three
predictions of the subject's own gaze:
  lomo      the model trained without that movie (stageB_gm/<ref>_lomo_<MOVIE>)
  in-movie  the reference model, trained on all four movies (stageB_gm/<ref>)
  median    the fold's group median of that movie (the stimulus-only null)
If the decoder reads the eyes, lomo ~ in-movie. If it learned the movies' timelines
(a shortcut that cannot transfer), lomo collapses towards 0 on the unseen movie.
The per-run scores are gmeval.score_run's, exactly as in score_gm_cv.py.

    uv run python scripts/score_gm_lomo.py --ref A_all_R_lr6e-5 --seed 0 --fold 0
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


def load(path: Path, n: int) -> np.ndarray | None:
    if not path.is_file():
        return None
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


def fz(v: pl.Expr) -> pl.Expr:
    return v.clip(-0.999999, 0.999999).arctanh().mean().tanh()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True, help="in-movie model dir, e.g. A_all_R_lr6e-5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args(argv)
    s, k = args.seed, args.fold
    min_n = load_conservative_config().min_scored_trs
    tests = pl.read_csv(
        CV / "test_runs.tsv", separator="\t", schema_overrides={"subject": pl.String}
    )
    tests = tests.filter((pl.col("seed") == s) & (pl.col("fold") == k) & pl.col("pool_good"))
    content = {
        m: segments.content_tr_mask(segments.build_segment_table(m, n)).to_numpy()
        for m, n in NTR.items()
    }
    rows = []
    for t in tests.iter_rows(named=True):
        sub, mv, n = t["subject"], t["movie"], NTR[t["movie"]]
        fold_dir = f"seed{s}/fold{k}/pred/pred_{sub}_{mv}.npy"
        lomo = load(ROOT / f"{args.ref}_lomo_{mv}" / fold_dir, n)
        inmovie = load(ROOT / args.ref / fold_dir, n)
        if lomo is None or inmovie is None:
            continue
        med = np.load(CV / "medians" / "A" / f"seed{s}" / f"fold{k}" / f"{mv}.npy")
        preds: dict[str, np.ndarray] = {"lomo": lomo, "in-movie": inmovie, "median": med}
        own = own_path(sub, mv)
        off = np.load(OFFLINE / f"{mv}.npy")
        for model, p in preds.items():
            sc = score_run(p, own, med, off, content[mv], min_n=min_n)
            rows.append(
                {"subject": sub, "movie": mv, "encoding": t["encoding"], "model": model}
                | {c: sc[c] for c in ("r_own", "r_own_x", "r_own_y", "euc_own", "amp_x", "amp_y")}
            )
    if not rows:
        raise SystemExit(f"no lomo predictions for {args.ref} seed {s} fold {k}")
    runs = pl.DataFrame(rows)
    out = CV / "scores"
    out.mkdir(parents=True, exist_ok=True)
    runs.write_csv(out / f"lomo_runs_{args.ref}_seed{s}_fold{k}.tsv", separator="\t")
    subj = runs.group_by("subject", "model").agg(fz(pl.col("r_own")).alias("r_own"))
    with pl.Config(tbl_rows=40, tbl_cols=20, float_precision=3):
        print(
            f"{runs.filter(pl.col('model') == 'lomo').height} GOOD test runs, "
            f"{subj['subject'].n_unique()} subjects"
        )
        print(
            runs.group_by("model", "movie")
            .agg(fz(pl.col("r_own")).alias("r_own"), pl.len().alias("n"))
            .pivot(on="model", index="movie", values="r_own")
            .sort("movie")
        )
        print(
            runs.group_by("model", "encoding")
            .agg(fz(pl.col("r_own")).alias("r_own"))
            .pivot(on="model", index="encoding", values="r_own")
        )
        summ = subj.group_by("model").agg(
            pl.col("r_own").median().alias("median_subject_r"), pl.len().alias("n_subjects")
        )
        print(summ.sort("model"))
    by = {
        m: dict(subj.filter(pl.col("model") == m).select("subject", "r_own").iter_rows())
        for m in ("lomo", "in-movie", "median")
    }
    for a, b in (("lomo", "in-movie"), ("lomo", "median"), ("in-movie", "median")):
        w = paired_wilcoxon(by[a], by[b])
        print(
            f"{a} - {b}: median {w['median_diff']:+.3f}, Wilcoxon p = {w['p']:.3g}, "
            f"rank-biserial {w['rank_biserial']:+.2f}, n = {w['n']:.0f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
