"""Stage 2c: leave-one-movie-out CV trees for the shortcut check (analysis env).

A decoder trained on group-median labels could learn *which moment of which movie* a volume
comes from (the movie's stimulus-driven brain state) instead of reading the eyes. On an unseen
movie that shortcut is useless. So: train on three movies' runs, select the checkpoint on the
same three movies' inner validation, and predict the fourth movie for the outer test subjects
(docs/superpowers/plans/2026-12-06-gm-training-regime.md §5, stage 2c).

For each held-out movie M this writes data/generated/gm_cv_lomo/<M>/ with the layout
stageB_gm_train.py reads through --cv-dir:
  inner/seed<s>/fold<k>/train.csv   the fold's inner training runs, movie != M
  inner/seed<s>/fold<k>/val.csv     the fold's inner validation runs, movie != M
  test_runs/seed<s>/fold<k>.csv     the fold's outer test runs, movie == M
  train_runs/seed<s>/fold<k>_all.csv the fold's training list, movie != M (not read in inner mode)
Paths inside the lists are absolute, so the label, box and own-gaze files are the gm_cv ones.

    uv run python scripts/build_gm_lomo.py --seed 0 --fold 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

CV = Path("data/generated/gm_cv")
OUT = Path("data/generated/gm_cv_lomo")
MOVIES = ("MOVIE1", "MOVIE2", "MOVIE3", "MOVIE4")


def split(df: pl.DataFrame, movie: str, *, keep: bool) -> pl.DataFrame:
    return df.filter((pl.col("movie") == movie) if keep else (pl.col("movie") != movie))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--movies", nargs="+", default=list(MOVIES))
    args = ap.parse_args(argv)
    s, k = args.seed, args.fold
    read = {"schema_overrides": {"subject": pl.String}}
    src = {
        "inner_train": CV / "inner" / f"seed{s}" / f"fold{k}" / "train.csv",
        "inner_val": CV / "inner" / f"seed{s}" / f"fold{k}" / "val.csv",
        "test": CV / "test_runs" / f"seed{s}" / f"fold{k}.csv",
        "train": CV / "train_runs" / f"seed{s}" / f"fold{k}_all.csv",
    }
    df = {name: pl.read_csv(p, **read) for name, p in src.items()}
    for mv in args.movies:
        root = OUT / mv
        dst = {
            "inner_train": root / "inner" / f"seed{s}" / f"fold{k}" / "train.csv",
            "inner_val": root / "inner" / f"seed{s}" / f"fold{k}" / "val.csv",
            "test": root / "test_runs" / f"seed{s}" / f"fold{k}.csv",
            "train": root / "train_runs" / f"seed{s}" / f"fold{k}_all.csv",
        }
        out = {name: split(d, mv, keep=(name == "test")) for name, d in df.items()}
        if any(o.is_empty() for o in out.values()):
            raise SystemExit(f"{mv}: an empty list: { {n: o.height for n, o in out.items()} }")
        if set(out["inner_train"]["movie"]) & {mv} or set(out["test"]["movie"]) != {mv}:
            raise SystemExit(f"{mv}: movie leak")
        held = set(out["test"]["subject"])
        if held & (set(out["inner_train"]["subject"]) | set(out["inner_val"]["subject"])):
            raise SystemExit(f"{mv}: outer-test subjects in the training or validation lists")
        for name, o in out.items():
            dst[name].parent.mkdir(parents=True, exist_ok=True)
            o.write_csv(dst[name])
        print(
            f"{mv}: train {out['inner_train'].height} runs on "
            f"{sorted(set(out['inner_train']['movie']))}, val {out['inner_val'].height}, "
            f"test {out['test'].height} runs ({len(held)} subjects) -> {root}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
