"""Phase 2: frozen CV folds, leave-subjects-out GOOD medians, labels, run lists (analysis env).

The CV design is docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md as narrowed by
the PI's sixth round (2026-12-05): one training trace, **A** (the in-scanner GOOD median);
the test pool is GOOD; the offline median is a validation reference only.

Writes, under data/generated/gm_cv/:

  runs.tsv                 Phase-1 runs + placed, pool_good, pool_quality
  folds.tsv                per (seed, subject): fold (-1 = never tested), pools, stratum,
                           provenance, seed_offset. FROZEN: rewritten only with --force.
  test_runs.tsv            per (seed, fold, subject, movie) test run of either pool
  medians/A/seed<s>/fold<k>/<MOVIE>{,_n,_mad}.npy, contributors.tsv
  medians/A/all/...        the release median (nobody held out) = the Phase-1 median
  labels/A/seed<s>/fold<k>/<MOVIE>.npy, labels/A/all/<MOVIE>.npy   [n_TR, 10, 2] float32
  train_runs/seed<s>/fold<k>_all.csv, train_runs/all_all.csv
                           placed runs of subjects not held out: subject, movie, encoding,
                           box, label (absolute paths)
  test_runs/seed<s>/fold<k>.csv   every placed run of the fold's held-out subjects
  fold_support.tsv         per seed x fold x movie: contributors, min support, labelled TRs
  inner/seed<s>/fold<k>/   the inner split of fold k's TRAINING subjects (stage 2, model
                           selection without the outer test): split.tsv (subject, role),
                           median/ + labels/ (GOOD median WITHOUT the outer test AND the
                           inner-validation subjects), train.csv (inner training runs, those
                           labels), val.csv (inner-validation GOOD runs + own/null/content npy)
  own/<subject>_<MOVIE>.npy      own conservative path [n_TR, 2] of every inner-val run
  content/<MOVIE>.npy            movie-content TR mask [n_TR] bool

Fold k's median never sees a run of a fold-k subject (any movie), and fold k's training
list never holds a fold-k subject's MRI: both are asserted.

    uv run python scripts/build_gm_cv.py [--force]

Another box set (e.g. the realigned + topup-corrected boxes of docs/preproc7t.md) gets its own
CV directory with the SAME frozen folds; runs and inner splits follow that arm's placement:

    uv run python scripts/build_gm_cv.py --box-arm mcsdc --boxes data/generated/stageB_all_mcsdc \
        --out data/generated/gm_cv_mcsdc --folds-from data/generated/gm_cv/folds.tsv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

from hcpet import segments
from hcpet.config import load_conservative_config, load_qa_config
from hcpet.conservative import center_run, group_median_path, replicate_label
from hcpet.gmeval import assign_checked_folds, classify_runs, inner_split

GEN = Path("data/generated")
GM = GEN / "gm"
OUT = GEN / "gm_cv"
BOX_ARM = "v050"
BOXES = GEN / "stageB_all_v050"
REGQA = GEN / "regqa" / "boxes.parquet"
COHORT = GEN / "stageB_mm_syn" / "cohort.csv"
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
TRACE = "A"
K = 5
SEEDS = (0, 1)
MIN_TEST_RUNS_PER_MOVIE = 5
INNER_FRAC = 0.2  # share of a fold's training GOOD subjects held out for inner validation
MIN_INNER_RUNS_PER_MOVIE = 3
SUBJ = {"subject": pl.String}
STAGE_A_COLS = (
    "subject",
    "movie",
    "valid_fraction",
    "interpolated_fraction",
    "on_screen_fraction",
    "clock_ok",
)


def set_paths(out: Path, box_arm: str, boxes: Path) -> None:
    """Point the module at another CV directory / box set (the functions read these globals)."""
    global OUT, BOX_ARM, BOXES
    OUT, BOX_ARM, BOXES = out, box_arm, boxes


def load_placement() -> pl.DataFrame:
    """The 0.5.0 arm's placement gate: one row per run (``subject, movie, encoding, placed``).

    Read from the QA scan directly; regqa/placement.csv is production's: never written.
    """
    table = (
        pl.read_parquet(REGQA)
        .filter(pl.col("arm") == BOX_ARM)
        .select("subject", "movie", "encoding", "placed")
        .sort("subject", "movie")
    )
    if table.is_empty():
        raise SystemExit(f"no arm={BOX_ARM!r} rows in {REGQA}: run scripts/analysis_regqa.py")
    return table


def load_stage_a() -> pl.DataFrame:
    """Stage-A basic-gate columns, the recovered table overriding the original per run."""
    ut = pl.read_csv(GEN / "usability_table.tsv", separator="\t", schema_overrides=SUBJ)
    rec = pl.read_csv(GEN / "usability_table_recovered.tsv", separator="\t", schema_overrides=SUBJ)
    orig = ut.join(rec.select("subject", "movie"), on=["subject", "movie"], how="anti")
    return pl.concat([orig.select(STAGE_A_COLS), rec.select(STAGE_A_COLS)], how="vertical_relaxed")


def stack(movie: str, subjects: list[str]) -> np.ndarray:
    """``[n_sub, n_TR, 2]`` run-centred conservative paths (Phase 1)."""
    if not subjects:
        return np.full((0, NTR[movie], 2), np.nan)
    return np.stack(
        [
            pl.read_parquet(GM / "conservative" / movie / f"{s}.parquet")
            .select("gaze_x_dva_c", "gaze_y_dva_c")
            .fill_null(np.nan)
            .to_numpy()
            .astype(np.float64)
            for s in subjects
        ]
    )


def box_path(subject: str, movie: str, encoding: str) -> str:
    return str((BOXES / f"mask_{subject}_7T_tfMRI_{movie}_{encoding}.p").resolve())


def run_list(
    placed: pl.DataFrame, held: set[str], *, keep: bool, label_dir: Path | None
) -> pl.DataFrame:
    """Placed runs whose subject is (keep=True) or is not (keep=False) in ``held``."""
    sel = pl.col("subject").is_in(sorted(held))
    rows = placed.filter(sel if keep else ~sel).sort("subject", "movie")
    boxes = [box_path(*r) for r in rows.select("subject", "movie", "encoding").iter_rows()]
    if missing := [b for b in boxes if not Path(b).is_file()]:
        raise SystemExit(f"{len(missing)} placed boxes missing, e.g. {missing[0]}")
    labels = (
        [str((label_dir / f"{m}.npy").resolve()) for m in rows["movie"]]
        if label_dir is not None
        else [""] * rows.height
    )
    return rows.select("subject", "movie", "encoding").with_columns(
        pl.Series("box", boxes, dtype=pl.String), pl.Series("label", labels, dtype=pl.String)
    )


def build_fold(
    runs: pl.DataFrame,
    held: set[str],
    mdir: Path,
    ldir: Path,
    *,
    min_contrib: int,
    tag: dict[str, object],
) -> list[dict[str, object]]:
    """Median, support and label per movie without the ``held`` subjects."""
    mdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    support, contrib_rows = [], []
    for mv in NTR:
        contrib = sorted(
            runs.filter(
                (pl.col("movie") == mv)
                & pl.col("contributor")
                & ~pl.col("subject").is_in(sorted(held))
            )["subject"]
        )
        if leak := set(contrib) & held:  # cannot happen by construction; asserted anyway
            raise SystemExit(f"LEAK {tag} {mv}: held-out subjects in the median: {sorted(leak)}")
        med = group_median_path(stack(mv, contrib), min_contrib=min_contrib)
        centred, _ = center_run(med.median)
        np.save(mdir / f"{mv}.npy", centred)
        np.save(mdir / f"{mv}_n.npy", med.n_contrib)
        np.save(mdir / f"{mv}_mad.npy", med.mad)
        np.save(ldir / f"{mv}.npy", replicate_label(centred))
        contrib_rows += [{"movie": mv, "subject": s} for s in contrib]
        frac = float(np.all(np.isfinite(centred), axis=1).mean())
        support.append(
            {
                **tag,
                "movie": mv,
                "n_contrib_runs": len(contrib),
                "n_per_tr_min": int(med.n_contrib.min()),
                "n_per_tr_median": float(np.median(med.n_contrib)),
                "frac_tr_label": frac,
            }
        )
    pl.DataFrame(contrib_rows, schema={"movie": pl.String, "subject": pl.String}).write_csv(
        mdir / "contributors.tsv", separator="\t"
    )
    return support


def build_inner(
    runs: pl.DataFrame,
    placed: pl.DataFrame,
    held: set[str],
    seed: int,
    k: int,
    *,
    min_contrib: int,
) -> list[dict[str, object]]:
    """Inner split of fold k's training subjects: median, labels, train/val lists."""
    sub = OUT / "inner" / f"seed{seed}" / f"fold{k}"
    good_train = runs.filter(pl.col("pool_good") & ~pl.col("subject").is_in(sorted(held))).select(
        "subject", "movie", "encoding"
    )
    val, offset = inner_split(
        good_train,
        frac=INNER_FRAC,
        seed=1000 + 10 * seed + k,
        min_runs_per_movie=MIN_INNER_RUNS_PER_MOVIE,
    )
    if val & held:
        raise SystemExit(f"LEAK inner seed{seed}/fold{k}: outer test subjects in inner val")
    out_set = held | val
    support = build_fold(
        runs,
        out_set,
        sub / "median",
        sub / "labels",
        min_contrib=min_contrib,
        tag={"trace": TRACE, "seed": seed, "fold": f"inner{k}", "n_held": len(out_set)},
    )
    train = run_list(placed, out_set, keep=False, label_dir=sub / "labels")
    if set(train["subject"]) & out_set:
        raise SystemExit(f"LEAK inner seed{seed}/fold{k}: held subjects in the inner train list")
    train.write_csv(sub / "train.csv")
    (OUT / "own").mkdir(exist_ok=True)
    (OUT / "content").mkdir(exist_ok=True)
    for mv, n in NTR.items():
        # always rewritten (small): a stale copy would score inner validation against old data
        cpath = OUT / "content" / f"{mv}.npy"
        np.save(cpath, segments.content_tr_mask(segments.build_segment_table(mv, n)).to_numpy())
    vrows = []
    for r in (
        good_train.filter(pl.col("subject").is_in(sorted(val)))
        .sort("subject", "movie")
        .iter_rows(named=True)
    ):
        s, mv = r["subject"], r["movie"]
        own = OUT / "own" / f"{s}_{mv}.npy"
        np.save(own, stack(mv, [s])[0])
        vrows.append(
            {
                "subject": s,
                "movie": mv,
                "encoding": r["encoding"],
                "box": box_path(s, mv, r["encoding"]),
                "label": "",
                "own": str(own.resolve()),
                "null": str((sub / "median" / f"{mv}.npy").resolve()),
                "content": str((OUT / "content" / f"{mv}.npy").resolve()),
            }
        )
    pl.DataFrame(vrows).write_csv(sub / "val.csv")
    roles = [{"subject": s, "role": "inner_val"} for s in sorted(val)] + [
        {"subject": s, "role": "inner_train"} for s in sorted(set(train["subject"]))
    ]
    pl.DataFrame(roles).with_columns(pl.lit(offset).alias("seed_offset")).write_csv(
        sub / "split.tsv", separator="\t"
    )
    print(
        f"  inner seed {seed} fold {k}: val subjects {len(val)} ({len(vrows)} GOOD runs), "
        f"inner train runs {train.height}, offset {offset}",
        flush=True,
    )
    return support


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="rewrite the frozen folds.tsv")
    ap.add_argument("--out", type=Path, default=OUT, help="CV directory")
    ap.add_argument("--box-arm", default=BOX_ARM, help="regqa arm whose placement gates runs")
    ap.add_argument("--boxes", type=Path, default=BOXES, help="directory of mask_*.p boxes")
    ap.add_argument("--folds-from", type=Path, help="copy this frozen folds.tsv if --out has none")
    args = ap.parse_args(argv)
    set_paths(args.out, args.box_arm, args.boxes)
    if args.folds_from and not (OUT / "folds.tsv").is_file():
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "folds.tsv").write_bytes(args.folds_from.read_bytes())
    params = load_conservative_config()
    OUT.mkdir(parents=True, exist_ok=True)

    ref = pl.read_csv(GM / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ)
    placement = load_placement()
    runs = classify_runs(ref, placement, load_stage_a(), params=params, qa=load_qa_config())
    runs.write_csv(OUT / "runs.tsv", separator="\t")
    prod_train = set(
        pl.read_csv(COHORT, schema_overrides=SUBJ).filter(pl.col("role") == "train")["subject"]
    )
    all_subjects = set(placement["subject"])

    folds_path = OUT / "folds.tsv"
    if folds_path.is_file() and not args.force:
        folds = pl.read_csv(folds_path, separator="\t", schema_overrides=SUBJ)
        print(f"folds frozen: reusing {folds_path} (--force to redraw)", flush=True)
    else:
        tables = []
        for seed in SEEDS:
            ft, offset = assign_checked_folds(
                runs,
                all_subjects,
                prod_train,
                k=K,
                seed=seed,
                min_per_movie=MIN_TEST_RUNS_PER_MOVIE,
            )
            tables.append(
                ft.with_columns(pl.lit(seed).alias("seed"), pl.lit(offset).alias("seed_offset"))
            )
        folds = pl.concat(tables).select("seed", pl.all().exclude("seed"))
        folds.write_csv(folds_path, separator="\t")
        print(f"wrote {folds_path}", flush=True)

    placed = placement.filter(pl.col("placed"))
    test_rows = (
        runs.filter(pl.col("pool_good") | pl.col("pool_quality"))
        .join(folds.select("seed", "subject", "fold"), on="subject")
        .with_columns(
            pl.struct("subject", "movie", "encoding")
            .map_elements(
                lambda r: box_path(r["subject"], r["movie"], r["encoding"]), return_dtype=pl.String
            )
            .alias("box")
        )
        .select(
            "seed",
            "fold",
            "subject",
            "movie",
            "encoding",
            "pool_good",
            "pool_quality",
            pl.col("sampling_rate_hz").alias("srate"),
            "tr_grid",
            "content_frac",
            "recovered",
            "box",
        )
        # fold -1 = never held out. With --folds-from that can now include a subject whose
        # run passes placement only on the new boxes (192439 MOVIE3_PA on mcsdc): train only.
        .filter(pl.col("fold") >= 0)
        .sort("seed", "fold", "subject", "movie")
    )
    test_rows.write_csv(OUT / "test_runs.tsv", separator="\t")

    support: list[dict[str, object]] = []
    for seed in SEEDS:
        fs = folds.filter(pl.col("seed") == seed)
        for k in range(K):
            held = set(fs.filter(pl.col("fold") == k)["subject"])
            sub = f"seed{seed}/fold{k}"
            mdir = OUT / "medians" / TRACE / sub
            ldir = OUT / "labels" / TRACE / sub
            support += build_fold(
                runs,
                held,
                mdir,
                ldir,
                min_contrib=params.min_contrib,
                tag={"trace": TRACE, "seed": seed, "fold": str(k), "n_held": len(held)},
            )
            train = run_list(placed, held, keep=False, label_dir=ldir)
            test = run_list(placed, held, keep=True, label_dir=None)
            if set(train["subject"]) & held:
                raise SystemExit(f"LEAK {sub}: a held-out subject is in the training list")
            (OUT / "train_runs" / f"seed{seed}").mkdir(parents=True, exist_ok=True)
            (OUT / "test_runs" / f"seed{seed}").mkdir(parents=True, exist_ok=True)
            train.write_csv(OUT / "train_runs" / f"seed{seed}" / f"fold{k}_all.csv")
            test.write_csv(OUT / "test_runs" / f"seed{seed}" / f"fold{k}.csv")
            support += build_inner(runs, placed, held, seed, k, min_contrib=params.min_contrib)
            good = test_rows.filter(
                (pl.col("seed") == seed) & (pl.col("fold") == k) & pl.col("pool_good")
            )
            print(
                f"seed {seed} fold {k}: held-out subjects {len(held)}, train runs "
                f"{train.height}, test runs {test.height} (GOOD {good.height}: "
                f"{dict(good['movie'].value_counts().sort('movie').iter_rows())})",
                flush=True,
            )

    # The release fold: nobody held out; must reproduce the Phase-1 reference median.
    mdir, ldir = OUT / "medians" / TRACE / "all", OUT / "labels" / TRACE / "all"
    support += build_fold(
        runs,
        set(),
        mdir,
        ldir,
        min_contrib=params.min_contrib,
        tag={"trace": TRACE, "seed": -1, "fold": "all", "n_held": 0},
    )
    for mv in NTR:
        if not np.allclose(
            np.load(mdir / f"{mv}.npy"),
            np.load(GM / "reference" / "median" / f"{mv}.npy"),
            equal_nan=True,
        ):
            raise SystemExit(f"release median of {mv} differs from the Phase-1 reference")
    (OUT / "train_runs").mkdir(exist_ok=True)
    run_list(placed, set(), keep=False, label_dir=ldir).write_csv(
        OUT / "train_runs" / "all_all.csv"
    )

    sup = pl.DataFrame(support)
    sup.write_csv(OUT / "fold_support.tsv", separator="\t")
    low = sup.filter(pl.col("frac_tr_label") < 0.9)
    if low.height:
        print(low)
        raise SystemExit("a fold median labels fewer than 90 % of TRs")
    with pl.Config(tbl_rows=60):
        print(
            sup.group_by("movie")
            .agg(
                pl.col("n_contrib_runs").min().alias("contrib_min"),
                pl.col("n_per_tr_min").min().alias("per_tr_min"),
                pl.col("frac_tr_label").min().alias("frac_label_min"),
            )
            .sort("movie")
        )
        print(
            folds.filter(pl.col("fold") >= 0)
            .group_by("seed", "fold")
            .agg(
                pl.len().alias("subjects"),
                pl.col("test_pool_good").sum().alias("good_subj"),
                pl.col("n_test_runs").sum().alias("good_runs"),
                pl.col("has_500hz").sum().alias("subj_500hz"),
                pl.col("has_fitted_grid").sum().alias("subj_fitted"),
                (pl.col("prod_fair") & pl.col("test_pool_good")).sum().alias("prod_fair"),
                pl.col("seed_offset").first(),
            )
            .sort("seed", "fold")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
