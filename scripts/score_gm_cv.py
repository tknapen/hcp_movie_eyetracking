# ruff: noqa: RUF001  (the dashboard text uses typographic minus, times and dashes)
"""Score the group-median deepMReye CV against each held-out subject's OWN gaze (analysis env).

The CV design is docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md, narrowed by the
PI (2026-12-05): one training label, trace A (the in-scanner GOOD median); GOOD test pool;
the offline experiment's median is a validation reference only.

For every test run of a held-out subject (gm_cv/test_runs.tsv) and every model with a
prediction for it, the prediction is scored against the subject's own conservative path
(primary), the fold's out-of-sample median, and the offline median, on movie-content TRs
(primary) and on all TRs. Models:

  A_all_A     fine-tuned on trace A, Nau et al. 2025 recipe (stageB_gm/A_all_A)
  pretrained  deepMReye datasets_1to6.h5, no fine-tuning (stageB_gm/pretrained)
  median      the fold's training median itself used as the prediction (stimulus-only null)
  production  the individually trained production model (stageB_mm_syn, salvage_syn):
              compared only on subjects it never trained on (prod_fair)

Writes data/generated/gm_cv/scores/{run_scores,subject_scores,summary,paired,offline,
ceiling,folds_fit}.tsv and results/dashboard/dash_gm_cv.html. ``--from-scores`` only redraws
the dashboard from the run_scores, offline, ceiling and folds_fit tables already written
(nothing is rescored or overwritten).

    uv run python scripts/score_gm_cv.py
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import segments
from hcpet.config import load_conservative_config
from hcpet.gmeval import (
    fisher_mean,
    paired_wilcoxon,
    pearson_finite,
    score_run,
    subject_bootstrap_ci,
)
from hcpet.viz import (
    ENC,
    INK,
    MUTED,
    NULL_C,
    STYLE,
    plot_decoded_path,
    plot_dot_rows,
    plot_identity_scatter,
    plot_paired_scores,
    plot_score_strips,
    plot_step_hists,
)

plt.switch_backend("Agg")

GEN = Path("data/generated")
CV = GEN / "gm_cv"
ROOT = GEN / "stageB_gm"
OFFLINE = GEN / "gm_offline" / "reference" / "median"
PROD_DIRS = [GEN / "stageB_mm_syn" / "pred", GEN / "salvage_syn" / "pred"]
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
SUBJ = {"subject": pl.String}
TRAINED = "A_all_A"
PRETRAINED = "pretrained"  # --pretrained: the pretrained baseline's model dir
LABEL = {
    "A_all_A": "A fine-tuned",
    "A_all_R": "R fine-tuned (regime)",
    "A_all_R@cal": "R fine-tuned, calibrated",
    "A_all_R_lr6e-5": "R fine-tuned (regime, lr 6e-5)",
    "A_all_R_lr6e-5@cal": "R fine-tuned, calibrated",
    "A_all_R_lr6e-5_mcsdc": "R fine-tuned (new boxes)",
    "A_all_R_lr6e-5_mcsdc@cal": "R fine-tuned, calibrated (new boxes)",
    "pretrained": "pretrained",
    "median": "median (null)",
    "production": "production",
}
R_COLS = (
    "r_own",
    "r_own_x",
    "r_own_y",
    "r_med",
    "null_med",
    "resid",
    "partial",
    "r_off_pred",
    "r_off_own",
)
MEAN_COLS = ("euc_own", "euc_med", "gain_over_null", "amp_x", "amp_y", "euc_own_rescaled")
MIN_GAIN = 0.02  # pre-registered effect size (CV plan §7)


def load_pred(path: Path, n: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    p = np.load(path).astype(np.float64)
    out = np.full((n, 2), np.nan)
    k = min(n, p.shape[0])
    out[:k] = p[:k]
    return out


def prod_pred(subject: str, movie: str) -> np.ndarray | None:
    for d in PROD_DIRS:
        p = load_pred(d / f"pred_{subject}_{movie}.npy", NTR[movie])
        if p is not None:
            return p
    return None


def own_path(subject: str, movie: str) -> np.ndarray:
    return (
        pl.read_parquet(GEN / "gm" / "conservative" / movie / f"{subject}.parquet")
        .select("gaze_x_dva_c", "gaze_y_dva_c")
        .fill_null(np.nan)
        .to_numpy()
        .astype(np.float64)
    )


def r_xy(a: np.ndarray, b: np.ndarray, mask: np.ndarray, min_n: int) -> float:
    return float(np.mean([pearson_finite(a[:, i], b[:, i], mask, min_n=min_n) for i in (0, 1)]))


def fig_html(fig: plt.Figure, alt: str = "") -> str:
    """The figure as an embedded SVG image (vector: sharp at any zoom)."""
    b = io.BytesIO()
    fig.savefig(b, format="svg", bbox_inches="tight")
    plt.close(fig)
    data = base64.b64encode(b.getvalue()).decode()
    return (
        f'<img style="max-width:100%;height:auto" alt="{html.escape(alt)}" '
        f'src="data:image/svg+xml;base64,{data}"/>'
    )


def table_html(df: pl.DataFrame, digits: int = 3) -> str:
    def fmt(v: object) -> str:
        if isinstance(v, float):
            return "" if not np.isfinite(v) else f"{v:.{digits}f}"
        return html.escape(str(v))

    head = "".join(f"<th>{html.escape(c)}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in row) + "</tr>" for row in df.iter_rows()
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


CAL = "@cal"  # model-name suffix: the inner-validation-calibrated predictions (pred_cal/)


def pred_file(model: str, seed: int, fold: int, subject: str, movie: str) -> Path:
    """A model's prediction for one test run; ``<model>@cal`` reads its pred_cal/ copy."""
    base, sub = (model.removesuffix(CAL), "pred_cal") if model.endswith(CAL) else (model, "pred")
    return ROOT / base / f"seed{seed}" / f"fold{fold}" / sub / f"pred_{subject}_{movie}.npy"


def discover_models(include_tags: bool, only: list[str] | None = None) -> list[str]:
    names = sorted(
        d.name for d in ROOT.iterdir() if d.is_dir() and any(d.glob("seed*/fold*/pred/pred_*.npy"))
    )
    wanted = only if only is not None else ["A_all_A", "pretrained", TRAINED]
    keep = [n for n in names if (include_tags and only is None) or n in wanted]
    cal = [n + CAL for n in keep if any((ROOT / n).glob("seed*/fold*/pred_cal/pred_*.npy"))]
    return keep + cal


def score_runs(models: list[str], min_n: int) -> pl.DataFrame:
    tests = pl.read_csv(CV / "test_runs.tsv", separator="\t", schema_overrides=SUBJ)
    # fold -1: a subject the (frozen) folds never hold out; gm_cv_mcsdc's first build listed one
    # such run (build_gm_cv.py now drops them). No model predicts it, so it is not a test run.
    tests = tests.filter(pl.col("fold") >= 0)
    folds = pl.read_csv(CV / "folds.tsv", separator="\t", schema_overrides=SUBJ)
    tests = tests.join(
        folds.select("seed", "subject", "prod_fair", "in_prod_train"), on=["seed", "subject"]
    )
    seeds_done = {
        int(p.name.removeprefix("seed"))
        for m in models
        for p in (ROOT / m.removesuffix(CAL)).glob("seed*")
        if any(p.glob("fold*/pred/pred_*.npy"))
    }
    tests = tests.filter(pl.col("seed").is_in(sorted(seeds_done)))
    content = {
        m: segments.content_tr_mask(segments.build_segment_table(m, n)).to_numpy()
        for m, n in NTR.items()
    }
    offline = {m: np.load(OFFLINE / f"{m}.npy") for m in NTR}
    rows = []
    for t in tests.iter_rows(named=True):
        s, mv, seed, k = t["subject"], t["movie"], t["seed"], t["fold"]
        own = own_path(s, mv)
        med = np.load(CV / "medians" / "A" / f"seed{seed}" / f"fold{k}" / f"{mv}.npy")
        preds: dict[str, np.ndarray | None] = {
            m: load_pred(pred_file(m, seed, k, s, mv), NTR[mv]) for m in models
        }
        preds["median"] = med
        preds["production"] = prod_pred(s, mv) if t["prod_fair"] else None
        for model, pred in preds.items():
            if pred is None:
                continue
            for scope, mask in (("content", content[mv]), ("all", np.ones(NTR[mv], bool))):
                sc = score_run(pred, own, med, offline[mv], mask, min_n=min_n)
                rows.append({**t, "model": model, "scope": scope, **sc})
    return pl.DataFrame(rows)


def subject_scores(runs: pl.DataFrame) -> pl.DataFrame:
    """Per (pool, scope, model, subject): Fisher-z mean of r over runs, mean over seeds."""
    rows = []
    for pool in ("good", "quality"):
        for scope in ("content", "all"):
            for model in runs["model"].unique().sort():
                cols = {
                    c: per_subject_all_enc(runs, pool, scope, model, c)
                    for c in (*R_COLS, *MEAN_COLS)
                }
                rows.extend(
                    {"pool": pool, "scope": scope, "model": model, "subject": subj}
                    | {c: cols[c].get(subj, float("nan")) for c in cols}
                    for subj in sorted(cols["r_own"])
                )
    return pl.DataFrame(rows)


def per_subject_all_enc(
    runs: pl.DataFrame, pool: str, scope: str, model: str, col: str
) -> dict[str, float]:
    sel = runs.filter(
        pl.col(f"pool_{pool}") & (pl.col("scope") == scope) & (pl.col("model") == model)
    )
    out: dict[str, list[float]] = {}
    for (subj, _seed), g in sel.group_by("subject", "seed"):
        out.setdefault(str(subj), []).append(
            fisher_mean(g[col].to_numpy())
            if col in R_COLS
            else float(np.nanmean(g[col].to_numpy()))
        )
    return {s: float(np.mean(v)) for s, v in out.items()}


def summary(runs: pl.DataFrame, models: list[str]) -> pl.DataFrame:
    rows = []
    for pool in ("good", "quality"):
        for scope in ("content", "all"):
            for model in ["median", *models, "production"]:
                for enc in ("all", "AP", "PA"):
                    sel = runs if enc == "all" else runs.filter(pl.col("encoding") == enc)
                    vals = {
                        c: per_subject_all_enc(sel, pool, scope, model, c)
                        for c in (
                            "r_own",
                            "euc_own",
                            "gain_over_null",
                            "resid",
                            "r_off_pred",
                            "r_off_own",
                            "amp_x",
                            "amp_y",
                            "euc_own_rescaled",
                        )
                    }
                    if not vals["r_own"]:
                        continue
                    r = vals["r_own"]
                    lo, hi = subject_bootstrap_ci(r)
                    med = lambda d: float(np.nanmedian(list(d.values()))) if d else float("nan")  # noqa: E731
                    rows.append(
                        {
                            "pool": pool,
                            "scope": scope,
                            "model": LABEL.get(model, model),
                            "encoding": enc,
                            "n_subjects": len(r),
                            "r_own": med(r),
                            "ci_lo": lo,
                            "ci_hi": hi,
                            "euc_own_dva": med(vals["euc_own"]),
                            "gain_over_null": med(vals["gain_over_null"]),
                            "resid": med(vals["resid"]),
                            "r_off_pred": med(vals["r_off_pred"]),
                            "r_off_own": med(vals["r_off_own"]),
                            "amp_x": med(vals["amp_x"]),
                            "amp_y": med(vals["amp_y"]),
                            "euc_rescaled_dva": med(vals["euc_own_rescaled"]),
                        }
                    )
    return pl.DataFrame(rows)


def paired(runs: pl.DataFrame, models: list[str]) -> pl.DataFrame:
    rows = []
    pairs = [
        (TRAINED, "median"),
        (TRAINED, PRETRAINED),
        (PRETRAINED, "median"),
        (TRAINED, "production"),
    ]
    pairs = [p for p in pairs if all(m in [*models, "median", "production"] for m in p)]
    for pool in ("good", "quality"):
        for scope in ("content", "all"):
            for enc in ("all", "AP", "PA"):
                sel = runs if enc == "all" else runs.filter(pl.col("encoding") == enc)
                for a, b in pairs:
                    for col in ("r_own", "euc_own"):
                        x = per_subject_all_enc(sel, pool, scope, a, col)
                        y = per_subject_all_enc(sel, pool, scope, b, col)
                        if not x or not y:
                            continue
                        res = paired_wilcoxon(x, y)
                        keys = sorted(
                            k
                            for k in x.keys() & y.keys()
                            if np.isfinite(x[k]) and np.isfinite(y[k])
                        )
                        d = {k: x[k] - y[k] for k in keys}
                        lo, hi = subject_bootstrap_ci(d)
                        rows.append(
                            {
                                "pool": pool,
                                "scope": scope,
                                "encoding": enc,
                                "metric": col,
                                "a": LABEL.get(a, a),
                                "b": LABEL.get(b, b),
                                "n": int(res["n"]),
                                "median_a": float(np.median([x[k] for k in keys]))
                                if keys
                                else float("nan"),
                                "median_b": float(np.median([y[k] for k in keys]))
                                if keys
                                else float("nan"),
                                "median_diff": res["median_diff"],
                                "ci_lo": lo,
                                "ci_hi": hi,
                                "p": res["p"],
                                "rank_biserial": res["rank_biserial"],
                            }
                        )
    if not rows:
        return pl.DataFrame(
            schema={
                "pool": pl.String,
                "scope": pl.String,
                "encoding": pl.String,
                "metric": pl.String,
                "a": pl.String,
                "b": pl.String,
                "n": pl.Int64,
                "median_a": pl.Float64,
                "median_b": pl.Float64,
                "median_diff": pl.Float64,
                "ci_lo": pl.Float64,
                "ci_hi": pl.Float64,
                "p": pl.Float64,
                "rank_biserial": pl.Float64,
            }
        )
    return pl.DataFrame(rows)


def offline_validation(runs: pl.DataFrame, models: list[str], min_n: int) -> pl.DataFrame:
    """§5.1: label vs offline, and the decoded GROUP path (median over held-out GOOD runs)."""
    content = {
        m: segments.content_tr_mask(segments.build_segment_table(m, n)).to_numpy()
        for m, n in NTR.items()
    }
    offline = {m: np.load(OFFLINE / f"{m}.npy") for m in NTR}
    tests = (
        runs.filter(pl.col("pool_good") & (pl.col("scope") == "content"))
        .select("seed", "fold", "subject", "movie")
        .unique()
    )
    rows = []
    for seed in sorted(tests["seed"].unique()):
        for mv in NTR:
            t = tests.filter((pl.col("seed") == seed) & (pl.col("movie") == mv))
            labels = [
                r_xy(
                    np.load(CV / "medians" / "A" / f"seed{seed}" / f"fold{k}" / f"{mv}.npy"),
                    offline[mv],
                    content[mv],
                    min_n,
                )
                for k in range(5)
            ]
            row = {
                "seed": seed,
                "movie": mv,
                "n_runs": t.height,
                "r_off_label_A": float(np.mean(labels)),
            }
            own = [own_path(s, mv) for s in t["subject"]]
            row["r_off_group_own"] = r_xy(
                np.nanmedian(np.stack([o - np.nanmedian(o, 0) for o in own]), 0),
                offline[mv],
                content[mv],
                min_n,
            )
            for m in models:
                ps = []
                for s, k in t.select("subject", "fold").iter_rows():
                    p = load_pred(pred_file(m, seed, k, s, mv), NTR[mv])
                    if p is not None:
                        ps.append(p - np.nanmedian(p, 0))
                row[f"r_off_group_{m}"] = (
                    r_xy(np.nanmedian(np.stack(ps), 0), offline[mv], content[mv], min_n)
                    if ps
                    else float("nan")
                )
            rows.append(row)
    return pl.DataFrame(rows)


def test_retest_ceiling(runs: pl.DataFrame, min_n: int) -> pl.DataFrame:
    """Own gaze on the validation clip (identical at the end of all 4 movies), run vs run."""
    val = {}
    for m, n in NTR.items():
        seg = segments.build_segment_table(m, n)
        val[m] = np.flatnonzero((seg["segment"] == "validation_clip").to_numpy())
    good = runs.filter(pl.col("pool_good")).select("subject", "movie").unique()
    rows = []
    for (subj,), g in good.group_by("subject"):
        movies = sorted(g["movie"])
        rs = []
        for a, b in combinations(movies, 2):
            n = min(len(val[a]), len(val[b]))
            pa, pb = own_path(str(subj), a)[val[a][:n]], own_path(str(subj), b)[val[b][:n]]
            rs.append(r_xy(pa, pb, np.ones(n, bool), min(min_n, 60)))
        if rs:
            rows.append(
                {"subject": str(subj), "n_pairs": len(rs), "r_retest": fisher_mean(np.array(rs))}
            )
    return pl.DataFrame(
        rows, schema={"subject": pl.String, "n_pairs": pl.Int64, "r_retest": pl.Float64}
    )


def fit_info(models: list[str]) -> pl.DataFrame:
    rows = []
    for m in models:
        for j in sorted((ROOT / m).glob("seed*/fold*/run.json")):
            d = json.loads(j.read_text())
            rows.append(
                {
                    "model": m,
                    "seed": d["seed"],
                    "fold": d["fold"],
                    "steps": d["settings"]["steps"],
                    "n_train_runs": d["n_train"],
                    "n_pred_runs": d["n_pred"],
                    "fit_min": d["fit_s"] / 60,
                }
            )
    return pl.DataFrame(rows)


def verdict(pr: pl.DataFrame) -> list[str]:
    """The pre-registered rule (CV plan §7), applied to the one trained trace."""

    def get(a: str, b: str, enc: str = "all", metric: str = "r_own") -> dict | None:
        s = pr.filter(
            (pl.col("pool") == "good")
            & (pl.col("scope") == "content")
            & (pl.col("encoding") == enc)
            & (pl.col("metric") == metric)
            & (pl.col("a") == a)
            & (pl.col("b") == b)
        )
        return s.row(0, named=True) if s.height else None

    out = []
    A = LABEL.get(TRAINED, TRAINED)
    for b, what in (
        ("median (null)", "the median-as-prediction null (must beat, p < 0.05)"),
        ("pretrained", "pretrained deepMReye"),
    ):
        r = get(A, b)
        if r is None:
            continue
        win = r["p"] < 0.05 and r["median_diff"] > 0
        big = r["median_diff"] >= MIN_GAIN and r["ci_lo"] > 0
        out.append(
            f"<b>{'BEATS' if win else 'does NOT beat'}</b> {what}: median Δr = {r['median_diff']:+.3f} "
            f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}], p = {r['p']:.2g}, n = {r['n']} subjects"
            + ("" if not win else f"; effect {'≥' if big else '<'} {MIN_GAIN} with CI > 0")
        )
    for enc in ("AP", "PA", "all"):
        r = get(A, "production", enc)
        if r is None:
            continue
        ok = r["median_a"] >= r["median_b"]
        out.append(
            f"Release gate vs production ({enc}, fair subjects only): "
            f"<b>{'PASS' if ok else 'FAIL'}</b>: median r {r['median_a']:.3f} vs {r['median_b']:.3f} "
            f"(Δ {r['median_diff']:+.3f}, p = {r['p']:.2g}, n = {r['n']})"
        )
    return out


CSS = """
body{font-family:system-ui,sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;color:#222;line-height:1.45}
table{border-collapse:collapse;font-size:12px;margin:.6em 0}td,th{border:1px solid #ccc;padding:3px 7px;text-align:right}
th{background:#f3f3f3}td:first-child,th:first-child{text-align:left}h2{margin-top:1.8em;border-bottom:1px solid #ddd}
.v{background:#f6f9ff;border-left:4px solid #36c;padding:.6em 1em}.note{color:#555;font-size:13px}
.cap{color:#555;font-size:13px;margin:.2em 0 1.2em;max-width:80ch}
.key{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 8px;vertical-align:-1px}
img{display:block;margin:.6em 0}
"""


def describe(pretrained: str) -> str:
    """The dashboard's opening note: what was trained, on which boxes, and how it is tested."""
    test = (
        "Test: each held-out GOOD run against the subject's <b>own</b> conservative gaze, "
        "movie-content TRs, per subject the Fisher-z mean over runs (and over seeds). The "
        "offline experiment's median is used only as validation."
    )
    if TRAINED == "A_all_A":
        return (
            "Label: trace A, the in-scanner GOOD group median (PI, 2026-12-05). Recipe: Nau et al. "
            "2025 (1 × 5000 steps, lr 2e-6, augmentation, batch 8), deepMReye 0.5.0 from "
            "datasets_1to6.h5, on v050 eye boxes. 5 subject-grouped folds (seed 0); each fold's "
            "median and training scans exclude its test subjects. " + test
        )
    return (
        f"Model under evaluation: <b>{html.escape(LABEL[TRAINED])}</b> (<code>{TRAINED}</code>), "
        f"trained on trace A, the in-scanner GOOD group median; pretrained baseline "
        f"<code>{html.escape(pretrained)}</code>; CV directory <code>{html.escape(str(CV))}</code>. "
        "5 subject-grouped folds per seed; each fold's median and training scans exclude its "
        "test subjects. " + test
    )


def main(argv: list[str] | None = None) -> int:
    global TRAINED, CV, PRETRAINED
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--include-tags", action="store_true", help="also score tagged dirs (smoke)")
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_cv.html"))
    ap.add_argument("--trained", default="A_all_A", help="model dir of the fine-tuned trace")
    ap.add_argument(
        "--cv-dir", type=Path, default=CV, help="CV directory (test runs, medians, scores/)"
    )
    ap.add_argument(
        "--pretrained",
        default="pretrained",
        help="model dir of the pretrained baseline (e.g. pretrained_mcsdc for other boxes); "
        "with a non-default value only it and --trained are scored",
    )
    ap.add_argument(
        "--from-scores",
        action="store_true",
        help="redraw the dashboard from <cv-dir>/scores (rescore nothing, write no table)",
    )
    args = ap.parse_args(argv)
    TRAINED, CV, PRETRAINED = args.trained, args.cv_dir, args.pretrained
    LABEL.setdefault(TRAINED, TRAINED)
    LABEL.setdefault(TRAINED + CAL, f"{LABEL[TRAINED]}, calibrated")
    only = None
    if args.pretrained != "pretrained":
        LABEL[args.pretrained] = "pretrained"
        only = [args.pretrained, TRAINED]
    min_n = load_conservative_config().min_scored_trs
    models = discover_models(args.include_tags, only)
    if not models:
        raise SystemExit(f"no predictions under {ROOT}")
    out = CV / "scores"
    out.mkdir(parents=True, exist_ok=True)

    if args.from_scores:
        read = lambda name, **kw: pl.read_csv(out / name, separator="\t", **kw)  # noqa: E731
        runs = read("run_scores.tsv", schema_overrides=SUBJ)
        models = [m for m in models if m in set(runs["model"])]
        summ, pr = summary(runs, models), paired(runs, models)
        off = read("offline.tsv")
        ceil = read("ceiling.tsv", schema_overrides=SUBJ)
        fits = read("folds_fit.tsv")
    else:
        runs = score_runs(models, min_n)
        runs.write_csv(out / "run_scores.tsv", separator="\t")
        subj = subject_scores(runs)
        subj.write_csv(out / "subject_scores.tsv", separator="\t")
        summ = summary(runs, models)
        summ.write_csv(out / "summary.tsv", separator="\t")
        pr = paired(runs, models)
        pr.write_csv(out / "paired.tsv", separator="\t")
        off = offline_validation(runs, models, min_n)
        off.write_csv(out / "offline.tsv", separator="\t")
        ceil = test_retest_ceiling(runs, min_n)
        ceil.write_csv(out / "ceiling.tsv", separator="\t")
        fits = fit_info(models)
        fits.write_csv(out / "folds_fit.tsv", separator="\t")
    with pl.Config(tbl_rows=40, tbl_cols=20):
        print(summ.filter((pl.col("pool") == "good") & (pl.col("scope") == "content")))
        print(
            pr.filter(
                (pl.col("pool") == "good")
                & (pl.col("scope") == "content")
                & (pl.col("metric") == "r_own")
            )
        )
        print(off)
    lines = verdict(pr)
    for v in lines:
        print(v.replace("<b>", "").replace("</b>", ""))
    with plt.rc_context(STYLE):
        page = dashboard(runs, models, summ, pr, off, ceil, fits, lines, args.pretrained)
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(page)
    print(f"wrote {args.html}")
    return 0


def dashboard(
    runs: pl.DataFrame,
    models: list[str],
    summ: pl.DataFrame,
    pr: pl.DataFrame,
    off: pl.DataFrame,
    ceil: pl.DataFrame,
    fits: pl.DataFrame,
    lines: list[str],
    pretrained: str,
) -> str:
    """The HTML page: verdict, tables and figures (drawn in the project style)."""
    cal = TRAINED + CAL
    rest = [m for m in models if m not in (TRAINED, cal)]
    shown = ["median", *[m for m in (TRAINED, cal) if m in models], *rest, "production"]
    lab = {m: LABEL.get(m, m) for m in shown}
    A = lab[TRAINED]
    colors = {lab["median"]: NULL_C, A: INK, lab.get(cal, cal): INK}
    good_c = lambda m, c="r_own": per_subject_all_enc(runs, "good", "content", m, c)  # noqa: E731
    cap = lambda t: f"<p class='cap'>{t}</p>"  # noqa: E731
    title = "Group-median deepMReye: cross-validation" + (
        ", stage 1" if TRAINED == "A_all_A" else f": {html.escape(A)}"
    )
    parts = [
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style></head><body>",
        f"<h1>{title}</h1>",
        f"<p class='note'>{describe(pretrained)}</p>",
        "<p class='note'>In every figure: <span class='key' style='background:#191919'></span>"
        f"the model under evaluation ({html.escape(A)}), <span class='key' style='background:{NULL_C}'>"
        "</span>the group-median null, <span class='key' style='background:#9c9c9c'></span>"
        f"other models; by encoding <span class='key' style='background:{ENC['AP']}'></span>AP, "
        f"<span class='key' style='background:{ENC['PA']}'></span>PA.</p>",
        "<h2>Verdict (pre-registered rule, CV plan §7)</h2><div class='v'>"
        + "<br>".join(lines or ["no paired comparison available yet"])
        + "</div>",
    ]
    s1 = summ.filter((pl.col("pool") == "good") & (pl.col("scope") == "content"))
    parts += [
        "<h2>Scores, GOOD test pool, content TRs</h2>",
        table_html(s1.drop("pool", "scope", "amp_x", "amp_y", "euc_rescaled_dva")),
    ]
    null_r = good_c("median")
    # three panels side by side while the columns fit; with more models, one per row
    wide = len([m for m in shown if good_c(m)]) <= 5
    fig, axs = plt.subplots(
        *((1, 3) if wide else (3, 1)),
        figsize=(16, 4.8) if wide else (11, 14),
        constrained_layout=True,
    )
    plot_score_strips(
        {lab[m]: np.array(list(good_c(m).values())) for m in shown if good_c(m)},
        ax=axs[0],
        ylabel="r with own gaze (per subject)",
        title="Correlation with own gaze",
        colors=colors,
        ref=float(np.median(list(null_r.values()))) if null_r else None,
        ref_label="null median",
        show_n=True,
    )
    null_e = good_c("median", "euc_own")
    plot_score_strips(
        {lab[m]: np.array(list(good_c(m, "euc_own").values())) for m in shown if good_c(m)},
        ax=axs[1],
        ylabel="median error (dva, centred), lower is better",
        title="Euclidean error",
        colors=colors,
        ref=float(np.median(list(null_e.values()))) if null_e else None,
        ref_label="null median",
        show_n=True,
    )
    plot_score_strips(
        {lab[m]: np.array(list(good_c(m, "resid").values())) for m in [*shown[1:]] if good_c(m)},
        ax=axs[2],
        ylabel="r(prediction − median, own − median)",
        title="Individual decoding beyond the median",
        colors=colors,
        show_n=True,
    )
    parts += [
        fig_html(fig, "Per-subject scores of each model, box and strip plots"),
        cap(
            "One dot per subject (GOOD pool, content TRs); box: quartiles, thick line: median "
            "(written above). The aqua line is the null's median. Calibration rescales the "
            "prediction's amplitude, so it leaves r unchanged but not the error or the residual "
            "decoding."
        ),
    ]
    amp = s1.select(
        "model", "encoding", "n_subjects", "amp_x", "amp_y", "euc_own_dva", "euc_rescaled_dva"
    )
    parts += [
        "<h2>Prediction amplitude</h2>",
        "<p class='note'><i>amp_x, amp_y</i>: SD of the prediction over SD of the fold's out-of-sample median, per run "
        "and axis (1 = the label's amplitude; &lt; 1 = compressed towards the centre); per subject the mean over runs, "
        "then the median over subjects. <i>euc_rescaled_dva</i>: the error against own gaze after stretching each "
        "run's prediction per axis to the median's SD. It uses no test-subject data, and shows how much of the error is "
        "amplitude rather than shape. Correlations are unaffected by amplitude.</p>",
        table_html(amp),
    ]
    n_amp = len([m for m in shown if m != "median" and good_c(m)])
    fig, axs = plt.subplots(
        *((1, 2) if n_amp <= 4 else (2, 1)),
        figsize=(11, 4.4) if n_amp <= 4 else (11, 9.6),
        constrained_layout=True,
    )
    for ax, col in zip(axs, ("amp_x", "amp_y"), strict=True):
        plot_score_strips(
            {
                lab[m]: np.array(list(good_c(m, col).values()))
                for m in shown
                if m != "median" and good_c(m)
            },
            ax=ax,
            ylabel="SD(prediction) / SD(median)",
            title=f"Amplitude, {'horizontal' if col == 'amp_x' else 'vertical'}",
            colors=colors,
            ref=1.0,
            ref_label="= the median's amplitude",
            show_n=True,
        )
    parts += [
        fig_html(fig, "Prediction amplitude relative to the median, per subject"),
        cap(
            "One dot per subject. Below the aqua line the prediction is compressed towards the centre."
        ),
    ]

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.9), constrained_layout=True)
    for ax, ref, ttl in zip(
        axs,
        ("median", pretrained, "production"),
        ("vs the median null", "vs pretrained", "vs production, fair subjects"),
        strict=True,
    ):
        if TRAINED in models and good_c(ref):
            plot_paired_scores(
                good_c(TRAINED),
                good_c(ref),
                ax=ax,
                label_new=A,
                label_old=lab.get(ref, LABEL.get(ref, ref)),
                title=ttl,
            )
        else:
            ax.set_axis_off()
    parts += [
        "<h2>Paired, per subject</h2>",
        fig_html(fig, f"{A} against each reference, one dot per subject"),
        cap(
            f"One dot per subject; above the grey line {html.escape(A)} scores higher. "
            "Fair subjects: those production never trained on."
        ),
    ]
    pr1 = pr.filter((pl.col("pool") == "good") & (pl.col("scope") == "content"))
    parts.append(table_html(pr1.drop("pool", "scope")))

    # by movie
    bym = (
        runs.filter(pl.col("pool_good") & (pl.col("scope") == "content"))
        .group_by("model", "movie", "encoding")
        .agg(pl.col("r_own").median(), pl.len().alias("n_runs"))
    )
    order = [("MOVIE1", "AP"), ("MOVIE4", "AP"), ("MOVIE2", "PA"), ("MOVIE3", "PA")]
    rows: dict[str, dict[str, float]] = {}
    for mv, enc in order:
        d = bym.filter(pl.col("movie") == mv)
        n = d.filter(pl.col("model") == TRAINED)["n_runs"]
        key = f"{mv} · {enc}" + (f"  (n = {n[0]} runs)" if n.len() else "")
        rows[key] = {lab.get(m, m): v for m, v in zip(d["model"], d["r_own"], strict=True)}
    styles: dict[str, dict[str, object]] = {
        lab["median"]: {"marker": "|", "s": 260, "color": NULL_C, "linewidths": 2.5},
        A: {"marker": "o", "s": 70, "color": INK, "edgecolors": "white", "linewidths": 1.2},
        "production": {
            "marker": "o",
            "s": 70,
            "facecolors": "none",
            "edgecolors": MUTED,
            "linewidths": 1.8,
        },
    }
    fig, ax = plt.subplots(figsize=(8, 3.2), constrained_layout=True)
    plot_dot_rows(rows, styles=styles, ax=ax, xlabel="median r with own gaze (runs)", label=A)
    pre = bym.filter(pl.col("model") == pretrained)["r_own"]
    parts += [
        "<h2>By movie</h2>",
        fig_html(fig, "Median r per movie for the null, the model and production"),
        cap(
            "Median over the GOOD test runs of each movie; MOVIE1 and 4 are AP runs, MOVIE2 and 3 PA. "
            + (
                f"Pretrained (r {pre.min():.2f}–{pre.max():.2f}) is off this scale; "
                if pre.len()
                else ""
            )
            + "calibration leaves r unchanged."
        ),
    ]

    # offline validation
    parts += [
        "<h2>Validation against the offline experiment (never used to decide)</h2>",
        "<p class='note'>r with the offline median (21 other people, desktop EyeLink), content TRs, mean of x and y. "
        "<i>r_off_label_A</i>: the fold training medians; <i>r_off_group_*</i>: the median over all held-out GOOD runs "
        "of the decoded paths (or of the own gaze). Per run, below: the decoded path's r with the offline median "
        "against the own gaze's.</p>",
        table_html(off),
    ]
    if TRAINED in models:
        sel = runs.filter(
            pl.col("pool_good") & (pl.col("scope") == "content") & (pl.col("model") == TRAINED)
        )
        flag = float(np.nanmedian((sel["r_off_pred"] - sel["r_off_own"]).to_numpy()))
        fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
        plot_identity_scatter(
            {
                enc: (
                    sel.filter(pl.col("encoding") == enc)["r_off_own"].to_numpy(),
                    sel.filter(pl.col("encoding") == enc)["r_off_pred"].to_numpy(),
                )
                for enc in ("AP", "PA")
            },
            colors=ENC,
            ax=ax,
            xlabel="own gaze: r with the offline median",
            ylabel=f"{A}: r with the offline median",
            title="Per run",
            note=f"median difference {flag:+.3f}\n(flag below −0.05)",
        )
        parts.append(fig_html(fig, "Per run: decoded vs own gaze, r with the offline median"))
        parts.append(
            f"<p>Flag rule (§5.1): median Δ(pred − own) < −0.05 → <b>{'FLAG' if flag < -0.05 else 'no flag'}</b> ({flag:+.3f}).</p>"
        )

    # ceiling
    if ceil.height and TRAINED in models:
        fig, ax = plt.subplots(figsize=(7.5, 3.4), constrained_layout=True)
        plot_step_hists(
            {
                "own gaze, run vs run (validation clip)": ceil["r_retest"].drop_nans().to_numpy(),
                f"{A} vs own gaze": np.array(list(good_c(TRAINED).values())),
            },
            colors={"own gaze, run vs run (validation clip)": MUTED, f"{A} vs own gaze": INK},
            bins=np.linspace(-0.2, 1, 25),
            ax=ax,
            xlabel="r",
            ylabel="subjects",
        )
        parts += [
            "<h2>Test–retest ceiling</h2>",
            f"<p class='note'>The ~83 s validation clip closes all four movies. For the {ceil.height} GOOD subjects with ≥ 2 test runs, "
            f"own gaze on it correlates run to run at median r = {float(ceil['r_retest'].median()):.2f}: "
            "how reproducible a person's own path is.</p>",
            fig_html(fig, "Distribution of run-to-run r of own gaze and of the model's r"),
            cap("Triangles mark each distribution's median."),
        ]

    # examples
    if TRAINED in models:
        sc = sorted(((v, k) for k, v in good_c(TRAINED).items() if np.isfinite(v)))
        picks = [sc[0], sc[len(sc) // 2], sc[-1]] if len(sc) >= 3 else sc
        parts.append("<h2>Examples: worst, median and best subject</h2>")
        for (v, s), which in zip(picks, ("Worst", "Median", "Best"), strict=False):
            r = runs.filter(
                (pl.col("subject") == s)
                & (pl.col("model") == TRAINED)
                & pl.col("pool_good")
                & (pl.col("scope") == "content")
                & (pl.col("seed") == 0)
            ).row(0, named=True)
            mv, k = r["movie"], r["fold"]
            pred = load_pred(
                ROOT / TRAINED / "seed0" / f"fold{k}" / "pred" / f"pred_{s}_{mv}.npy", NTR[mv]
            )
            med = np.load(CV / "medians" / "A" / "seed0" / f"fold{k}" / f"{mv}.npy")
            fig, axs = plt.subplots(2, 1, figsize=(11, 4.2), sharex=True, constrained_layout=True)
            plot_decoded_path(
                own_path(s, mv),
                pred,
                med,
                axes=(axs[0], axs[1]),
                title=f"{which} subject: {s}, {mv} ({r['encoding']}); subject r = {v:.2f}, "
                f"this run r = {r['r_own']:.2f}",
            )
            parts.append(fig_html(fig, f"{which} subject's gaze path, decoded and own"))
        parts.append(
            cap(
                "Each series centred on its own median, as scored. Grey: the subject's own gaze; "
                "aqua: the fold's training median (the null); black: the decoded path."
            )
        )

    # quality pool + all-TR scope + fits
    parts += [
        "<h2>Reported, not decisive: the unselected quality pool and all TRs</h2>",
        table_html(
            summ.filter(~((pl.col("pool") == "good") & (pl.col("scope") == "content"))).filter(
                pl.col("encoding") == "all"
            )
        ),
        "<h2>Folds and fits</h2>",
        table_html(
            pl.read_csv(CV / "folds.tsv", separator="\t", schema_overrides=SUBJ)
            .filter((pl.col("seed") == 0) & (pl.col("fold") >= 0))
            .group_by("fold")
            .agg(
                pl.len().alias("subjects"),
                pl.col("n_test_runs").sum().alias("GOOD_runs"),
                pl.col("has_500hz").sum(),
                (pl.col("prod_fair") & pl.col("test_pool_good")).sum().alias("prod_fair"),
            )
            .sort("fold")
        ),
        table_html(fits) if fits.height else "",
        f"<p class='note'>Files: {html.escape(str(CV))}/scores/*.tsv. Code: scripts/score_gm_cv.py, "
        "scripts/stageB_gm_train.py, scripts/build_gm_cv.py, src/hcpet/gmeval.py, src/hcpet/viz.py.</p>"
        "</body></html>",
    ]
    return "\n".join(parts)


if __name__ == "__main__":
    sys.exit(main())
