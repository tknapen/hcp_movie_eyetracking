"""Titrate the in-scanner run selection to the precision of the offline experiment.

The PI (2026-12-05): "Lets also use the offline dataset as a selection target. The rationale
being that we want to titrate the in scanner data selection such that it approximates the
precision of a bespoke offline experiment."

Precision of one run = rho1, the single-subject reliability: the Spearman-Brown fit through
the split-half curve of a pool's group medians (hcpet.gmcompare, as in
compare_gaze_references.py), on movie-content TRs. The target is the offline pool's rho1
(every offline run that cleaned), with a jackknife SE over its runs.

The pool to titrate is every usable in-scanner run that the combined trace (C) uses: it
cleaned, passed the clock/marker or fitted-grid gate and kept >= contrib_min_tr_frac of its
TRs, whatever its Stage-A tier. A rule keeps the runs at or beyond a threshold on one
quality metric that looks at no external reference:

  tr_kept     fraction of TRs kept by the conservative cleaner          (higher is better)
  jitter      median |TR-to-TR change| of the run minus the leave-one-out median of the
              in-scanner pool, x and y averaged: fast noise              (lower is better)
  edge        fraction of samples lost at the screen edge                (lower is better)
  composite   mean percentile rank of tr_kept and jitter                 (higher is better)

Each rule's thresholds are global (one value for all four movies), set at the quantiles of
the metric over the whole pool that keep 100 %, 95 %, ... 15 % of it. A rule is MATCHED at
its loosest threshold where the selected runs' rho1, averaged over movies, reaches the
offline rho1 averaged over movies (running mean over 3 thresholds, so one noisy point
cannot set it). Per movie matches are reported too.

The second yardstick, per run, is r_cross: r (x, y averaged) of the run with the OTHER
dataset's median, divided by the root of that median's split-half reliability:
in-scanner runs vs the offline median, offline runs vs the in-scanner pool's median.
Each rule is also matched on it: on the kept runs' median r_cross (a typical offline run)
and on its 10th percentile (the offline experiment's bad runs), means over movies.

The selection at the primary rule's match (tr_kept) is built into a fourth candidate trace,
D = offline-matched in-scanner median, the same way as A, B and C, and counted as a
candidate CV test pool (with a placed v050 box and content_frac >= test_min_content_frac).

Writes data/generated/gm_titrate/{runs,curves,match,pool}.tsv, reference/ (trace D) and
results/dashboard/dash_gm_titrate.html.

    uv run python scripts/titrate_offline_target.py
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet.config import ConservativeParams
from hcpet.conservative import center_run, group_median_path, pearson_finite
from hcpet.gazequality import residual_drift
from hcpet.gmcompare import fit_single_subject_reliability, spearman_brown, split_half_curve
from hcpet.gmsweep import leave_one_out_medians, reference_metrics, split_half_r
from hcpet.gmtitrate import (
    disattenuate,
    jackknife_se,
    match_threshold,
    n_to_match,
    percentile_rank,
)

sys.path.insert(0, str(Path(__file__).parent))
from build_gaze_reference import GEN, NTR, SUBJ, content_mask, fig_html, paths

plt.switch_backend("Agg")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice")

SIZES = [1, 2, 3, 4, 5, 6, 8, 10]
KEEP = np.round(np.arange(1.0, 0.149, -0.05), 2)  # fraction of the pool kept, loose -> strict
MIN_SEL = 20  # runs needed in a selection (2 x the largest split-half size)
RULES = {  # name: (column, higher is better, label)
    "tr_kept": ("frac_tr_valid", True, "TRs kept"),
    "jitter": ("jitter_loo", False, "jitter (dva)"),
    "edge": ("edge_mean", False, "edge loss"),
    "composite": ("composite", True, "composite rank"),
}
PRIMARY = "tr_kept"
COL = {"tr_kept": "tab:blue", "jitter": "tab:green", "edge": "tab:purple", "composite": "tab:red"}
BOX_ARM = "v050"


def rho1(st: np.ndarray, mask: np.ndarray, *, draws: int, seed: int = 2) -> float:
    if st.shape[0] < 4:
        return float("nan")
    c = split_half_curve(st, sizes=SIZES, mask=mask, n_draws=draws, seed=seed)
    return fit_single_subject_reliability(np.array(SIZES), c)


def r_mean(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    rs = [pearson_finite(a[:, k], b[:, k], mask, min_n=100) for k in (0, 1)]
    return float(np.nanmean(rs)) if np.isfinite(rs).any() else float("nan")


def reliability(st: np.ndarray, mask: np.ndarray, min_contrib: int) -> float:
    return float(np.nanmean(split_half_r(st, min_contrib=min_contrib, mask=mask, n_splits=40)))


def jitter_vs_loo(st: np.ndarray, mask: np.ndarray) -> np.ndarray:
    loo = leave_one_out_medians(st, min_contrib=1)
    out = np.full(st.shape[0], np.nan)
    for i in range(st.shape[0]):
        d = residual_drift(st[i], loo[i], mask)
        out[i] = np.nanmean([d["jitter_x"], d["jitter_y"]])
    return out


def selected(df: pl.DataFrame, rule: str, thr: float) -> pl.Series:
    col, higher, _ = RULES[rule]
    v = df[col]
    return (v >= thr) if higher else (v <= thr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hcp", type=Path, default=GEN / "gm")
    ap.add_argument("--offline", type=Path, default=GEN / "gm_offline")
    ap.add_argument("--combined", type=Path, default=GEN / "gm_combined")
    ap.add_argument("--out", type=Path, default=GEN / "gm_titrate")
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_titrate.html"))
    ap.add_argument("--draws", type=int, default=40)
    args = ap.parse_args(argv)
    pj = json.loads((args.combined / "reference" / "params.json").read_text())
    params = ConservativeParams(**{k: v for k, v in pj.items() if k != "pool"})
    ref_dir = args.out / "reference"
    (ref_dir / "median").mkdir(parents=True, exist_ok=True)

    cruns = pl.read_csv(
        args.combined / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ
    )
    q = pl.read_csv(
        args.hcp / "quality" / "runs_quality.tsv",
        separator="\t",
        schema_overrides=SUBJ,
        infer_schema_length=None,
    ).select("dataset", "subject", "movie", "frac_tr_valid", "edge_mean", "good")
    box = (
        pl.read_parquet(GEN / "regqa" / "boxes.parquet")
        .filter(pl.col("arm") == BOX_ARM)
        .select("subject", "movie", "placed")
        .unique(["subject", "movie"])
    )

    # --- per run: stacks, metrics, the cross-dataset yardstick ----------------------------
    st, keys, rows, target, ref_rel = {}, {}, [], {}, {}
    for mv in NTR:
        content = content_mask(mv)
        cm = cruns.filter(pl.col("movie") == mv)
        for ds, gm in (("hcp", args.hcp), ("offline", args.offline)):
            keys[ds, mv] = cm.filter(pl.col("dataset") == ds)["subject"].to_list()
            st[ds, mv] = paths(gm, mv, keys[ds, mv])
        med = {
            "offline": np.load(args.offline / "reference" / "median" / f"{mv}.npy"),
            "hcp": center_run(
                group_median_path(st["hcp", mv], min_contrib=params.min_contrib).median
            )[0],
        }
        ref_rel[mv] = {
            ds: reliability(st[ds, mv], content, params.min_contrib) for ds in ("hcp", "offline")
        }
        for ds, other in (("hcp", "offline"), ("offline", "hcp")):
            s = st[ds, mv]
            jit = jitter_vs_loo(s, content)
            cf = np.isfinite(s[:, content]).all(-1).mean(1)
            for i, sub in enumerate(keys[ds, mv]):
                r = r_mean(s[i], med[other], content)
                rows.append(
                    {
                        "dataset": ds,
                        "movie": mv,
                        "subject": sub,
                        "jitter_loo": jit[i],
                        "content_frac": float(cf[i]),
                        "r_other": r,
                        "r_cross": float(disattenuate(np.array([r]), ref_rel[mv][other])[0]),
                    }
                )
        # the target: the offline pool's rho1, jackknifed over its runs
        so = st["offline", mv]
        full = rho1(so, content, draws=args.draws)
        jk = [rho1(np.delete(so, i, axis=0), content, draws=args.draws) for i in range(len(so))]
        target[mv] = {"rho1": full, "se": jackknife_se(np.array(jk)), "n": len(so)}
        print(f"{mv}: offline rho1 {full:.3f} +- {target[mv]['se']:.3f} (n={len(so)})")

    runs = (
        pl.DataFrame(rows)
        .join(q, on=["dataset", "subject", "movie"], how="left")
        .join(box, on=["subject", "movie"], how="left")
        .with_columns(pl.col("good").fill_null(False), pl.col("placed").fill_null(False))
    )
    h = runs.filter(pl.col("dataset") == "hcp")
    comp = (
        percentile_rank(h["frac_tr_valid"].to_numpy())
        + percentile_rank(h["jitter_loo"].to_numpy(), higher_is_better=False)
    ) / 2
    h = h.with_columns(pl.Series("composite", comp))
    off = runs.filter(pl.col("dataset") == "offline").with_columns(
        pl.lit(None, dtype=pl.Float64).alias("composite")
    )

    # --- titration curves -----------------------------------------------------------------
    curve_rows = []
    for rule, (col, higher, _) in RULES.items():
        v = h[col].to_numpy()
        for keep in KEEP:
            thr = float(np.nanquantile(v, 1 - keep if higher else keep))
            sel = h.filter(selected(h, rule, thr))
            for mv in NTR:
                content = content_mask(mv)
                s_mv = sel.filter(pl.col("movie") == mv)
                idx = [keys["hcp", mv].index(s) for s in s_mv["subject"]]
                n = len(idx)
                curve_rows.append(
                    {
                        "rule": rule,
                        "keep": float(keep),
                        "threshold": thr,
                        "movie": mv,
                        "n_runs": n,
                        "n_subjects": s_mv["subject"].n_unique(),
                        "rho1": rho1(st["hcp", mv][idx], content, draws=args.draws)
                        if n >= MIN_SEL
                        else float("nan"),
                        "r_cross_median": float(s_mv["r_cross"].median()) if n else float("nan"),
                        "r_cross_p10": float(s_mv["r_cross"].quantile(0.1, "linear"))
                        if n
                        else float("nan"),
                    }
                )
        print(f"curve {rule} done")
    curves = pl.DataFrame(curve_rows)

    # --- matches --------------------------------------------------------------------------
    tgt_mean = float(np.mean([target[m]["rho1"] for m in NTR]))
    se_mean = float(np.sqrt(np.sum([target[m]["se"] ** 2 for m in NTR])) / len(NTR))
    # the per-run yardstick, offline: mean over movies of the median and the 10th percentile
    off_by = off.group_by("movie").agg(
        pl.col("r_cross").median().alias("med"),
        pl.col("r_cross").quantile(0.1, "linear").alias("p10"),
    )
    off_rc = {"median": float(off_by["med"].mean()), "p10": float(off_by["p10"].mean())}
    match_rows = []
    for rule in RULES:
        c = curves.filter(pl.col("rule") == rule).sort("keep", descending=True)
        avg = c.group_by("keep", maintain_order=True).agg(
            pl.col("threshold").first(),
            pl.col("rho1").mean(),
            pl.col("r_cross_median").mean(),
            pl.col("r_cross_p10").mean(),
            pl.col("n_runs").sum(),
        )
        keep_m = match_threshold(avg["keep"].to_numpy(), avg["rho1"].to_numpy(), tgt_mean)
        lo, hi = (
            match_threshold(avg["keep"].to_numpy(), avg["rho1"].to_numpy(), tgt_mean + z)
            for z in (-1.96 * se_mean, 1.96 * se_mean)
        )
        row = {
            "rule": rule,
            "scope": "all movies",
            "target_rho1": tgt_mean,
            "keep": keep_m,
            "keep_if_target_low": lo,
            "keep_if_target_high": hi,
            "keep_r_cross_median": match_threshold(
                avg["keep"].to_numpy(), avg["r_cross_median"].to_numpy(), off_rc["median"]
            ),
            "keep_r_cross_p10": match_threshold(
                avg["keep"].to_numpy(), avg["r_cross_p10"].to_numpy(), off_rc["p10"]
            ),
        }
        if np.isfinite(keep_m):
            a = avg.filter(pl.col("keep") == keep_m)
            row |= {
                "threshold": a["threshold"][0],
                "rho1": a["rho1"][0],
                "n_runs": int(a["n_runs"][0]),
            }
        match_rows.append(row)
        for mv in NTR:
            cm = c.filter(pl.col("movie") == mv)
            k = match_threshold(cm["keep"].to_numpy(), cm["rho1"].to_numpy(), target[mv]["rho1"])
            lo, hi = (
                match_threshold(
                    cm["keep"].to_numpy(), cm["rho1"].to_numpy(), target[mv]["rho1"] + z
                )
                for z in (-1.96 * target[mv]["se"], 1.96 * target[mv]["se"])
            )
            row = {
                "rule": rule,
                "scope": mv,
                "target_rho1": target[mv]["rho1"],
                "keep": k,
                "keep_if_target_low": lo,
                "keep_if_target_high": hi,
            }
            if np.isfinite(k):
                a = cm.filter(pl.col("keep") == k)
                row |= {
                    "threshold": a["threshold"][0],
                    "rho1": a["rho1"][0],
                    "n_runs": int(a["n_runs"][0]),
                }
            match_rows.append(row)
    match = pl.DataFrame(match_rows, infer_schema_length=None)

    # --- the matched selection (primary rule), trace D, the candidate test pool -----------
    prim = match.filter((pl.col("rule") == PRIMARY) & (pl.col("scope") == "all movies"))
    thr_star = prim["threshold"][0]
    h = h.with_columns(selected(h, PRIMARY, thr_star).alias("matched"))
    runs = pl.concat([h, off.with_columns(pl.lit(None, dtype=pl.Boolean).alias("matched"))])
    pool_rows, check_rows, d_runs = [], [], []
    for mv in NTR:
        content = content_mask(mv)
        allm = np.ones(NTR[mv], bool)
        hm = h.filter(pl.col("movie") == mv)
        sel = hm.filter(pl.col("matched"))
        idx = [keys["hcp", mv].index(s) for s in sel["subject"]]
        good_idx = [keys["hcp", mv].index(s) for s in hm.filter(pl.col("good"))["subject"]]
        sd = st["hcp", mv][idx]
        d_runs += [{"dataset": "hcp", "movie": mv, "subject": s} for s in sel["subject"]]
        cb = pl.read_parquet(GEN / "cbar" / f"{mv}.parquet").select("gaze_x_dva", "gaze_y_dva")
        m = reference_metrics(
            sd,
            cbar=cb.to_numpy().astype(np.float64),
            content=content,
            min_contrib=params.min_contrib,
        )
        gmd = group_median_path(sd, min_contrib=params.min_contrib)
        label = m.pop("label")
        np.save(ref_dir / "median" / f"{mv}.npy", label)
        np.save(ref_dir / "median" / f"{mv}_n.npy", gmd.n_contrib)
        np.save(ref_dir / "median" / f"{mv}_mad.npy", gmd.mad)
        rho_d = rho1(sd, content, draws=args.draws)
        rho_u = rho1(st["hcp", mv], content, draws=args.draws)
        rho_g = rho1(st["hcp", mv][good_idx], content, draws=args.draws)
        others = {
            "A": np.load(args.hcp / "reference" / "median" / f"{mv}.npy"),
            "B": np.load(args.offline / "reference" / "median" / f"{mv}.npy"),
            "C": np.load(args.combined / "reference" / "median" / f"{mv}.npy"),
        }
        g = set(hm.filter(pl.col("good"))["subject"])
        s_set = set(sel["subject"])
        n_off = target[mv]["n"]
        check_rows.append(
            {
                "movie": mv,
                "n_pool": hm.height,
                "n_D": len(idx),
                "n_good": len(g),
                "D_and_good": len(s_set & g),
                "D_not_good": len(s_set - g),
                "good_not_D": len(g - s_set),
                "rho1_offline": target[mv]["rho1"],
                "rho1_offline_se": target[mv]["se"],
                "rho1_usable": rho_u,
                "rho1_D": rho_d,
                "rho1_good": rho_g,
                "rel_offline_median": float(spearman_brown(target[mv]["rho1"], n_off)),
                "rel_D_median": float(spearman_brown(rho_d, len(idx))),
                "D_n_to_match_offline": n_to_match(rho_d, target[mv]["rho1"], n_off),
                "usable_n_to_match_offline": n_to_match(rho_u, target[mv]["rho1"], n_off),
                "r_cbar_x": m["r_cbar_x"],
                "r_cbar_y": m["r_cbar_y"],
                "split_half_x": m["split_half_x"],
                "split_half_y": m["split_half_y"],
                "loo_r_median": m["loo_r_median"],
                "frac_tr_label": m["frac_tr_label"],
                **{f"r_D_{k}": r_mean(label, v, allm) for k, v in others.items()},
                "r_cross_offline": float(off.filter(pl.col("movie") == mv)["r_cross"].median()),
                "r_cross_usable": float(hm["r_cross"].median()),
                "r_cross_D": float(sel["r_cross"].median()),
                "r_cross_good": float(hm.filter(pl.col("good"))["r_cross"].median()),
            }
        )
        tp = sel.filter(pl.col("placed") & (pl.col("content_frac") >= params.test_min_content_frac))
        gp = hm.filter(
            pl.col("good")
            & pl.col("placed")
            & (pl.col("content_frac") >= params.test_min_content_frac)
        )
        pool_rows.append(
            {
                "movie": mv,
                "D_test_runs": tp.height,
                "good_test_runs": gp.height,
                "both": len(set(tp["subject"]) & set(gp["subject"])),
            }
        )
    checks = pl.DataFrame(check_rows)
    pool = pl.DataFrame(pool_rows)
    tsub = runs.filter(
        pl.col("matched").fill_null(False)
        & pl.col("placed")
        & (pl.col("content_frac") >= params.test_min_content_frac)
    )["subject"].n_unique()
    gsub = runs.filter(
        (pl.col("dataset") == "hcp")
        & pl.col("good")
        & pl.col("placed")
        & (pl.col("content_frac") >= params.test_min_content_frac)
    )["subject"].n_unique()
    pool = pl.concat(
        [
            pool,
            pl.DataFrame(
                {
                    "movie": ["all (runs)", "all (subjects)"],
                    "D_test_runs": [int(pool["D_test_runs"].sum()), tsub],
                    "good_test_runs": [int(pool["good_test_runs"].sum()), gsub],
                    "both": [int(pool["both"].sum()), None],
                }
            ),
        ]
    )

    args.out.mkdir(parents=True, exist_ok=True)
    runs.write_csv(args.out / "runs.tsv", separator="\t")
    curves.write_csv(args.out / "curves.tsv", separator="\t")
    match.write_csv(args.out / "match.tsv", separator="\t")
    pool.write_csv(args.out / "pool.tsv", separator="\t")
    checks.write_csv(ref_dir / "checks.tsv", separator="\t")
    pl.DataFrame(d_runs).write_csv(ref_dir / "runs.tsv", separator="\t")
    (ref_dir / "params.json").write_text(
        json.dumps(
            params.model_dump()
            | {
                "pool": "hcp usable, offline-matched",
                "rule": PRIMARY,
                "threshold": thr_star,
                "target_rho1_mean": tgt_mean,
            },
            indent=1,
        )
    )
    with pl.Config(tbl_cols=-1, tbl_width_chars=250, tbl_rows=40):
        print(match)
        print(checks)
        print(pool)

    # --- figures --------------------------------------------------------------------------
    figs = {}
    fig, axs = plt.subplots(1, 4, figsize=(17, 4), sharey=True)
    for ax, mv in zip(axs, NTR, strict=True):
        t, se = target[mv]["rho1"], target[mv]["se"]
        ax.axhspan(t - 1.96 * se, t + 1.96 * se, color="tab:orange", alpha=0.15)
        ax.axhline(t, color="tab:orange", lw=2, label=f"offline rho1 (n={target[mv]['n']})")
        for rule, (_, _, lab) in RULES.items():
            c = curves.filter((pl.col("rule") == rule) & (pl.col("movie") == mv))
            ax.plot(c["keep"], c["rho1"], "o-", ms=3, color=COL[rule], label=lab)
        ck = checks.filter(pl.col("movie") == mv)
        ax.plot(1.0, ck["rho1_usable"][0], "ks", ms=7, label="usable pool (all)")
        ax.plot(
            ck["n_good"][0] / ck["n_pool"][0],
            ck["rho1_good"][0],
            "*",
            color="tab:cyan",
            ms=13,
            mec="k",
            label="Stage-A GOOD (selected on C̄)",
        )
        ax.axvline(prim["keep"][0], color="tab:blue", ls=":", lw=1)
        ax.set_xlim(1.03, 0.12)
        ax.set_xlabel("fraction of the usable in-scanner pool kept")
        ax.set_title(f"{mv}: {ck['n_pool'][0]} usable runs", fontsize=10)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("rho1 (single-run reliability)")
    axs[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Titration: precision of the kept in-scanner runs against the offline target")
    figs["curves"] = fig_html(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    axs[0].axhspan(
        tgt_mean - 1.96 * se_mean, tgt_mean + 1.96 * se_mean, color="tab:orange", alpha=0.15
    )
    axs[0].axhline(tgt_mean, color="tab:orange", lw=2, label="offline (mean of 4 movies)")
    axs[1].axhline(off_rc["median"], color="tab:orange", lw=2, label="offline runs: median")
    axs[1].axhline(off_rc["p10"], color="tab:orange", lw=2, ls="--", label="offline runs: 10th pct")
    for rule, (_, _, lab) in RULES.items():
        c = (
            curves.filter(pl.col("rule") == rule)
            .group_by("keep")
            .agg(
                pl.col("rho1").mean(), pl.col("r_cross_median").mean(), pl.col("r_cross_p10").mean()
            )
            .sort("keep")
        )
        axs[0].plot(c["keep"], c["rho1"], "o-", ms=3, color=COL[rule], label=lab)
        axs[1].plot(c["keep"], c["r_cross_median"], "o-", ms=3, color=COL[rule], label=lab)
        axs[1].plot(c["keep"], c["r_cross_p10"], "o--", ms=2, color=COL[rule], lw=0.8)
    for ax, yl in zip(
        axs,
        (
            "rho1, mean of 4 movies",
            "r_cross per run: median (solid), 10th pct (dashed)",
        ),
        strict=True,
    ):
        ax.axvline(prim["keep"][0], color="tab:blue", ls=":", lw=1)
        ax.set_xlim(1.03, 0.12)
        ax.set_xlabel("fraction of the usable in-scanner pool kept")
        ax.set_ylabel(yl, fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axs[0].set_title("Group yardstick: rho1")
    axs[1].set_title("Per-run yardstick: r with the other dataset's median (disattenuated)")
    figs["mean"] = fig_html(fig)

    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
    for ax, mv in zip(axs, NTR, strict=True):
        r = runs.filter(pl.col("movie") == mv)
        groups = {
            "offline": r.filter(pl.col("dataset") == "offline"),
            "usable": r.filter(pl.col("dataset") == "hcp"),
            "D (matched)": r.filter(pl.col("matched").fill_null(False)),
            "GOOD": r.filter((pl.col("dataset") == "hcp") & pl.col("good")),
        }
        vals = [g["r_cross"].drop_nulls().drop_nans().to_numpy() for g in groups.values()]
        bp = ax.boxplot(vals, widths=0.6, showfliers=False, patch_artist=True)
        for patch, cc in zip(
            bp["boxes"], ("tab:orange", "tab:gray", "tab:blue", "tab:cyan"), strict=True
        ):
            patch.set_facecolor(cc)
            patch.set_alpha(0.5)
        ax.set_xticks(
            range(1, 5), [f"{k}\nn={len(v)}" for k, v in zip(groups, vals, strict=True)], fontsize=8
        )
        ax.set_title(mv, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    axs[0].set_ylabel("r_cross per run")
    fig.suptitle("Per run: agreement with the other dataset's median (corrected for its noise)")
    figs["box"] = fig_html(fig)

    fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
    for ax, (col, lab) in zip(
        axs,
        (
            ("frac_tr_valid", "TRs kept"),
            ("jitter_loo", "jitter vs own-pool LOO median (dva)"),
            ("edge_mean", "edge loss"),
        ),
        strict=True,
    ):
        for name, df, cc in (
            ("offline", runs.filter(pl.col("dataset") == "offline"), "tab:orange"),
            ("usable in-scanner", runs.filter(pl.col("dataset") == "hcp"), "tab:gray"),
            ("D (matched)", runs.filter(pl.col("matched").fill_null(False)), "tab:blue"),
        ):
            v = df[col].drop_nulls().drop_nans().to_numpy()
            ax.hist(v, bins=30, density=True, alpha=0.45, color=cc, label=f"{name} (n={v.size})")
        if col == "frac_tr_valid":
            ax.axvline(thr_star, color="tab:blue", ls=":", label=f"match: {thr_star:.3f}")
        ax.set_xlabel(lab)
        ax.legend(fontsize=7)
    fig.suptitle("The quality metrics in each pool (all movies)")
    figs["metrics"] = fig_html(fig)

    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
    nn = np.arange(1, 161)
    for ax, mv in zip(axs, NTR, strict=True):
        ck = checks.filter(pl.col("movie") == mv)
        for lab, rh, n_have, cc in (
            ("offline", target[mv]["rho1"], target[mv]["n"], "tab:orange"),
            ("usable", ck["rho1_usable"][0], ck["n_pool"][0], "tab:gray"),
            ("D (matched)", ck["rho1_D"][0], ck["n_D"][0], "tab:blue"),
            ("GOOD", ck["rho1_good"][0], ck["n_good"][0], "tab:cyan"),
        ):
            ax.plot(nn, spearman_brown(rh, nn), color=cc, lw=1.2, label=f"{lab}: rho1 {rh:.2f}")
            ax.plot(n_have, spearman_brown(rh, n_have), "o", color=cc, mec="k", ms=7)
        ax.set_xscale("log")
        ax.set_xlabel("runs in the median")
        ax.set_title(mv, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("reliability of the median (Spearman-Brown)")
    fig.suptitle("What each pool buys at its own size (dots: the runs it actually has)")
    figs["sb"] = fig_html(fig)

    # --- page -----------------------------------------------------------------------------
    def tbl(df: pl.DataFrame) -> str:
        return df.to_pandas().to_html(index=False, float_format="%.3f", na_rep="")

    ck_show = checks.select(
        "movie", "n_pool", "n_D", "n_good", "D_and_good", "D_not_good", "good_not_D",
        "rho1_offline", "rho1_offline_se", "rho1_usable", "rho1_D", "rho1_good",
        "D_n_to_match_offline", "usable_n_to_match_offline",
    )  # fmt: skip
    ck_med = checks.select(
        "movie", "n_D", "rel_offline_median", "rel_D_median", "split_half_x", "split_half_y",
        "loo_r_median", "frac_tr_label", "r_D_A", "r_D_B", "r_D_C",
        "r_cross_offline", "r_cross_usable", "r_cross_D", "r_cross_good",
    )  # fmt: skip
    m_all = match.filter(pl.col("scope") == "all movies").drop("scope")
    m_mv = match.filter(pl.col("scope") != "all movies").rename({"scope": "movie"})
    p = params
    parts = [
        "<html><head><meta charset='utf-8'><title>Offline-matched in-scanner selection</title>"
        "</head><body>",
        "<h1>Titrating the in-scanner selection to the offline experiment's precision</h1>",
        "<p>The PI (2026-12-05): <i>use the offline dataset as a selection target ... titrate "
        "the in scanner data selection such that it approximates the precision of a bespoke "
        "offline experiment</i>.</p>",
        "<h2>Method</h2>",
        "<ul>"
        "<li><b>Precision</b> of one run is rho1, the single-run reliability: the "
        "Spearman-Brown fit through the split-half curve of a pool's group medians (median "
        f"of n runs vs median of n others, n = {', '.join(map(str, SIZES))}; {args.draws} "
        "draws; movie-content TRs; x and y averaged). It is the share of one run's path that "
        "is the shared, stimulus-driven gaze path.</li>"
        "<li><b>Target</b>: rho1 of every offline run that cleaned, with a jackknife SE "
        "over the offline runs (band = &plusmn;1.96 SE).</li>"
        "<li><b>Pool to titrate</b>: every usable in-scanner run that trace C uses (cleaned, "
        f"clock/marker or fitted-grid gate, &ge; {p.contrib_min_tr_frac:.0%} of TRs kept), "
        "whatever its Stage-A tier. Stage-A GOOD is not a starting point: it was selected on "
        "agreement with the offline C&#772; (r &ge; 0.5), so its precision is partly "
        "borrowed from the target.</li>"
        "<li><b>Rules</b> keep the runs beyond one global threshold (the same for all four "
        "movies) on a metric that looks at no outside reference: <i>TRs kept</i> by the "
        "conservative cleaner; <i>jitter</i>, the median TR-to-TR change of the run minus "
        "the leave-one-out median of the in-scanner pool; <i>edge loss</i>; and a "
        "<i>composite</i>, the mean percentile rank of TRs kept and jitter. Thresholds are "
        "the metric's quantiles over the whole pool that keep 100 %, 95 %, ... 15 % of it.</li>"
        "<li><b>Match</b>: a rule's loosest threshold at which the kept runs' rho1, averaged "
        "over the four movies, reaches the offline rho1 averaged over the movies (running "
        f"mean over 3 thresholds). TRs kept is the primary rule, chosen beforehand: it is "
        "the simplest and needs no reference at all.</li>"
        "<li><b>Second yardstick, per run</b>: r_cross = r of the run with the other "
        "dataset's median, divided by the root of that median's split-half reliability (in-"
        "scanner runs vs the offline median, offline runs vs the in-scanner pool median). "
        "Both datasets cross the same rig gap, so the two are comparable. Rules are also "
        "matched on its median (a typical run) and its 10th percentile (the bad runs).</li>"
        "</ul>",
        "<h2>Titration curves</h2>",
        figs["curves"],
        figs["mean"],
        "<h2>Where each rule matches</h2>",
        "<p><b>All movies</b> (one global threshold; n_runs over the four movies). "
        "keep_if_target_low / _high: where the rule would match if the offline rho1 were "
        "1.96 SE lower or higher (its uncertainty with ~20 offline runs). "
        "keep_r_cross_median / _p10: where the kept runs' r_cross (mean over movies of the "
        "per-movie median, or 10th percentile) reaches the offline runs' "
        f"({off_rc['median']:.3f} / {off_rc['p10']:.3f}): a typical offline run, and the "
        "offline experiment's bad runs (it has few).</p>",
        tbl(m_all),
        "<p><b>Per movie</b> (each movie's own match on the same global grid):</p>",
        tbl(m_mv),
        f"<h2>Trace D: the offline-matched selection (TRs kept &ge; {thr_star:.3f})</h2>",
        "<p>Counts, and rho1 of each pool. <i>n_to_match_offline</i>: runs of that pool "
        "whose median is as reliable as the offline median from all its runs.</p>",
        tbl(ck_show),
        "<p>The median of the matched runs, built like A, B and C (nanmedian, "
        f"min_contrib {p.min_contrib}, re-centred), and its agreement with them. "
        "rel_*_median: Spearman-Brown reliability of the median at the pool's size.</p>",
        tbl(ck_med),
        figs["sb"],
        figs["box"],
        figs["metrics"],
        "<h2>As a CV test pool</h2>",
        "<p>The matched runs with a placed v050 box and content_frac &ge; "
        f"{p.test_min_content_frac}, against the GOOD test pool of the CV plan (same two "
        "gates). <i>both</i>: runs in both pools. Unlike GOOD, this pool is selected without "
        "the offline C&#772;, which removes the selection bias the CV plan flags.</p>",
        tbl(pool),
        "</body></html>",
    ]
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("\n".join(parts))
    print(f"-> {args.out}, {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
