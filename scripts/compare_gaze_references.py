"""Compare the two putative training traces: in-scanner HCP vs offline group median.

The PI (2026-12-05): "create a separate per TR median trace, putatively for training,
based on the offline experiment, based on the same pipeline. And compare the two putative
training trace types: this is possibly a nice indicator for signal quality effects."

Both references are built by the same conservative cleaner and the same reference code
(build_conservative_traces.py / build_gaze_reference.py, --dataset hcp | offline, one
parameter set). Per movie this script asks:

  agreement     r per axis between the two medians (movie-content TRs, and all TRs), the
                gain of HCP on offline, the lag of best agreement, the median distance
                between them, and the distance expected from sampling noise alone (two
                disjoint half-groups of the same dataset)
  reliability   split-half r of n-subject medians for n = 1, 2, 3, ... in each dataset, and
                the single-subject reliability rho1 fitted through it (Spearman-Brown):
                the per-subject signal quality of each dataset, and how many in-scanner
                subjects match the offline median's reliability
  prediction    for every contributor: r of its own path with its own dataset's
                leave-one-out median, with that median from only as many others as the
                other dataset has, and with the OTHER dataset's median
  timepoints    per TR, the distance between the two medians against the HCP flicker
                fraction, the across-subject spread (MAD) of each dataset, the HCP valid
                fraction and the eccentricity of the offline median

Writes <out>/compare.tsv, curves.tsv, cross.tsv, divergence.tsv, divergence_bins.tsv and
results/dashboard/dash_gm_compare.html.

    uv run python scripts/compare_gaze_references.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet.conservative import (
    binned_median,
    center_run,
    group_median_path,
    pearson_finite,
    spearman_finite,
)
from hcpet.gmcompare import best_lag, fit_single_subject_reliability, gain, split_half_curve
from hcpet.gmsweep import leave_one_out_medians

sys.path.insert(0, str(Path(__file__).parent))
from build_gaze_reference import NTR, SUBJ, content_mask, fig_html, paths, stack

plt.switch_backend("Agg")

GEN = Path("data/generated")
SIZES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
N_DRAWS = 40
FLICKER_EDGES = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])
COL = {"hcp": "tab:blue", "offline": "tab:orange", "hcp_usable": "tab:green"}


def contributors(gm: Path, movie: str) -> list[str]:
    runs = pl.read_csv(gm / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ)
    return sorted(runs.filter((pl.col("movie") == movie) & pl.col("contributor"))["subject"])


def usable_runs(gm: Path, movie: str, min_tr_frac: float) -> list[str]:
    """Every run that cleaned, passed the gates and kept ``min_tr_frac`` of its TRs: the
    in-scanner pool WITHOUT the Stage-A GOOD selection (which keeps only runs that
    correlate with C-bar, and so inflates the in-scanner reliability)."""
    runs = pl.read_csv(gm / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ)
    ok = (
        (pl.col("movie") == movie)
        & (pl.col("error").fill_null("") == "")
        & pl.col("usable").fill_null(False)
        & (pl.col("frac_tr_valid").fill_null(0.0) >= min_tr_frac)
    )
    return sorted(runs.filter(ok)["subject"])


def median_of(gm: Path, movie: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = gm / "reference" / "median"
    return (
        np.load(d / f"{movie}.npy"),
        np.load(d / f"{movie}_n.npy"),
        np.load(d / f"{movie}_mad.npy"),
    )


def r2(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Mean over x and y of the per-axis r over ``mask``."""
    rs = [pearson_finite(a[:, k], b[:, k], mask, min_n=100) for k in (0, 1)]
    return float(np.nanmean(rs)) if np.isfinite(rs).any() else float("nan")


def half_distance(st: np.ndarray, mask: np.ndarray, *, n_draws: int, seed: int) -> float:
    """Median TR distance between the medians of two random disjoint halves (noise floor)."""
    rng = np.random.default_rng(seed)
    h = st.shape[0] // 2
    out = []
    for _ in range(n_draws):
        p = rng.permutation(st.shape[0])
        a = center_run(group_median_path(st[p[:h]], min_contrib=1).median)[0]
        b = center_run(group_median_path(st[p[h : 2 * h]], min_contrib=1).median)[0]
        d = np.hypot(*(a - b).T)[mask]
        out.append(np.nanmedian(d))
    return float(np.nanmedian(out))


def matched_loo(st: np.ndarray, i: int, n: int, *, n_draws: int, rng: np.random.Generator) -> list:
    """Medians of ``n`` random others than ``i`` (``n_draws`` of them)."""
    others = np.delete(np.arange(st.shape[0]), i)
    n = min(n, others.size)
    return [
        group_median_path(st[rng.choice(others, n, replace=False)], min_contrib=1).median
        for _ in range(n_draws)
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hcp", type=Path, default=GEN / "gm")
    ap.add_argument("--offline", type=Path, default=GEN / "gm_offline")
    ap.add_argument("--combined", type=Path, default=GEN / "gm_combined")
    ap.add_argument("--out", type=Path, default=GEN / "gm_compare")
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_compare.html"))
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    args = ap.parse_args(argv)
    gms = {"hcp": args.hcp, "offline": args.offline}
    pj = {k: json.loads((v / "reference" / "params.json").read_text()) for k, v in gms.items()}
    clean_diff = sorted(
        k
        for k in pj["hcp"]
        if k not in ("truth_pool", "include_recovered") and pj["hcp"][k] != pj["offline"].get(k)
    )
    if clean_diff:
        raise SystemExit(f"the two references were built with different parameters: {clean_diff}")
    args.out.mkdir(parents=True, exist_ok=True)

    rows, curve_rows, cross_rows, div_rows, bin_rows = [], [], [], [], []
    figs_path, figs_scatter, figs_div = [], [], []
    rng = np.random.default_rng(0)
    for mv in NTR:
        content = content_mask(mv)
        allm = np.ones(NTR[mv], bool)
        subs = {k: contributors(v, mv) for k, v in gms.items()}
        st = {k: paths(gms[k], mv, subs[k]) for k in gms}
        med = {k: median_of(gms[k], mv) for k in gms}
        H, Off = med["hcp"][0], med["offline"][0]
        # the third trace: every usable in-scanner run + every offline run
        cruns = pl.read_csv(
            args.combined / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ
        ).filter(pl.col("movie") == mv)
        c_keys = [f"{d}:{s}" for d, s in cruns.select("dataset", "subject").iter_rows()]
        c_st = np.concatenate(
            [
                paths(
                    gms["hcp"], mv, cruns.filter(pl.col("dataset") == "hcp")["subject"].to_list()
                ),
                paths(
                    gms["offline"],
                    mv,
                    cruns.filter(pl.col("dataset") == "offline")["subject"].to_list(),
                ),
            ]
        )
        c_loo = leave_one_out_medians(c_st, min_contrib=1)
        C = median_of(args.combined, mv)[0]
        both = content & np.isfinite(H).all(1) & np.isfinite(Off).all(1)

        # --- agreement ------------------------------------------------------------------
        d = np.hypot(*(H - Off).T)
        lag = [best_lag(Off[:, k], H[:, k], content, max_lag=10) for k in (0, 1)]
        floors = {k: half_distance(st[k], content, n_draws=args.draws, seed=1) for k in gms}

        # --- reliability vs n -----------------------------------------------------------
        curves, rho1 = {}, {}
        st_all = dict(st)
        st_all["hcp_usable"] = paths(
            gms["hcp"], mv, usable_runs(gms["hcp"], mv, pj["hcp"]["contrib_min_tr_frac"])
        )
        for k in (*gms, "hcp_usable"):
            c = split_half_curve(st_all[k], sizes=SIZES, mask=content, n_draws=args.draws, seed=2)
            curves[k] = c
            rho1[k] = fit_single_subject_reliability(np.array(SIZES), c)
            curve_rows += [
                {"movie": mv, "dataset": k, "n": n, "r": r}
                for n, r in zip(SIZES, c, strict=True)
                if np.isfinite(r)
            ]
        n_o = len(subs["offline"])
        target = n_o * rho1["offline"] / (1 + (n_o - 1) * rho1["offline"])
        rh = rho1["hcp"]
        n_match = target * (1 - rh) / (rh * (1 - target)) if 0 < rh < 1 and target < 1 else np.nan

        # --- prediction of each contributor -------------------------------------------------
        own_r = {}
        for k, other in (("hcp", "offline"), ("offline", "hcp")):
            loo = leave_one_out_medians(st[k], min_contrib=1)
            n_other = len(subs[other])
            rs = []
            for i, s in enumerate(subs[k]):
                matched = np.nanmean(
                    [
                        r2(st[k][i], m, content)
                        for m in matched_loo(st[k], i, n_other, n_draws=5, rng=rng)
                    ]
                )
                ci = c_keys.index(f"{k}:{s}") if f"{k}:{s}" in c_keys else None
                row = {
                    "dataset": k,
                    "movie": mv,
                    "subject": s,
                    "r_own_loo": r2(st[k][i], loo[i], content),
                    f"r_own_loo_n{n_other}": float(matched),
                    "r_other_median": r2(st[k][i], med[other][0], content),
                    "r_combined_loo": r2(st[k][i], c_loo[ci], content)
                    if ci is not None
                    else r2(st[k][i], C, content),
                }
                rs.append(row)
            cross_rows += [
                {
                    "dataset": r["dataset"],
                    "movie": r["movie"],
                    "subject": r["subject"],
                    "r_own_loo": r["r_own_loo"],
                    "r_own_loo_matched_n": r[f"r_own_loo_n{n_other}"],
                    "matched_n": n_other,
                    "r_other_median": r["r_other_median"],
                    "r_combined_loo": r["r_combined_loo"],
                }
                for r in rs
            ]
            own_r[k] = pl.DataFrame(rs)

        # --- timepoint by timepoint -------------------------------------------------------
        flick = stack(gms["hcp"], mv, subs["hcp"], ("flicker_fraction",))[..., 0]
        valid = stack(gms["hcp"], mv, subs["hcp"], ("valid_fraction",))[..., 0]
        with np.errstate(invalid="ignore"):
            fl = np.nanmean(flick, axis=0)
            vf = np.nanmean(valid, axis=0)
        mad_h = np.hypot(*med["hcp"][2].T)
        mad_o = np.hypot(*med["offline"][2].T)
        ecc = np.hypot(*Off.T)
        div_rows += [
            {
                "movie": mv,
                "tr": t,
                "content": bool(content[t]),
                "dist_dva": float(d[t]),
                "hcp_flicker": float(fl[t]),
                "hcp_valid": float(vf[t]),
                "hcp_mad": float(mad_h[t]),
                "offline_mad": float(mad_o[t]),
                "offline_ecc": float(ecc[t]),
                "n_hcp": int(med["hcp"][1][t].min()),
                "n_offline": int(med["offline"][1][t].min()),
            }
            for t in range(NTR[mv])
        ]
        dev, cnt = binned_median(fl[both], d[both], edges=FLICKER_EDGES)
        bin_rows += [
            {"movie": mv, "flicker_lo": lo, "flicker_hi": hi, "median_dist_dva": v, "n": int(c)}
            for lo, hi, v, c in zip(FLICKER_EDGES[:-1], FLICKER_EDGES[1:], dev, cnt, strict=True)
        ]

        h, o = own_r["hcp"], own_r["offline"]
        rows.append(
            {
                "movie": mv,
                "n_hcp": len(subs["hcp"]),
                "n_offline": n_o,
                "frac_tr_both": float(both.sum() / content.sum()),
                "n_combined": len(c_keys),
                "r_x": pearson_finite(H[:, 0], Off[:, 0], content, min_n=100),
                "r_y": pearson_finite(H[:, 1], Off[:, 1], content, min_n=100),
                "r_x_all_trs": pearson_finite(H[:, 0], Off[:, 0], allm, min_n=100),
                "r_y_all_trs": pearson_finite(H[:, 1], Off[:, 1], allm, min_n=100),
                "gain_x": gain(H[:, 0], Off[:, 0], content),
                "gain_y": gain(H[:, 1], Off[:, 1], content),
                "sd_ratio_x": float(np.nanstd(H[both, 0]) / np.nanstd(Off[both, 0])),
                "sd_ratio_y": float(np.nanstd(H[both, 1]) / np.nanstd(Off[both, 1])),
                "lag_x": lag[0][0],
                "lag_y": lag[1][0],
                "median_dist_dva": float(np.nanmedian(d[both])),
                "noise_floor_hcp_dva": floors["hcp"],
                "noise_floor_offline_dva": floors["offline"],
                "rho1_hcp": rho1["hcp"],
                "rho1_offline": rho1["offline"],
                "n_hcp_usable": int(st_all["hcp_usable"].shape[0]),
                "rho1_hcp_usable": rho1["hcp_usable"],
                "hcp_n_to_match_offline": float(n_match),
                "hcp_r_own_loo": float(h["r_own_loo"].median()),
                "hcp_r_own_loo_matched": float(h[f"r_own_loo_n{n_o}"].median()),
                "hcp_r_offline_median": float(h["r_other_median"].median()),
                "hcp_r_combined_loo": float(h["r_combined_loo"].median()),
                "r_good_combined_x": pearson_finite(H[:, 0], C[:, 0], content, min_n=100),
                "r_good_combined_y": pearson_finite(H[:, 1], C[:, 1], content, min_n=100),
                "r_offline_combined_x": pearson_finite(Off[:, 0], C[:, 0], content, min_n=100),
                "r_offline_combined_y": pearson_finite(Off[:, 1], C[:, 1], content, min_n=100),
                "offline_r_own_loo": float(o["r_own_loo"].median()),
                "offline_r_hcp_median": float(o["r_other_median"].median()),
                "offline_r_combined_loo": float(o["r_combined_loo"].median()),
                "rho_dist_hcp_flicker": spearman_finite(d, fl, content, min_n=100),
                "rho_dist_hcp_mad": spearman_finite(d, mad_h, content, min_n=100),
                "rho_dist_offline_mad": spearman_finite(d, mad_o, content, min_n=100),
                "rho_dist_hcp_invalid": spearman_finite(d, 1 - vf, content, min_n=100),
                "rho_dist_offline_ecc": spearman_finite(d, ecc, content, min_n=100),
            }
        )

        # --- figures ------------------------------------------------------------------------
        t = np.arange(NTR[mv])
        fig, ax = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True, constrained_layout=True)
        for k, (a, lab) in enumerate(zip(ax, ("x (dva)", "y (dva)"), strict=True)):
            a.plot(t, Off[:, k], color=COL["offline"], lw=0.8, label=f"offline (n={n_o})")
            a.plot(
                t,
                H[:, k],
                color=COL["hcp"],
                lw=0.8,
                label=f"in-scanner GOOD (n={len(subs['hcp'])})",
            )
            a.plot(t, C[:, k], color="k", lw=0.5, ls="--", label=f"combined (n={len(c_keys)})")
            a.fill_between(t, -10, 10, where=~content, color="0.92", step="mid", lw=0)
            lim = np.nanpercentile(np.abs(np.r_[H[:, k], Off[:, k]]), 99.5) * 1.1
            a.set_ylim(-lim, lim)
            a.set_ylabel(lab)
        ax[0].legend(loc="upper right", fontsize=8, ncol=3)
        ax[0].set_title(f"{mv}: the three putative training traces (grey: rest / no movie)")
        ax[1].set_xlabel("TR")
        figs_path.append(fig_html(fig))
        fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.6), constrained_layout=True)
        for k, a in enumerate(ax):
            a.scatter(Off[both, k], H[both, k], s=3, alpha=0.4, color="0.3")
            lim = np.nanmax(np.abs(np.r_[Off[both, k], H[both, k]])) * 1.05
            a.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.8)
            a.set_xlabel(f"offline {'xy'[k]} (dva)")
            a.set_ylabel(f"in-scanner {'xy'[k]} (dva)")
            ax_name = "xy"[k]
            a.set_title(f"r={rows[-1]['r_' + ax_name]:.3f}, gain={rows[-1]['gain_' + ax_name]:.2f}")
            a.set_aspect("equal")
        fig.suptitle(mv)
        figs_scatter.append(fig_html(fig))
        fig, ax = plt.subplots(figsize=(11, 2.6), constrained_layout=True)
        ax.plot(t, d, color="0.3", lw=0.7, label="distance between the medians (dva)")
        ax2 = ax.twinx()
        ax2.plot(t, fl, color="tab:red", lw=0.7, alpha=0.7, label="in-scanner flicker (mean)")
        ax2.set_ylim(0, 1)
        ax.fill_between(t, 0, 50, where=~content, color="0.92", step="mid", lw=0)
        ax.set_ylim(0, np.nanpercentile(d, 99.5) * 1.1)
        ax.set_xlabel("TR")
        ax.set_ylabel("dva")
        ax2.set_ylabel("flicker", color="tab:red")
        ax.set_title(f"{mv}: where the two traces part")
        figs_div.append(fig_html(fig))

    cmp_df = pl.DataFrame(rows)
    curves_df = pl.DataFrame(curve_rows)
    cross_df = pl.DataFrame(cross_rows)
    cmp_df.write_csv(args.out / "compare.tsv", separator="\t")
    curves_df.write_csv(args.out / "curves.tsv", separator="\t")
    cross_df.write_csv(args.out / "cross.tsv", separator="\t")
    pl.DataFrame(div_rows).write_csv(args.out / "divergence.tsv", separator="\t")
    bins_df = pl.DataFrame(bin_rows)
    bins_df.write_csv(args.out / "divergence_bins.tsv", separator="\t")
    with pl.Config(tbl_cols=-1, tbl_width_chars=300):
        print(cmp_df)

    # reliability curves, all movies
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    for (mv, k), g in curves_df.group_by("movie", "dataset", maintain_order=True):
        ax.plot(g["n"], g["r"], marker="o", ms=3, color=COL[k], alpha=0.8, label=f"{k} {mv}")
    for k in COL:
        for r in rows:
            n = np.arange(1, 41)
            rho = r[f"rho1_{k}"]
            ax.plot(n, n * rho / (1 + (n - 1) * rho), color=COL[k], lw=0.5, ls=":")
    ax.set_xlabel("subjects per half (n)")
    ax.set_ylabel("r between two n-subject medians")
    ax.set_ylim(0, 1)
    ax.set_title("Reliability vs n (dots: data; dotted: Spearman-Brown fit)")
    ax.legend(fontsize=7, ncol=2)
    rel_fig = fig_html(fig)
    fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
    centres = (FLICKER_EDGES[:-1] + FLICKER_EDGES[1:]) / 2
    for (mv,), g in bins_df.group_by("movie", maintain_order=True):
        ax.plot(centres, g["median_dist_dva"], marker="o", label=mv)
    ax.set_xlabel("in-scanner flicker fraction at the TR (bin centre)")
    ax.set_ylabel("median distance between the medians (dva)")
    ax.legend(fontsize=8)
    bins_fig = fig_html(fig)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
    for i, k in enumerate(gms):
        g = cross_df.filter(pl.col("dataset") == k)
        for j, col in enumerate(
            ("r_own_loo", "r_own_loo_matched_n", "r_other_median", "r_combined_loo")
        ):
            v = g[col].drop_nans().drop_nulls().to_numpy()
            ax.boxplot(v, positions=[i * 5 + j], widths=0.6, showfliers=False)
    ax.set_xticks(
        [0, 1, 2, 3, 5, 6, 7, 8],
        [
            "GOOD run vs\nGOOD LOO",
            "GOOD run vs\nGOOD (n match)",
            "GOOD run vs\noffline",
            "GOOD run vs\ncombined LOO",
            "offline vs\noffline LOO",
            "offline vs\noffline (n match)",
            "offline vs\nGOOD",
            "offline vs\ncombined LOO",
        ],
        fontsize=7,
    )
    ax.set_ylabel("r with the individual path")
    ax.set_title("Which median predicts an individual best?")
    cross_fig = fig_html(fig)

    show = cmp_df.select(
        "movie", "n_hcp", "n_offline", "n_combined", "r_x", "r_y", "gain_x", "gain_y",
        "sd_ratio_x", "sd_ratio_y", "lag_x", "lag_y", "median_dist_dva",
        "noise_floor_hcp_dva", "noise_floor_offline_dva",
        "r_good_combined_x", "r_good_combined_y", "r_offline_combined_x", "r_offline_combined_y",
    )  # fmt: skip
    rel = cmp_df.select(
        "movie", "rho1_hcp", "rho1_hcp_usable", "rho1_offline", "hcp_n_to_match_offline",
    )  # fmt: skip
    pred = cmp_df.select(
        "movie", "hcp_r_own_loo", "hcp_r_own_loo_matched", "hcp_r_offline_median",
        "hcp_r_combined_loo", "offline_r_own_loo", "offline_r_hcp_median",
        "offline_r_combined_loo",
    )  # fmt: skip
    tp = cmp_df.select(
        "movie", "rho_dist_hcp_flicker", "rho_dist_hcp_mad", "rho_dist_offline_mad",
        "rho_dist_hcp_invalid", "rho_dist_offline_ecc",
    )  # fmt: skip
    p = pj["hcp"]
    parts = [
        "<html><head><meta charset='utf-8'><title>Three putative training traces</title>"
        "</head><body>",
        "<h1>Three putative training traces</h1>",
        "<p><b>GOOD</b>: the in-scanner median over GOOD-tier runs (the PI's default). "
        "<b>Offline</b>: the replication's median (independent people, desktop tracker). "
        "<b>Combined</b>: every usable in-scanner run (any tier) plus every offline run "
        "(PI, 2026-12-05: 'all possible valid traces ... for maximal median robustness').</p>",
        "<p>Both are built by the same pipeline and parameters: missing | full-screen edge | "
        f"speed &gt; {p['max_speed_deg_s']:.0f} &deg;/s | blink, &plusmn;{p['dmz_ms']:.0f} ms "
        f"dead zone, a TR kept only with more than {p['min_valid_fraction']:.0%} valid samples, "
        f"{p['centring']} centring per run, nanmedian across contributors. In-scanner: HCP 7T, "
        f"GOOD-tier runs{' incl. the recovered 500 Hz / fitted-grid runs' if p.get('include_recovered') else ''}. "
        "Offline: the replication on a desktop EyeLink (left eye), every run that cleaned. "
        "Scores are on movie-content TRs.</p>",
        "<h2>Do they agree?</h2>",
        "<p>gain = slope of in-scanner on offline (attenuated by r &lt; 1); sd_ratio = spread of the in-scanner median over the offline one; lag &gt; 0 = in-scanner later. The noise "
        "floor is the median distance between the medians of two random halves of one "
        "dataset: a distance between the datasets well above both floors is systematic.</p>",
        show.to_pandas().to_html(index=False, float_format="%.3f"),
        *figs_path,
        *figs_scatter,
        "<h2>Signal quality: how fast each median converges</h2>",
        "<p>rho1 is the single-subject reliability (Spearman-Brown fit of the split-half curve): "
        "how much of one run's path is shared, stimulus-driven signal. <b>hcp</b> is the GOOD "
        "pool, which Stage A selected for agreeing with C&#772; (r &ge; 0.5), so its rho1 is "
        "biased up; <b>hcp_usable</b> (green) is every usable in-scanner run, unselected like "
        "the offline pool. "
        "<i>hcp_n_to_match_offline</i>: in-scanner subjects needed for a median as reliable as "
        "the offline one from all its subjects. The r columns: each contributor's own path vs "
        "its own dataset's leave-one-out median (all others, or as many as the other dataset "
        "has) and vs the other dataset's median.</p>",
        rel.to_pandas().to_html(index=False, float_format="%.3f"),
        rel_fig,
        "<h2>Which trace predicts an individual best?</h2>",
        "<p>The question Phase 2 asks of deepMReye, asked here of the labels themselves: each "
        "contributor's own path vs a median that excludes it. For a GOOD in-scanner run: the "
        "GOOD median of all others (and of as many others as the offline pool has), the "
        "offline median (independent by construction), and the combined median without that "
        "run. Median r over contributors, content TRs.</p>",
        pred.to_pandas().to_html(index=False, float_format="%.3f"),
        cross_fig,
        "<h2>Timepoint by timepoint: where do they part?</h2>",
        "<p>Spearman rho over content TRs between the distance of the two medians and: the "
        "in-scanner flicker fraction, each dataset's across-subject spread (MAD), the "
        "in-scanner invalid fraction, and the eccentricity of the offline median.</p>",
        tp.to_pandas().to_html(index=False, float_format="%.3f"),
        bins_fig,
        *figs_div,
        "</body></html>",
    ]
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("\n".join(parts))
    print(f"-> {args.out}, {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
