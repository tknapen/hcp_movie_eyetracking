"""Data-quality report on the in-scanner EyeLink recordings (with the offline rig alongside).

The PI (2026-12-05): "a full report on in scanner asc data quality with things like drifts,
etc, in a proper readable format dashboard". Per run, from the conservative per-TR traces
(build_conservative_traces.py) and the raw .asc headers:

  inventory     sampling rate, remote-mode (HTARGET), TR grid (markers / fitted / rejected),
                Stage-A tier (original or recovered), usable, contributor
  loss          valid TRs, removed samples by reason (missing, edge, blink, speed, dead zone),
                flicker; validity over the run (first vs last quarter, slope per 10 min)
  calibration   EyeLink's calibration record (type, GOOD/FAIR/POOR, number of calibrations,
                gain-change proportion, cross-gain ratios, seconds to the movie start)
  offset        the run's median gaze vs the screen centre (calibration bias)
  drift         rest-block drift (where gaze returns on the blank screen, block by block)
                and residual drift (the run minus the reference median, smoothed over 2 min)
  noise         jitter: TR-to-TR change of the residual
  agreement     r with an INDEPENDENT reference: in-scanner runs vs the offline median,
                offline runs vs the in-scanner GOOD median

Writes data/generated/gm/quality/runs_quality.tsv and results/dashboard/dash_gm_quality.html.

    uv run python scripts/build_quality_report.py --jobs 16
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import segments
from hcpet.config import load_project_config
from hcpet.conservative import pearson_finite
from hcpet.gazequality import (
    residual_drift,
    rest_blocks,
    rest_drift,
    rolling_nanmedian,
    valid_trend,
)
from hcpet.io import calibration_info

sys.path.insert(0, str(Path(__file__).parent))
from build_conservative_traces import RECOVERED_TABLE, RUN_TABLE, asc_path, offline_runs
from build_gaze_reference import GEN, NTR, REASONS, SUBJ, content_mask, fig_html

plt.switch_backend("Agg")

POOLS = {"GOOD": "tab:blue", "other usable": "tab:gray", "offline": "tab:orange"}


def seg_labels(movie: str) -> np.ndarray:
    return segments.build_segment_table(movie, NTR[movie])["segment"].to_numpy()


def run_metrics(
    gm: Path, movie: str, subject: str, ref: np.ndarray, content: np.ndarray, blocks: list
) -> dict:
    t = pl.read_parquet(gm / "conservative" / movie / f"{subject}.parquet").fill_null(np.nan)
    raw = t.select("gaze_x_dva", "gaze_y_dva").to_numpy().astype(np.float64)
    cen = t.select("gaze_x_dva_c", "gaze_y_dva_c").to_numpy().astype(np.float64)
    out: dict[str, float | int] = {
        f"{c.removesuffix('_fraction')}_mean": float(np.nanmean(t[c].to_numpy())) for c in REASONS
    }
    out["flicker_mean"] = float(np.nanmean(t["flicker_fraction"].to_numpy()))
    out["valid_samples_mean"] = float(np.nanmean(t["valid_fraction"].to_numpy()))
    out |= valid_trend(t["valid_fraction"].to_numpy())
    rd = rest_drift(raw, blocks)
    out |= {f"rest_{k}": v for k, v in rd.items() if k not in ("block_tr", "block_xy")}
    out |= residual_drift(cen, ref, content)
    out["r_ref_x"] = pearson_finite(cen[:, 0], ref[:, 0], content, min_n=100)
    out["r_ref_y"] = pearson_finite(cen[:, 1], ref[:, 1], content, min_n=100)
    return out


def cal_one(key: tuple[str, str], path: Path) -> dict:
    try:
        return {"subject": key[0], "movie": key[1]} | calibration_info(path)
    except OSError:
        return {"subject": key[0], "movie": key[1]}


def hist(ax, groups: dict[str, np.ndarray], bins, xlabel: str, title: str = "") -> None:
    for name, v in groups.items():
        v = v[np.isfinite(v)]
        if v.size:
            ax.hist(
                v,
                bins=bins,
                alpha=0.55,
                color=POOLS.get(name),
                label=f"{name} (n={v.size})",
                density=True,
            )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hcp", type=Path, default=GEN / "gm")
    ap.add_argument("--offline", type=Path, default=GEN / "gm_offline")
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_quality.html"))
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args(argv)
    out_dir = args.hcp / "quality"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- tables --------------------------------------------------------------------------
    qa_h = pl.read_csv(args.hcp / "conservative_qa.tsv", separator="\t", schema_overrides=SUBJ)
    qa_o = pl.read_csv(args.offline / "conservative_qa.tsv", separator="\t", schema_overrides=SUBJ)
    runs_h = pl.read_csv(args.hcp / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ)
    runs_o = pl.read_csv(
        args.offline / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ
    )
    tier = pl.read_csv(RUN_TABLE, schema_overrides=SUBJ).select("subject", "movie", "tier")
    if RECOVERED_TABLE.is_file():
        rec = pl.read_csv(RECOVERED_TABLE, separator="\t", schema_overrides=SUBJ).select(
            "subject", "movie", pl.col("tier").alias("tier_recovered")
        )
        tier = tier.join(rec, on=["subject", "movie"], how="left").with_columns(
            pl.coalesce(
                pl.when(pl.col("tier") == "unusable").then(pl.col("tier_recovered")), pl.col("tier")
            ).alias("tier_final")
        )
    else:
        tier = tier.with_columns(
            pl.col("tier").alias("tier_final"), pl.lit(None).alias("tier_recovered")
        )
    h = (
        qa_h.join(
            runs_h.select("subject", "movie", "good", "recovered", "truth", "contributor"),
            on=["subject", "movie"],
            how="left",
        )
        .join(tier, on=["subject", "movie"], how="left")
        .with_columns(pl.lit("hcp").alias("dataset"), pl.col("error").fill_null(""))
    )
    o = qa_o.join(
        runs_o.select("subject", "movie", "contributor"), on=["subject", "movie"], how="left"
    ).with_columns(pl.lit("offline").alias("dataset"), pl.col("error").fill_null(""))

    # calibration records (raw headers, in parallel)
    hroot = load_project_config().paths.hcp_raw_root
    oroot = load_project_config().paths.offline_raw_root
    keys_h = [(s, m) for s, m in h.select("subject", "movie").iter_rows()]
    off_map = {(s, m): a for s, m, a in offline_runs(oroot)}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        cal_h = list(ex.map(cal_one, keys_h, [asc_path(hroot, s, m) for s, m in keys_h]))
        keys_o = list(off_map)
        cal_o = list(ex.map(cal_one, keys_o, [off_map[k] for k in keys_o]))
    h = h.join(pl.from_dicts(cal_h, infer_schema_length=None), on=["subject", "movie"], how="left")
    o = o.join(pl.from_dicts(cal_o, infer_schema_length=None), on=["subject", "movie"], how="left")

    # per-run trace metrics; independent references: in-scanner vs offline median and back
    med = {
        k: {mv: np.load(gm / "reference" / "median" / f"{mv}.npy") for mv in NTR}
        for k, gm in (("hcp", args.hcp), ("offline", args.offline))
    }
    rows = []
    for ds, gm, df, ref_of in (
        ("hcp", args.hcp, h, "offline"),
        ("offline", args.offline, o, "hcp"),
    ):
        for mv in NTR:
            content = content_mask(mv)
            blocks = rest_blocks(seg_labels(mv))
            subs = df.filter((pl.col("movie") == mv) & (pl.col("error") == ""))["subject"]
            rows.extend(
                {"dataset": ds, "subject": s, "movie": mv}
                | run_metrics(gm, mv, s, med[ref_of][mv], content, blocks)
                for s in subs
            )
    # NaN (metric undefined, e.g. < 2 rest blocks) -> null, so drop_nulls/medians skip it
    met = pl.from_dicts(rows, infer_schema_length=None).with_columns(
        pl.col(pl.Float64).fill_nan(None)
    )
    allq = pl.concat([h, o], how="diagonal_relaxed").join(
        met, on=["dataset", "subject", "movie"], how="left"
    )
    allq = allq.with_columns(
        pl.when(pl.col("dataset") == "offline")
        .then(pl.lit("offline"))
        .when(pl.col("good").fill_null(False))
        .then(pl.lit("GOOD"))
        .when(pl.col("usable").fill_null(False))
        .then(pl.lit("other usable"))
        .otherwise(pl.lit("rejected"))
        .alias("pool"),
        ((pl.col("r_ref_x") + pl.col("r_ref_y")) / 2).alias("r_ref"),
        pl.max_horizontal(pl.col("rest_range_x").abs(), pl.col("rest_range_y").abs()).alias(
            "rest_range_max"
        ),
    )
    allq.write_csv(out_dir / "runs_quality.tsv", separator="\t")
    print(f"{allq.height} runs -> {out_dir / 'runs_quality.tsv'}")

    H = allq.filter(pl.col("dataset") == "hcp")
    cleaned = allq.filter(pl.col("error") == "")

    def pool_v(col: str, df: pl.DataFrame = cleaned) -> dict[str, np.ndarray]:
        return {p: df.filter(pl.col("pool") == p)[col].cast(pl.Float64).to_numpy() for p in POOLS}

    figs: dict[str, list[str]] = {
        k: [] for k in ("inventory", "loss", "time", "cal", "drift", "noise", "predict", "subject")
    }

    # --- inventory -------------------------------------------------------------------------
    inv = (
        H.with_columns(
            pl.when(pl.col("error") != "")
            .then(pl.lit("failed to parse"))
            .when(pl.col("tr_grid") == "none")
            .then(pl.lit("grid rejected"))
            .otherwise(
                pl.format(
                    "{} Hz, {}",
                    pl.col("sampling_rate_hz").cast(pl.Int64),
                    pl.when(pl.col("tr_grid") == "fitted")
                    .then(pl.lit("fitted grid"))
                    .otherwise(pl.lit("all markers")),
                )
            )
            .alias("kind")
        )
        .group_by("movie", "kind")
        .len()
        .pivot(on="kind", index="movie", values="len")
        .fill_null(0)
        .sort("movie")
    )
    funnel = [
        ("in-scanner .asc", H.height),
        ("parsed", H.filter(pl.col("error") == "").height),
        ("usable (gates)", int(H["usable"].fill_null(False).sum())),
        ("Stage-A GOOD", int((H["tier_final"] == "good").sum())),
        (
            "  of which recovered",
            int(((H["tier"] == "unusable") & (H["tier_final"] == "good")).sum()),
        ),
        ("GOOD contributors", int(H["contributor"].fill_null(False).sum())),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    ax[0].barh([f[0] for f in funnel][::-1], [f[1] for f in funnel][::-1], color="tab:blue")
    for i, (_, n) in enumerate(funnel[::-1]):
        ax[0].text(n, i, f" {n}", va="center", fontsize=8)
    ax[0].set_title("From recordings to the reference (4 movies)")
    kinds = [c for c in inv.columns if c != "movie"]
    bottom = np.zeros(inv.height)
    for c in kinds:
        ax[1].bar(inv["movie"], inv[c], bottom=bottom, label=c)
        bottom += inv[c].to_numpy()
    ax[1].legend(fontsize=7)
    ax[1].set_title("Recording type per movie")
    figs["inventory"].append(fig_html(fig))

    # --- loss --------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    hist(
        ax[0], pool_v("frac_tr_valid"), np.linspace(0, 1, 26), "fraction of TRs kept (> 50% valid)"
    )
    hist(
        ax[1],
        pool_v("removed_fraction_in_tr"),
        np.linspace(0, 1, 26),
        "fraction of in-TR samples removed",
    )
    hist(ax[2], pool_v("flicker_mean"), np.linspace(0, 0.6, 25), "flicker fraction (diagnostic)")
    figs["loss"].append(fig_html(fig))
    reason_tbl = (
        cleaned.group_by("pool")
        .agg(
            pl.len().alias("runs"),
            *[
                pl.col(f"{c.removesuffix('_fraction')}_mean")
                .mean()
                .alias(c.removesuffix("_fraction"))
                for c in REASONS
            ],
            pl.col("flicker_mean").mean().alias("flicker"),
        )
        .sort("pool")
    )
    fig, ax = plt.subplots(figsize=(7, 3.4), constrained_layout=True)
    reasons = [c.removesuffix("_fraction") for c in REASONS]
    left = np.zeros(reason_tbl.height)
    for r in reasons:
        ax.barh(reason_tbl["pool"], reason_tbl[r], left=left, label=r)
        left += reason_tbl[r].to_numpy()
    ax.set_xlabel("mean fraction of samples per TR")
    ax.set_title("Why samples are removed")
    ax.legend(fontsize=7, ncol=5, loc="lower right")
    figs["loss"].append(fig_html(fig))
    rate_df = cleaned.filter((pl.col("dataset") == "hcp") & pl.col("usable"))
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
    for a, col, lab in zip(
        ax,
        ("frac_tr_valid", "removed_fraction_in_tr", "flicker_mean", "r_ref"),
        ("TRs kept", "samples removed", "flicker", "r with offline median"),
        strict=True,
    ):
        groups = []
        names = []
        for (sr, grid), g in rate_df.group_by("sampling_rate_hz", "tr_grid", maintain_order=True):
            groups.append(g[col].drop_nans().drop_nulls().to_numpy())
            names.append(f"{int(sr)} Hz\n{grid}\n(n={g.height})")
        order = np.argsort(names)
        a.boxplot(
            [groups[i] for i in order], tick_labels=[names[i] for i in order], showfliers=False
        )
        a.tick_params(axis="x", labelsize=6)
        a.set_title(lab, fontsize=9)
    fig.suptitle("Usable in-scanner runs by sampling rate and TR grid", fontsize=10)
    figs["loss"].append(fig_html(fig))

    # --- over the run ------------------------------------------------------------------------
    fig, axs = plt.subplots(4, 1, figsize=(11, 8), sharex=False, constrained_layout=True)
    for a, mv in zip(axs, NTR, strict=True):
        content = content_mask(mv)
        t = np.arange(NTR[mv])
        for ds, gm in (("hcp", args.hcp), ("offline", args.offline)):
            df = cleaned.filter((pl.col("dataset") == ds) & (pl.col("movie") == mv))
            for p in ["GOOD", "other usable"] if ds == "hcp" else ["offline"]:
                subs = df.filter(pl.col("pool") == p)["subject"].to_list()
                if not subs:
                    continue
                v = np.stack(
                    [
                        pl.read_parquet(gm / "conservative" / mv / f"{s}.parquet")["valid_fraction"]
                        .fill_null(np.nan)
                        .to_numpy()
                        for s in subs
                    ]
                )
                a.plot(t, np.nanmean(v, 0), color=POOLS[p], lw=0.7, label=f"{p} (n={len(subs)})")
        a.fill_between(t, 0, 1, where=~content, color="0.92", step="mid", lw=0)
        a.set_ylim(0, 1)
        a.set_ylabel(f"{mv}\nvalid samples")
    axs[0].legend(fontsize=7, ncol=3)
    axs[0].set_title("Valid samples per TR over the run (mean over runs; grey: rest)")
    axs[-1].set_xlabel("TR")
    figs["time"].append(fig_html(fig))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    hist(
        ax[0],
        pool_v("valid_slope"),
        np.linspace(-0.4, 0.4, 33),
        "change in valid samples per 10 min",
    )
    for p in POOLS:
        g = cleaned.filter(pl.col("pool") == p)
        ax[1].scatter(
            g["valid_first_quarter"],
            g["valid_last_quarter"],
            s=6,
            alpha=0.5,
            color=POOLS[p],
            label=p,
        )
    ax[1].plot([0, 1], [0, 1], color="0.5", lw=0.8)
    ax[1].set_xlabel("valid samples, first quarter")
    ax[1].set_ylabel("valid samples, last quarter")
    ax[1].legend(fontsize=7)
    figs["time"].append(fig_html(fig))

    # --- calibration ---------------------------------------------------------------------------
    cal_tbl = (
        H.filter(pl.col("error") == "")
        .group_by("cal_type", "cal_result")
        .len()
        .sort("len", descending=True)
    )
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    hcu = cleaned.filter(pl.col("dataset") == "hcp")
    for p in ("GOOD", "other usable"):
        g = hcu.filter(pl.col("pool") == p)
        ax[0].scatter(
            g["gain_change_x"], g["gain_change_y"], s=6, alpha=0.5, color=POOLS[p], label=p
        )
        ax[1].scatter(
            g["cal_to_trial1_s"] / 60, g["r_ref"], s=6, alpha=0.5, color=POOLS[p], label=p
        )
    ax[0].set_xlabel("gain change proportion x")
    ax[0].set_ylabel("gain change proportion y")
    ax[0].set_title("EyeLink calibration fit", fontsize=10)
    ax[0].legend(fontsize=7)
    ax[1].set_xscale("symlog")
    ax[1].set_xlabel("minutes from calibration to the movie")
    ax[1].set_ylabel("r with offline median")
    ax[1].set_title("Does an older calibration hurt?", fontsize=10)
    ax[2].hist(
        hcu["n_calibrations"].drop_nulls().to_numpy(), bins=np.arange(-0.5, 8.5), color="tab:blue"
    )
    ax[2].set_xlabel("calibrations in the file")
    ax[2].set_title("Recalibrations", fontsize=10)
    figs["cal"].append(fig_html(fig))
    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    for p in POOLS:
        g = cleaned.filter(pl.col("pool") == p)
        ax.scatter(g["offset_x_dva"], g["offset_y_dva"], s=7, alpha=0.5, color=POOLS[p], label=p)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set_xlabel("median gaze x vs screen centre (dva)")
    ax.set_ylabel("median gaze y (dva)")
    ax.set_title("Per-run offset (calibration bias + viewing)")
    ax.legend(fontsize=7)
    ax.set_aspect("equal")
    figs["cal"].append(fig_html(fig))

    # --- drift ---------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    hist(ax[0], pool_v("rest_slope_x"), np.linspace(-3, 3, 41), "rest-block drift x (dva / 10 min)")
    hist(ax[1], pool_v("rest_slope_y"), np.linspace(-3, 3, 41), "rest-block drift y (dva / 10 min)")
    hist(
        ax[2], pool_v("rest_range_max"), np.linspace(0, 6, 31), "rest-block range, worse axis (dva)"
    )
    figs["drift"].append(fig_html(fig))
    # examples: rest-block trajectories of 4 GOOD runs per movie, across the drift range
    fig, axs = plt.subplots(2, 4, figsize=(13, 5), constrained_layout=True, sharey="row")
    for j, mv in enumerate(NTR):
        g = (
            cleaned.filter((pl.col("pool") == "GOOD") & (pl.col("movie") == mv))
            .filter(pl.col("rest_n_blocks") >= 2)
            .drop_nulls("rest_range_max")
            .sort("rest_range_max")
        )
        if g.height == 0:
            continue
        pick = g[np.linspace(0, g.height - 1, 4).astype(int)]
        blocks = rest_blocks(seg_labels(mv))
        for s, rr in pick.select("subject", "rest_range_max").iter_rows():
            t = pl.read_parquet(args.hcp / "conservative" / mv / f"{s}.parquet").fill_null(np.nan)
            d = rest_drift(t.select("gaze_x_dva", "gaze_y_dva").to_numpy().astype(float), blocks)
            for k in (0, 1):
                axs[k, j].plot(
                    d["block_tr"] / 60,
                    d["block_xy"][:, k] - d["block_xy"][0, k],
                    marker="o",
                    ms=3,
                    lw=0.8,
                    label=f"{s} ({rr:.1f})",
                )
        axs[0, j].set_title(mv, fontsize=9)
        axs[1, j].set_xlabel("minutes into the run")
        axs[0, j].legend(fontsize=6)
    axs[0, 0].set_ylabel("rest fixation x - first (dva)")
    axs[1, 0].set_ylabel("rest fixation y - first (dva)")
    fig.suptitle(
        "Rest-block fixation over the run: 4 GOOD runs per movie, least to most drift", fontsize=10
    )
    figs["drift"].append(fig_html(fig))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    hist(
        ax[0],
        pool_v("drift_range_x"),
        np.linspace(0, 4, 41),
        "residual drift range x (dva)",
        "slow deviation from the other dataset's median",
    )
    hist(ax[1], pool_v("drift_range_y"), np.linspace(0, 4, 41), "residual drift range y (dva)")
    figs["drift"].append(fig_html(fig))
    # residual traces: least / median / most drifting GOOD run of MOVIE2
    mv = "MOVIE2"
    g = (
        cleaned.filter((pl.col("pool") == "GOOD") & (pl.col("movie") == mv))
        .drop_nulls("drift_range_y")
        .sort("drift_range_y")
    )
    if g.height:
        fig, axs = plt.subplots(3, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
        content = content_mask(mv)
        for a, i in zip(axs, (0, g.height // 2, g.height - 1), strict=True):
            s = g["subject"][i]
            t = pl.read_parquet(args.hcp / "conservative" / mv / f"{s}.parquet").fill_null(np.nan)
            r = (
                t.select("gaze_x_dva_c", "gaze_y_dva_c").to_numpy().astype(float)
                - med["offline"][mv]
            )
            r[~content] = np.nan
            for k, c in ((0, "tab:purple"), (1, "tab:green")):
                a.plot(r[:, k], color=c, lw=0.4, alpha=0.4)
                a.plot(rolling_nanmedian(r[:, k], 121), color=c, lw=1.5, label="xy"[k])
            a.axhline(0, color="0.5", lw=0.6)
            a.set_ylim(-6, 6)
            a.set_ylabel(f"{s}\nresidual (dva)")
        axs[0].legend(fontsize=7)
        axs[0].set_title(
            f"{mv}: GOOD runs with the least, median and most residual drift in y (thin: per TR; thick: 2-min median)"
        )
        axs[-1].set_xlabel("TR")
        figs["drift"].append(fig_html(fig))

    # --- noise ---------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    hist(
        ax[0], pool_v("jitter_x"), np.linspace(0, 4, 41), "jitter x (median |TR-to-TR change|, dva)"
    )
    hist(ax[1], pool_v("jitter_y"), np.linspace(0, 4, 41), "jitter y (dva)")
    figs["noise"].append(fig_html(fig))

    # --- what predicts agreement ---------------------------------------------------------------
    mcols = [
        "frac_tr_valid", "removed_fraction_in_tr", "blink_mean", "missing_mean", "edge_mean",
        "speed_mean", "flicker_mean", "valid_slope", "rest_range_max", "drift_range_x",
        "drift_range_y", "jitter_x", "jitter_y", "gain_change_x", "gain_change_y", "r_ref",
    ]  # fmt: skip
    hu = cleaned.filter((pl.col("dataset") == "hcp") & pl.col("usable").fill_null(False))
    X = hu.select([pl.col(c).cast(pl.Float64) for c in mcols]).to_pandas()
    corr = X.corr(method="spearman").to_numpy()
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(mcols)), mcols, rotation=70, fontsize=7)
    ax.set_yticks(range(len(mcols)), mcols, fontsize=7)
    for i in range(len(mcols)):
        for j in range(len(mcols)):
            if np.isfinite(corr[i, j]):
                ax.text(j, i, f"{corr[i, j]:.1f}", ha="center", va="center", fontsize=5)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title(
        f"Spearman correlations between per-run quality metrics (usable in-scanner runs, n={hu.height})"
    )
    figs["predict"].append(fig_html(fig))
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), constrained_layout=True, sharey=True)
    for a, c, lab in zip(
        ax,
        ("frac_tr_valid", "jitter_y", "drift_range_y", "flicker_mean"),
        ("TRs kept", "jitter y (dva)", "residual drift y (dva)", "flicker"),
        strict=True,
    ):
        for p in ("GOOD", "other usable"):
            g = hu.filter(pl.col("pool") == p)
            a.scatter(g[c], g["r_ref"], s=6, alpha=0.5, color=POOLS[p], label=p)
        a.set_xlabel(lab)
    ax[0].set_ylabel("r with offline median")
    ax[0].legend(fontsize=7)
    figs["predict"].append(fig_html(fig))

    # --- subject x movie -------------------------------------------------------------------------
    piv = (
        H.filter(pl.col("error") == "")
        .pivot(on="movie", index="subject", values="frac_tr_valid")
        .sort("subject")
    )
    mv_cols = [c for c in NTR if c in piv.columns]
    M = piv.select(mv_cols).to_numpy().astype(float)
    order = np.argsort(-np.nanmean(M, axis=1))
    fig, ax = plt.subplots(figsize=(4.5, 11), constrained_layout=True)
    im = ax.imshow(M[order], aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(mv_cols)), mv_cols, fontsize=8)
    ax.set_yticks([])
    ax.set_ylabel(f"{M.shape[0]} subjects (sorted by mean)")
    fig.colorbar(im, ax=ax, shrink=0.4, label="TRs kept")
    ax.set_title("TRs kept, subject x movie\n(blank: no run)", fontsize=9)
    figs["subject"].append(fig_html(fig))
    pairs = []
    for i in range(len(mv_cols)):
        for b_ in mv_cols[i + 1 :]:
            ok = np.isfinite(M[:, i]) & np.isfinite(M[:, mv_cols.index(b_)])
            if ok.sum() > 10:
                pairs.append(np.corrcoef(M[ok, i], M[ok, mv_cols.index(b_)])[0, 1])
    subj_consistency = float(np.mean(pairs)) if pairs else float("nan")

    # --- tables --------------------------------------------------------------------------------
    summ = (
        cleaned.group_by("pool")
        .agg(
            pl.len().alias("runs"),
            pl.col("frac_tr_valid").median().alias("TRs kept"),
            pl.col("removed_fraction_in_tr").median().alias("samples removed"),
            pl.col("flicker_mean").median().alias("flicker"),
            pl.col("rest_slope_x").abs().median().alias("|rest drift x| /10min"),
            pl.col("rest_slope_y").abs().median().alias("|rest drift y| /10min"),
            pl.col("drift_range_x").median().alias("resid drift x"),
            pl.col("drift_range_y").median().alias("resid drift y"),
            pl.col("jitter_x").median().alias("jitter x"),
            pl.col("jitter_y").median().alias("jitter y"),
            pl.col("r_ref").median().alias("r independent ref"),
        )
        .sort("pool")
    )
    summ.write_csv(out_dir / "summary.tsv", separator="\t")
    with pl.Config(tbl_cols=-1, tbl_width_chars=250):
        print(summ)
        print(cal_tbl)
        print(f"subject consistency of TRs kept across movies: r = {subj_consistency:.2f}")
    worst = (
        hu.filter(pl.col("pool") == "GOOD")
        .sort("r_ref")
        .head(12)
        .select(
            "subject",
            "movie",
            "sampling_rate_hz",
            "tr_grid",
            "frac_tr_valid",
            "flicker_mean",
            "rest_range_max",
            "drift_range_y",
            "jitter_y",
            "r_ref",
        )
    )
    full = cleaned.select(
        "dataset", "pool", "subject", "movie", "sampling_rate_hz", "tr_grid", "cal_result",
        "frac_tr_valid", "removed_fraction_in_tr", "flicker_mean", "valid_slope",
        "offset_x_dva", "offset_y_dva", "rest_slope_x", "rest_slope_y", "rest_range_max",
        "drift_range_x", "drift_range_y", "jitter_x", "jitter_y", "r_ref",
    ).sort("dataset", "movie", "subject")  # fmt: skip
    fmt = {"float_format": "%.3f", "index": False}
    parts = [
        "<html><head><meta charset='utf-8'><title>In-scanner eye-tracking data quality</title></head><body>",
        "<h1>In-scanner eye-tracking data quality</h1>",
        "<p>Every HCP 7T movie run with an EyeLink file, after the conservative cleaning (the "
        "same parameters as the group-median reference); the offline replication on its "
        "desktop tracker is shown alongside as the quality to aim for. Pools: <b>GOOD</b> "
        "(Stage-A GOOD, incl. the recovered 500 Hz / fitted-grid runs), <b>other usable</b> "
        "(passed the gates but not GOOD), <b>offline</b>. Agreement is always scored against "
        "an <i>independent</i> reference: in-scanner runs against the offline median, offline "
        "runs against the in-scanner GOOD median.</p>",
        "<h2>Summary per pool (medians over runs)</h2>",
        summ.to_pandas().to_html(**fmt),
        "<h2>1. What there is</h2>",
        inv.to_pandas().to_html(index=False),
        *figs["inventory"],
        "<h2>2. How much is lost, and why</h2>",
        "<p>A TR is kept when more than half of its samples survive the removal of missing, "
        "edge, blink and too-fast samples plus a dead zone around each. Flicker is not removed; "
        "it is shown as a diagnostic.</p>",
        reason_tbl.to_pandas().to_html(**fmt),
        *figs["loss"],
        "<h2>3. Over the course of a run</h2>",
        "<p>Does tracking degrade as the run goes on (fatigue, drying eyes, head sinking into "
        "the coil)?</p>",
        *figs["time"],
        "<h2>4. Calibration</h2>",
        "<p>The files carry no validation, only EyeLink's calibration record: its verdict, "
        "the fit diagnostics, and when it was done. The per-run offset is the median gaze "
        "relative to the screen centre: calibration bias plus where people look on average.</p>",
        cal_tbl.to_pandas().to_html(index=False),
        *figs["cal"],
        "<h2>5. Drift</h2>",
        "<p><b>Rest-block drift</b>: during the blank rest blocks gaze returns to the centre; "
        "the median position of each block, over the run, traces the slow drift of the "
        "tracker calibration directly, without the movie. <b>Residual drift</b>: the run's "
        "centred path minus the independent reference, smoothed over 2 minutes; its 5-95% "
        "span is how far the run slowly wanders from where people look.</p>",
        *figs["drift"],
        "<h2>6. Noise</h2>",
        "<p>Jitter: the median absolute TR-to-TR change of the residual: fast noise that no "
        "one else shares.</p>",
        *figs["noise"],
        "<h2>7. What predicts a good trace?</h2>",
        *figs["predict"],
        "<h3>GOOD runs that agree least with the offline median</h3>",
        worst.to_pandas().to_html(**fmt),
        "<h2>8. Subjects vs sessions</h2>",
        f"<p>Is quality a property of the person? The mean correlation of the fraction of TRs "
        f"kept between a subject's movies is <b>r = {subj_consistency:.2f}</b>.</p>",
        *figs["subject"],
        "<h2>9. Every run</h2>",
        "<details><summary>Show the per-run table</summary>",
        full.to_pandas().to_html(**fmt),
        "</details>",
        "</body></html>",
    ]
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("\n".join(parts))
    print(f"-> {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
