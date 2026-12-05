"""Phase 1: the ground-truth gaze reference: run checks, group-median path, dashboard.

Reads the conservative per-TR paths (scripts/build_conservative_traces.py) and writes,
under <gm>/reference/:

  runs.tsv           per run: QA, content_frac, good, truth, contributor
  truth_<MOVIE>.npz  subjects + [n_sub, n_TR, 2] centred paths of the ground-truth runs
  median/<MOVIE>.npy, _n.npy, _mad.npy   median across contributors (centred), support, MAD
  checks.tsv         per movie: support, r vs the offline C-bar, split-half reliability,
                     leave-one-out r, r vs the other contributor pool and vs the other
                     centring, and the rest-block offset
  loo.tsv            per contributor run: r, slope and median distance vs the median of
                     all OTHER contributors, and its rank correlation with flicker per TR
  flicker.tsv        per movie, flicker timepoint by timepoint: does a TR's flicker
                     fraction predict that run's distance from the others' median there
                     (pooled and per-run Spearman), and do flicker-heavy TRs have a wider
                     across-subject spread (Spearman of mean flicker vs MAD per TR)?
  flicker_bins.tsv   per movie and flicker bin: median distance and count

and results/dashboard/dash_gm_gaze.html for the PI's review. The cleaning parameters are
the ones the traces were made with (<gm>/conservative/params.json); `--set` may change
only the reference-level keys (truth_pool, min_contrib, contrib_min_tr_frac, ...).

`--dataset offline` builds the same reference from the offline replication traces
(build_conservative_traces.py --dataset offline -> data/generated/gm_offline): every run
that cleaned and passed the gates is ground truth (the offline runs have no Stage-A tiers),
and its C-bar check is not independent (C-bar was built from the same offline recordings).

    uv run python scripts/build_gaze_reference.py
    uv run python scripts/build_gaze_reference.py --set truth_pool=usable --html /tmp/x.html
    uv run python scripts/build_gaze_reference.py --dataset offline
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import segments
from hcpet.config import (
    CLEAN_LEVEL_KEYS,
    ConservativeParams,
    conservative_variant,
    parse_overrides,
)
from hcpet.conservative import (
    binned_median,
    center_run,
    centre_path,
    classify_truth,
    group_median_path,
    pearson_finite,
    spearman_finite,
)
from hcpet.gmsweep import leave_one_out_medians, reference_metrics
from hcpet.viz import (
    plot_deviation_by_flicker,
    plot_flicker_timeline,
    plot_loo_scores,
    plot_median_path,
    plot_removal_breakdown,
    plot_run_validity,
)

plt.switch_backend("Agg")
sys.path.insert(0, str(Path(__file__).parent))
from build_conservative_traces import good_runs  # noqa: E402

GEN = Path("data/generated")
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
SUBJ = {"subject": pl.String}
LOO_FLAG = 0.3  # contributors whose r with the others' median is below this are named
REASONS = ("missing_fraction", "edge_fraction", "blink_fraction", "speed_fraction", "dmz_fraction")
FLICKER_EDGES = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])


def content_mask(movie: str) -> np.ndarray:
    return segments.content_tr_mask(segments.build_segment_table(movie, NTR[movie])).to_numpy()


def per_tr(gm: Path, movie: str, subject: str) -> pl.DataFrame:
    return pl.read_parquet(gm / "conservative" / movie / f"{subject}.parquet")


def stack(gm: Path, movie: str, subjects: list[str], cols: tuple[str, ...]) -> np.ndarray:
    """``[n_sub, n_TR, len(cols)]`` of per-TR columns (nulls -> NaN)."""
    if not subjects:
        return np.full((0, NTR[movie], len(cols)), np.nan)
    return np.stack(
        [
            per_tr(gm, movie, s).select(cols).fill_null(np.nan).to_numpy().astype(np.float64)
            for s in subjects
        ]
    )


def paths(gm: Path, movie: str, subjects: list[str]) -> np.ndarray:
    return stack(gm, movie, subjects, ("gaze_x_dva_c", "gaze_y_dva_c"))


def recentre(st: np.ndarray, method: str) -> np.ndarray:
    """Re-centre each uncentred path with ``method`` (for the other-centring check)."""
    return np.stack([centre_path(p, method=method)[0] for p in st]) if len(st) else st


def r_xy(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    return (
        pearson_finite(a[:, 0], b[:, 0], mask, min_n=100),
        pearson_finite(a[:, 1], b[:, 1], mask, min_n=100),
    )


def fig_html(fig: plt.Figure) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    data = base64.b64encode(b.getvalue()).decode()
    return f'<img style="max-width:100%" src="data:image/png;base64,{data}"/>'


def contributors(runs: pl.DataFrame, movie: str) -> list[str]:
    return sorted(runs.filter((pl.col("movie") == movie) & pl.col("contributor"))["subject"])


def load_params(gm: Path, overrides: list[str]) -> ConservativeParams:
    """The traces' parameters, with reference-level overrides only."""
    pj = gm / "conservative" / "params.json"
    if not pj.is_file():
        raise SystemExit(f"{pj} missing: run scripts/build_conservative_traces.py first")
    params = ConservativeParams(**json.loads(pj.read_text()))
    over = parse_overrides(overrides)
    if bad := sorted(set(over) & CLEAN_LEVEL_KEYS):
        raise SystemExit(f"{bad} change the cleaning: re-run build_conservative_traces.py --set")
    return conservative_variant(params, **over)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("hcp", "offline"), default="hcp")
    ap.add_argument("--gm", type=Path, default=None, help="default data/generated/gm[_offline]")
    ap.add_argument("--html", type=Path, default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    offline = args.dataset == "offline"
    sfx = "_offline" if offline else ""
    gm: Path = args.gm or GEN / f"gm{sfx}"
    args.html = args.html or Path(f"results/dashboard/dash_gm_gaze{sfx}.html")
    ref = gm / "reference"
    (ref / "median").mkdir(parents=True, exist_ok=True)
    params = load_params(gm, args.overrides)
    other_pool = "usable" if params.truth_pool == "good" else "good"
    other = conservative_variant(params, truth_pool=other_pool)
    other_centring = "detrend" if params.centring == "median" else "median"
    content = {m: content_mask(m) for m in NTR}

    qa = pl.read_csv(gm / "conservative_qa.tsv", separator="\t", schema_overrides=SUBJ)
    qa = qa.with_columns(pl.col("error").fill_null(""))
    cfrac: list[float | None] = []
    for s, m, err in qa.select("subject", "movie", "error").iter_rows():
        if err:
            cfrac.append(None)
            continue
        p = paths(gm, m, [s])[0]
        cfrac.append(float(np.all(np.isfinite(p), axis=1)[content[m]].mean()))
    qa = qa.with_columns(pl.Series("content_frac", cfrac, dtype=pl.Float64))
    if offline:  # no Stage-A tiers offline: every run that cleaned is "good"
        good = set(qa.select(pl.concat_str("subject", "movie", separator="_")).to_series())
        recovered: set[str] = set()
    else:
        good, recovered = good_runs()
    runs = classify_truth(qa, good, params=params, recovered_good=recovered)
    alt = classify_truth(qa, good, params=other, recovered_good=recovered)
    runs.write_csv(ref / "runs.tsv", separator="\t")

    checks, loo_rows, flick_rows, bin_rows = [], [], [], []
    html_med, loo_figs, flick_figs = [], [], []
    dev_by_bin: dict[str, np.ndarray] = {}
    centres = (FLICKER_EDGES[:-1] + FLICKER_EDGES[1:]) / 2
    for mv in NTR:
        truth = sorted(runs.filter((pl.col("movie") == mv) & pl.col("truth"))["subject"])
        np.savez(ref / f"truth_{mv}.npz", subjects=np.array(truth), paths=paths(gm, mv, truth))
        contrib = contributors(runs, mv)
        st = paths(gm, mv, contrib)
        cb = pl.read_parquet(GEN / "cbar" / f"{mv}.parquet").select("gaze_x_dva", "gaze_y_dva")
        cb = cb.to_numpy().astype(np.float64)
        m = reference_metrics(st, cbar=cb, content=content[mv], min_contrib=params.min_contrib)
        med = group_median_path(st, min_contrib=params.min_contrib)
        centred = m["label"]
        np.save(ref / "median" / f"{mv}.npy", centred)
        np.save(ref / "median" / f"{mv}_n.npy", med.n_contrib)
        np.save(ref / "median" / f"{mv}_mad.npy", med.mad)

        alt_contrib = contributors(alt, mv)
        amed = center_run(
            group_median_path(paths(gm, mv, alt_contrib), min_contrib=params.min_contrib).median
        )[0]
        raw = stack(gm, mv, contrib, ("gaze_x_dva", "gaze_y_dva"))
        omed = center_run(
            group_median_path(recentre(raw, other_centring), min_contrib=params.min_contrib).median
        )[0]
        allm = np.ones(NTR[mv], bool)
        rest = ~content[mv] & np.all(np.isfinite(centred), axis=1)
        ra, ro = r_xy(centred, amed, allm), r_xy(centred, omed, allm)
        checks.append(
            {
                "movie": mv,
                "pool": params.truth_pool,
                "n_truth_runs": len(truth),
                "n_contrib_runs": len(contrib),
                "n_contrib_recovered": runs.filter(
                    (pl.col("movie") == mv) & pl.col("contributor") & pl.col("recovered")
                ).height,
                f"n_contrib_{other_pool}_pool": len(alt_contrib),
                "n_per_tr_min": m["n_per_tr_min"],
                "n_per_tr_median": m["n_per_tr_median"],
                "frac_tr_label": m["frac_tr_label"],
                "r_cbar_x": m["r_cbar_x"],
                "r_cbar_y": m["r_cbar_y"],
                "split_half_x": m["split_half_x"],
                "split_half_y": m["split_half_y"],
                "loo_r_median": m["loo_r_median"],
                "r_other_pool_x": ra[0],
                "r_other_pool_y": ra[1],
                f"r_{other_centring}_x": ro[0],
                f"r_{other_centring}_y": ro[1],
                "rest_mean_x": float(centred[rest, 0].mean()) if rest.any() else float("nan"),
                "rest_mean_y": float(centred[rest, 1].mean()) if rest.any() else float("nan"),
            }
        )

        # --- each contributor vs the others, and flicker timepoint by timepoint --------
        flick = stack(gm, mv, contrib, ("flicker_fraction",))[..., 0]
        loo = leave_one_out_medians(st, min_contrib=params.min_contrib)
        dist = np.hypot(st[..., 0] - loo[..., 0], st[..., 1] - loo[..., 1])  # [n_sub, n_TR]
        loo_r: dict[str, float] = {}
        run_rho = []
        for i, s in enumerate(contrib):
            own = st[i]
            ok = content[mv] & np.all(np.isfinite(own), 1) & np.all(np.isfinite(loo[i]), 1)
            slope = [
                float(np.polyfit(loo[i, ok, a], own[ok, a], 1)[0])
                if ok.sum() >= 100
                else float("nan")
                for a in (0, 1)
            ]
            rx, ry = r_xy(own, loo[i], content[mv])
            rho = spearman_finite(flick[i], dist[i], content[mv], min_n=100)
            run_rho.append(rho)
            loo_r[s] = float(np.nanmean([rx, ry])) if np.isfinite([rx, ry]).any() else float("nan")
            loo_rows.append(
                {
                    "subject": s,
                    "movie": mv,
                    "r_x": rx,
                    "r_y": ry,
                    "slope_x": slope[0],
                    "slope_y": slope[1],
                    "median_dist_dva": float(np.median(dist[i, ok])) if ok.any() else float("nan"),
                    "rho_flicker_dist": rho,
                    "n": int(ok.sum()),
                }
            )
        cmask = np.broadcast_to(content[mv], dist.shape)
        pooled = spearman_finite(flick.ravel(), dist.ravel(), cmask.ravel(), min_n=100)
        dev, cnt = binned_median(flick[cmask], dist[cmask], edges=FLICKER_EDGES)
        dev_by_bin[mv] = dev
        bin_rows += [
            {"movie": mv, "flicker_lo": lo, "flicker_hi": hi, "median_dist_dva": d, "n": int(c)}
            for lo, hi, d, c in zip(FLICKER_EDGES[:-1], FLICKER_EDGES[1:], dev, cnt, strict=True)
        ]
        with np.errstate(invalid="ignore"):
            mean_flick = np.nanmean(flick, axis=0) if len(flick) else np.full(NTR[mv], np.nan)
            n_fl = np.isfinite(flick).sum(axis=0)
            sem_flick = np.nanstd(flick, axis=0) / np.sqrt(np.maximum(n_fl, 1))
        mad_norm = np.hypot(med.mad[:, 0], med.mad[:, 1])
        flick_rows.append(
            {
                "movie": mv,
                "n_runs": len(contrib),
                "mean_flicker_fraction": float(np.nanmean(flick)) if flick.size else float("nan"),
                "rho_pooled_flicker_dist": pooled,
                "rho_run_median": float(np.nanmedian(run_rho))
                if np.isfinite(run_rho).any()
                else float("nan"),
                "frac_runs_rho_pos": float(np.mean(np.array(run_rho)[np.isfinite(run_rho)] > 0))
                if np.isfinite(run_rho).any()
                else float("nan"),
                "rho_tr_flicker_mad": spearman_finite(mean_flick, mad_norm, content[mv], min_n=100),
            }
        )

        fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True, constrained_layout=True)
        plot_median_path(centred, med.mad, med.n_contrib, cb, axes=ax, title=mv)
        html_med.append(fig_html(fig))
        fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
        plot_loo_scores(
            loo_r, threshold=LOO_FLAG, ax=ax, title=f"{mv}: each contributor vs the rest"
        )
        loo_figs.append(fig_html(fig))
        fig, ax = plt.subplots(figsize=(11, 2.5), constrained_layout=True)
        plot_flicker_timeline(
            mean_flick, sem_flick, title=f"{mv}: flicker per TR (mean over contributors)", ax=ax
        )
        flick_figs.append(fig_html(fig))

    chk = pl.DataFrame(checks)
    chk.write_csv(ref / "checks.tsv", separator="\t")
    loo_df = pl.DataFrame(loo_rows)
    loo_df.write_csv(ref / "loo.tsv", separator="\t")
    flk = pl.DataFrame(flick_rows)
    flk.write_csv(ref / "flicker.tsv", separator="\t")
    pl.DataFrame(bin_rows).write_csv(ref / "flicker_bins.tsv", separator="\t")
    (ref / "params.json").write_text(json.dumps(params.model_dump(), indent=1))
    with pl.Config(tbl_cols=-1, tbl_width_chars=250):
        print(chk)
        print(flk)
    for r in checks:
        if not offline and min(r["r_other_pool_x"], r["r_other_pool_y"]) < 0.95:
            print(f"ESCALATE {r['movie']}: r({params.truth_pool}, {other_pool} pool) < 0.95")
        if min(r[f"r_{other_centring}_x"], r[f"r_{other_centring}_y"]) < 0.98:
            print(f"ESCALATE {r['movie']}: r({params.centring}, {other_centring} centring) < 0.98")
        if r["frac_tr_label"] < 0.9:
            print(
                f"ESCALATE {r['movie']}: only {r['frac_tr_label']:.0%} of TRs have >= "
                f"{params.min_contrib} contributors"
            )

    # --- dashboard ---------------------------------------------------------------------
    cleaned = runs.filter(pl.col("error") == "")
    per_movie: dict[str, dict[str, float]] = {}
    for mv in NTR:
        subs = sorted(cleaned.filter((pl.col("movie") == mv) & pl.col("truth"))["subject"])
        if subs:
            means = np.array([per_tr(gm, mv, s).select(REASONS).mean().to_numpy()[0] for s in subs])
            per_movie[mv] = dict(zip(REASONS, means.mean(axis=0), strict=True))
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    plot_removal_breakdown(per_movie, ax=ax)
    removal = fig_html(fig)
    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    plot_run_validity(
        cleaned.filter(pl.col("good"))["frac_tr_valid"].to_numpy(),
        cleaned.filter(~pl.col("good"))["frac_tr_valid"].to_numpy(),
        threshold=params.contrib_min_tr_frac,
        ax=ax,
    )
    validity = fig_html(fig)
    fig, ax = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
    plot_deviation_by_flicker(centres, dev_by_bin, ax=ax)
    dev_fig = fig_html(fig)
    n_fail = runs.height - cleaned.height
    flagged = loo_df.filter(pl.max_horizontal("r_x", "r_y") < LOO_FLAG).sort("movie", "subject")
    flicker_rule = {
        "diagnostic": "a diagnostic only (not removed)",
        "tr": f"a TR is dropped if more than {params.flicker_tr_max_fraction:.0%} of it flickers",
        "sample": "flicker samples are removed with the dead zone",
    }[params.flicker_mode]
    parts = [
        "<html><head><meta charset='utf-8'><title>Group-median gaze reference</title></head><body>",
        "<h1>Phase 1: the ground-truth gaze reference"
        + (" (offline replication)</h1>" if offline else "</h1>"),
        "<p><b>Offline replication</b> (desktop EyeLink, left eye, 1920x1080 screen; no "
        "Stage-A tiers, so every run that cleaned is ground truth). The C&#772; check is not "
        "independent here: C&#772; was built from these recordings with the Stage-A cleaner."
        "</p>"
        if offline
        else "",
        f"<p>{runs.height} runs with an {'offline' if offline else 'in-scanner'} .asc; "
        f"{cleaned.height} cleaned, {n_fail} failed "
        f"to parse; {int(runs['truth'].sum())} ground-truth runs (pool: <b>{params.truth_pool}"
        f"</b>), {int(runs['contributor'].sum())} contribute to the median "
        f"(&ge; {params.contrib_min_tr_frac:.0%} of TRs valid, &ge; {params.min_contrib} per TR). "
        f"Cleaning: missing | edge | speed &gt; {params.max_speed_deg_s:.0f} &deg;/s | blink, "
        f"&plusmn;{params.dmz_ms:.0f} ms dead zone; a TR is kept only with more than "
        f"{params.min_valid_fraction:.0%} valid samples; flicker is {flicker_rule}; "
        f"{params.centring} centring per run.</p>",
        "<h2>Checks per movie</h2>",
        chk.to_pandas().to_html(index=False, float_format="%.3f"),
        "<h2>Group-median paths (blue, &plusmn; MAD) vs the offline C&#772; (orange)</h2>",
        *html_med,
        "<h2>Why samples were removed (ground-truth runs, mean per TR)</h2>",
        removal,
        "<h2>How much of each run survives</h2>",
        validity,
        "<h2>Does every contributor agree with the others?</h2>",
        *loo_figs,
        f"<h3>Contributors with both r &lt; {LOO_FLAG} vs the leave-one-out median</h3>",
        flagged.to_pandas().to_html(index=False, float_format="%.3f")
        if flagged.height
        else "<p>none</p>",
        "<h2>Flicker, timepoint by timepoint</h2>",
        "<p>Flicker is scored per TR (fraction of flagged samples). If it marks bad gaze, a run "
        "should sit further from the others' median at its flicker-heavy TRs (rho &gt; 0), and "
        "TRs where many runs flicker should show a wider spread across subjects.</p>",
        flk.to_pandas().to_html(index=False, float_format="%.3f"),
        dev_fig,
        *flick_figs,
        "</body></html>",
    ]
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("\n".join(parts))
    print(f"-> {ref}, {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
