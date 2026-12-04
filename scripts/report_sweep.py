"""Score every setting of the Phase-1 parameter sweep and write dash_gm_sweep.html.

Reads scripts/sweep_conservative.py's output (<sweep>/settings.json, runs/*/*.npz) and, for
every setting of the sweep (clean-level x reference-level, hcpet.gmsweep.expand_sweep)
and movie, builds the group median from that setting's contributor runs and scores it
(hcpet.gmsweep.reference_metrics):

- r with the offline normative path C-bar on content TRs, on the setting's own labelled
  TRs and on the TRs that every setting meeting the coverage floor labels
  (``r_cbar_common``: like for like, since stricter settings label fewer, easier TRs);
- split-half reliability of the median; leave-one-out r of each contributor (Phase 2's
  test); label coverage and support; the fraction of in-TR samples removed.

Writes <sweep>/metrics.tsv (setting x movie), <sweep>/summary.tsv (per setting, movies
averaged; frac_tr_label_min = worst movie) and results/dashboard/dash_gm_sweep.html. The
suggested setting is the best r_cbar_common among settings that label at least
min_frac_tr_label of the TRs in every movie: a suggestion for the PI, not a decision.

    uv run python scripts/report_sweep.py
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
from hcpet.config import ConservativeParams
from hcpet.conservative import classify_truth, pearson_finite
from hcpet.gmsweep import SweepSpec, expand_sweep, reference_metrics, select_setting
from hcpet.viz import plot_sweep_param

plt.switch_backend("Agg")

GEN = Path("data/generated")
RUN_TABLE = Path("results/dashboard/run_table.csv")
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
SUBJ = {"subject": pl.String}
PLOTTED = {
    "r_cbar_common": "r with C̄ (common TRs)",
    "split_half": "split-half reliability",
    "loo_r_median": "leave-one-out r (median)",
    "frac_tr_label": "fraction of TRs labelled",
}


def fig_html(fig: plt.Figure) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"/>'


def load_movie(sweep: Path, movie: str) -> tuple[list[str], np.ndarray, pl.DataFrame]:
    """Subjects, paths ``[n_run, n_setting, n_TR, 2]`` and the per-run per-setting QA."""
    subs, arrs, rows = [], [], []
    for npz in sorted((sweep / "runs" / movie).glob("*.npz")):
        with np.load(npz) as z:
            arrs.append(z["paths"].astype(np.float64))
            qa = json.loads(str(z["qa"]))
        subs.append(npz.stem)
        rows += [{"subject": npz.stem, "movie": movie, "setting": i} | q for i, q in enumerate(qa)]
    qa_df = pl.from_dicts(rows, infer_schema_length=None)
    for col, dtype in (("usable", pl.Boolean), ("frac_tr_valid", pl.Float64)):
        if col not in qa_df.columns:
            qa_df = qa_df.with_columns(pl.lit(None, dtype=dtype).alias(col))
    return subs, np.stack(arrs), qa_df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", type=Path, default=GEN / "gm" / "sweep")
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_sweep.html"))
    ap.add_argument("--splits", type=int, default=20)
    args = ap.parse_args(argv)
    meta = json.loads((args.sweep / "settings.json").read_text())
    base = ConservativeParams(**meta["base"])
    spec = SweepSpec(**meta["spec"])
    combos = expand_sweep(spec, base)
    n_clean = max(c.clean_index for c in combos) + 1
    if n_clean != len(meta["clean"]):
        raise SystemExit(
            f"{args.sweep}/settings.json does not match its own spec: re-run the sweep"
        )
    good = set(
        pl.read_csv(RUN_TABLE, schema_overrides=SUBJ)
        .filter(pl.col("tier") == "good")
        .select(pl.concat_str("subject", "movie", separator="_"))
        .to_series()
    )

    rows: list[dict] = []
    for mv in NTR:
        subs, P, qa = load_movie(args.sweep, mv)
        content = segments.content_tr_mask(segments.build_segment_table(mv, NTR[mv])).to_numpy()
        cb = pl.read_parquet(GEN / "cbar" / f"{mv}.parquet").select("gaze_x_dva", "gaze_y_dva")
        cb = cb.to_numpy().astype(np.float64)
        idx = {s: i for i, s in enumerate(subs)}
        labels = {}
        for c in combos:
            q = qa.filter(pl.col("setting") == c.clean_index).with_columns(
                pl.col("error").fill_null("")
            )
            runs = classify_truth(q, good, params=c.params)
            contrib = sorted(runs.filter(pl.col("contributor"))["subject"])
            truth = runs.filter(pl.col("truth"))
            st = P[[idx[s] for s in contrib], c.clean_index] if contrib else P[:0, 0]
            m = reference_metrics(
                st, cbar=cb, content=content, min_contrib=c.params.min_contrib, n_splits=args.splits
            )
            labels[c.label] = m.pop("label")
            rows.append(
                {"setting": c.label, "movie": mv}
                | m
                | {
                    "n_truth_runs": truth.height,
                    "removed_fraction_in_tr": float(truth["removed_fraction_in_tr"].mean())
                    if truth.height and "removed_fraction_in_tr" in truth.columns
                    else float("nan"),
                }
            )
        # Like-for-like TRs: those every setting with enough coverage labels. A setting
        # below the coverage floor (e.g. flicker as a sample mask) must not empty the mask
        # for everyone; it is scored on the common TRs it does label.
        mv_rows = rows[-len(combos) :]
        eligible = [r["setting"] for r in mv_rows if r["frac_tr_label"] >= spec.min_frac_tr_label]
        common = content.copy()
        for lab in eligible:
            common &= np.all(np.isfinite(labels[lab]), axis=1)
        for r in mv_rows:
            lab = labels[r["setting"]]
            r["n_common_trs"] = int((common & np.all(np.isfinite(lab), axis=1)).sum())
            r["r_cbar_common_x"] = pearson_finite(lab[:, 0], cb[:, 0], common, min_n=100)
            r["r_cbar_common_y"] = pearson_finite(lab[:, 1], cb[:, 1], common, min_n=100)
        print(
            f"{mv}: {len(subs)} runs, {len(combos)} settings ({len(eligible)} with enough "
            f"coverage), {int(common.sum())} common TRs"
        )

    met = pl.DataFrame(rows).with_columns(
        ((pl.col("r_cbar_common_x") + pl.col("r_cbar_common_y")) / 2).alias("r_cbar_common"),
        ((pl.col("r_cbar_x") + pl.col("r_cbar_y")) / 2).alias("r_cbar"),
        ((pl.col("split_half_x") + pl.col("split_half_y")) / 2).alias("split_half"),
    )
    met.write_csv(args.sweep / "metrics.tsv", separator="\t")
    order = {c.label: i for i, c in enumerate(combos)}
    summ = (
        met.group_by("setting")
        .agg(
            pl.col("r_cbar_common").mean(),
            pl.col("r_cbar").mean(),
            pl.col("split_half").mean(),
            pl.col("loo_r_median").mean(),
            pl.col("frac_tr_label").min().alias("frac_tr_label_min"),
            pl.col("frac_tr_label").mean().alias("frac_tr_label_mean"),
            pl.col("n_contrib_runs").sum().alias("n_contrib_runs"),
            pl.col("n_per_tr_min").min(),
            pl.col("removed_fraction_in_tr").mean(),
        )
        .with_columns(pl.col("setting").replace_strict(order).alias("_o"))
        .sort("_o")
        .drop("_o")
    )
    summ.write_csv(args.sweep / "summary.tsv", separator="\t")
    pick = select_setting(
        summ.rename({"setting": "label"}).to_dicts(),
        metric="r_cbar_common",
        min_frac_tr_label=spec.min_frac_tr_label,
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, float_precision=3):
        print(summ)
    print(
        f"suggested (best r_cbar_common with frac_tr_label_min >= {spec.min_frac_tr_label}): {pick}"
    )

    # --- one panel per swept key and metric (OFAT: the baseline + that key's values) --------
    figs = []
    swept = list(spec.clean) + list(spec.reference)
    for key in swept:
        base_v = getattr(base, key)
        vals = sorted(
            {base_v}
            | {
                c.params.model_dump()[key]
                for c in combos
                if set(c.clean) | set(c.reference) == {key}
            },
            key=lambda v: (str(type(v)), v),
        )
        if len(vals) < 2:
            continue
        labs = [
            "baseline"
            if v == base_v
            else next(
                c.label
                for c in combos
                if set(c.clean) | set(c.reference) == {key} and c.params.model_dump()[key] == v
            )
            for v in vals
        ]
        fig, axes = plt.subplots(
            1, len(PLOTTED), figsize=(4 * len(PLOTTED), 2.8), constrained_layout=True
        )
        for ax, (metric, ylabel) in zip(axes, PLOTTED.items(), strict=True):
            per_movie = {
                mv: np.array(
                    [
                        met.filter((pl.col("setting") == lab) & (pl.col("movie") == mv))[
                            metric
                        ].item()
                        for lab in labs
                    ],
                    dtype=np.float64,
                )
                for mv in NTR
            }
            plot_sweep_param(vals, per_movie, baseline=base_v, ylabel=ylabel, title=key, ax=ax)
        figs.append(fig_html(fig))

    parts = [
        "<html><head><meta charset='utf-8'><title>Gaze-reference parameter sweep</title>",
        "<style>body{font-family:sans-serif;max-width:1700px;margin:auto}"
        "table{border-collapse:collapse;font-size:12px}td,th{padding:2px 6px;border:1px solid #ccc}"
        "</style></head><body>",
        "<h1>Phase 1: which cleaning and pooling settings give the best gaze reference?</h1>",
        f"<p>Baseline (configs/qa.yaml): dead zone &plusmn;{base.dmz_ms:.0f} ms, speed &le; "
        f"{base.max_speed_deg_s:.0f} &deg;/s, a TR kept with more than "
        f"{base.min_valid_fraction:.0%} valid samples, flicker {base.flicker_mode}, "
        f"{base.centring} centring, pool {base.truth_pool}, &ge; {base.min_contrib} runs per TR. "
        f"Sweep mode <b>{spec.mode}</b>: {len(combos)} settings. Every setting keeps the PI's "
        "floors (dead zone &ge; 150 ms, TRs need more than 50% valid samples).</p>",
        "<p><b>How to read it.</b> <i>r with C&#772; (common TRs)</i> compares each setting's "
        "median with the offline replication's normative path on the TRs every setting labels: "
        "independent data, like for like. <i>Split-half</i> is the reliability of the median "
        "itself; <i>leave-one-out r</i> is how well the others' median predicts one run's own "
        "path (Phase 2 tests against own paths); <i>fraction labelled</i> is how much of the "
        "movie gets a training label.</p>",
        f"<p><b>Suggested setting</b> (best r with C&#772; on common TRs among settings labelling "
        f"&ge; {spec.min_frac_tr_label:.0%} of TRs in every movie): <b>{pick}</b>. "
        "A suggestion for the PI, not a decision.</p>",
        "<h2>Summary (movies averaged)</h2>",
        summ.to_pandas().to_html(index=False, float_format="%.3f"),
        "<h2>One parameter at a time (dashed line: the baseline)</h2>",
        *figs,
        "<h2>Per movie</h2>",
        met.select(
            "setting",
            "movie",
            "n_contrib_runs",
            "n_per_tr_min",
            "frac_tr_label",
            "r_cbar_x",
            "r_cbar_y",
            "r_cbar_common_x",
            "r_cbar_common_y",
            "split_half_x",
            "split_half_y",
            "loo_r_median",
            "removed_fraction_in_tr",
        )
        .to_pandas()
        .to_html(index=False, float_format="%.3f"),
        "</body></html>",
    ]
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("\n".join(parts))
    print(f"-> {args.sweep}/summary.tsv, {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
