"""Stage 2a: inner-validation learning curves and the regime decision table (analysis env).

Reads every data/generated/stageB_gm/<model>/seed<s>/fold<k>/ that has a val_curve.json
(written by scripts/stageB_gm_train.py with --inner) and writes
data/generated/gm_cv/scores/stage2a_seed<s>_fold<k>.tsv and
results/dashboard/dash_gm_stage2a.html. Only INNER-validation subjects are scored here:
the outer test runs play no part in choosing the regime
(docs/superpowers/plans/2026-12-06-gm-training-regime.md §4-§5).

    uv run python scripts/summarize_gm_val.py --seed 0 --fold 0
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

plt.switch_backend("Agg")

ROOT = Path("data/generated/stageB_gm")
SCORES = Path("data/generated/gm_cv/scores")
NAMES = {
    "A_all_R": "R: regime (flip, 2e-5, cosine, 20k, EMA)",
    "A_all_R_lr6e-5": "R at lr 6e-5",
    "A_all_R_noflip": "R without the y flip",
    "A_all_A_inner_flip": "A (5k x 2e-6) + y flip",
    "A_all_A_inner": "A (5k x 2e-6), stage-1 schedule",
    "A_all_R_PAonly": "2d: R at lr 6e-5, PA runs only",
    "A_all_R_PAft": "2d: a3 + 6k steps on PA runs (lr 2e-5)",
    "A_all_R_ALLft": "2d: a3 + 6k steps on all runs (control)",
}


def fig_html(fig: plt.Figure) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img style="max-width:100%" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"/>'


def table_html(df: pl.DataFrame) -> str:
    def fmt(v: object) -> str:
        if isinstance(v, float):
            return "" if not np.isfinite(v) else f"{v:.3f}"
        return html.escape(str(v))

    head = "".join(f"<th>{html.escape(c)}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in r) + "</tr>" for r in df.iter_rows()
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", default="0")
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_stage2a.html"))
    args = ap.parse_args(argv)
    runs = {}
    for d in sorted(ROOT.glob(f"*/seed{args.seed}/fold{args.fold}")):
        if (d / "val_curve.json").is_file() and (d / "run.json").is_file():
            model = d.parent.parent.name
            if "smoke" in model or "lomo" in model:  # 2c's inner splits drop a movie
                continue
            runs[model] = {
                "curve": pl.DataFrame(json.loads((d / "val_curve.json").read_text())),
                "run": json.loads((d / "run.json").read_text()),
                "loss": pl.read_csv(d / "loss.tsv", separator="\t")
                if (d / "loss.tsv").is_file()
                else None,
            }
    if not runs:
        raise SystemExit(f"no inner-validation runs under {ROOT}/*/seed{args.seed}/fold{args.fold}")

    rows = []
    for model, r in runs.items():
        c = r["curve"]
        best = c.filter(pl.col("step") == r["run"]["best_step"]).row(0, named=True)
        init = c.filter(pl.col("step") == 0).row(0, named=True)
        last = c.sort("step").row(-1, named=True)
        cal = r["run"].get("calibration") or {"slope": [np.nan, np.nan]}
        rows.append(
            {
                "model": model,
                "config": NAMES.get(model, model),
                "steps": int(r["run"]["total_steps"]),
                "best_step": int(r["run"]["best_step"]),
                "r_init": init["r_own"],
                "r_best": best["r_own"],
                "r_best_AP": best["r_own_AP"],
                "r_best_PA": best["r_own_PA"],
                "r_last": last["r_own"],
                "r_null": best["r_null"],
                "gain_best": best["gain"],
                "gain_best_AP": best["gain_AP"],
                "gain_best_PA": best["gain_PA"],
                "amp_x": best["amp_x"],
                "amp_y": best["amp_y"],
                "cal_slope_x": cal["slope"][0],
                "cal_slope_y": cal["slope"][1],
                "n_val_subjects": int(best["n_subjects"]),
                "fit_min": r["run"]["fit_s"] / 60,
            }
        )
    tab = pl.DataFrame(rows).sort("r_best", descending=True)
    SCORES.mkdir(parents=True, exist_ok=True)
    tab.write_csv(SCORES / f"stage2a_seed{args.seed}_fold{args.fold}.tsv", separator="\t")
    with pl.Config(tbl_cols=30, tbl_width_chars=250, float_precision=3):
        print(tab.drop("config"))

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4), constrained_layout=True)
    for i, (model, r) in enumerate(runs.items()):
        c = r["curve"].sort("step")
        for ax, col in zip(axs, ("r_own", "r_own_AP", "r_own_PA"), strict=True):
            ax.plot(c["step"], c[col], "o-", ms=3, color=f"C{i}", label=NAMES.get(model, model))
            ax.axhline(c[col.replace("own", "null")][0], color="0.4", ls="--", lw=0.8)
    for ax, t in zip(axs, ("all", "AP", "PA"), strict=True):
        ax.set_title(f"inner validation, {t} (dashed: inner median null)")
        ax.set_xlabel("training step")
        ax.set_ylabel("median per-subject r vs own gaze")
    axs[0].legend(frameon=False, fontsize=8)
    curves = fig_html(fig)

    fig, axs = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
    for i, (model, r) in enumerate(runs.items()):
        c = r["curve"].sort("step")
        axs[0].plot(c["step"], c["amp_x"], "o-", ms=3, color=f"C{i}", label=NAMES.get(model, model))
        axs[1].plot(c["step"], c["amp_y"], "o-", ms=3, color=f"C{i}")
        if r["loss"] is not None and r["loss"].height:
            axs[2].plot(r["loss"]["step"], r["loss"]["loss_epoch_mean"], color=f"C{i}", lw=1)
    axs[0].set_title("amplitude x: SD(pred) / SD(inner median)")
    axs[1].set_title("amplitude y")
    axs[2].set_title("training loss (running mean within each epoch)")
    for ax in axs:
        ax.set_xlabel("training step")
    axs[0].legend(frameon=False, fontsize=8)
    amps = fig_html(fig)

    css = (
        "body{font-family:system-ui,sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;color:#222}"
        "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}"
        "th{background:#f3f3f3}td:first-child,td:nth-child(2){text-align:left}"
    )
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>Group-median CV stage 2a</title><style>{css}</style></head><body>"
        f"<h1>Stage 2a: training regime on fold {args.fold}'s inner split (seed {args.seed})</h1>"
        "<p>Each model trains on the fold's inner-training subjects, labelled with the GOOD median without the outer test "
        "and the inner-validation subjects, and is scored after every epoch on the inner-validation subjects' GOOD runs "
        "against their own gaze (content TRs, Fisher-z per subject, median over subjects). The best epoch is kept. "
        "The outer test subjects are not used here.</p>"
        + table_html(tab)
        + "<h2>Learning curves</h2>"
        + curves
        + amps
        + "</body></html>"
    )
    print(f"wrote {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
