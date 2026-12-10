"""Training-loss and inner-validation curves of every group-median fit (analysis env).

The trainer logs, every 100 steps, Keras' running mean of the training loss since the start
of the epoch (loss.tsv: step, lr, loss_epoch_mean, s_per_step). This script turns that into
the mean loss of each 500-step window, (k2*m2 - k1*m1) / (k2 - k1) within an epoch, so the
curve shows the loss at that point in training and not an average since the epoch began.
The loss is deepMReye's training loss on the runs each fit trains on (augmented, group-median
labels); arms trained on different runs (PA-only) are not comparable in level.

Writes results/dashboard/dash_gm_loss.html (inline SVG drawn by hcpet.viz.svg_line_panel,
light/dark aware, with a hover readout and a values table per panel) and
data/generated/gm_cv/scores/loss_curves.tsv. ``sections()`` returns the figure HTML for the
report page.

    uv run python scripts/plot_gm_loss.py
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.viz import SVG_CSS, SVG_HOVER_JS, html_legend, svg_line_panel

ROOT = Path("data/generated/stageB_gm")
SCORES = Path("data/generated/gm_cv/scores")
WINDOW = 500
NAMES = {
    "A_all_R_lr6e-5": "a3 R, lr 6e-5 (2a winner)",
    "A_all_R": "a2 R, lr 2e-5",
    "A_all_R_noflip": "a4 R, no y flip",
    "A_all_A_inner_flip": "a1 stage-1 A + flip",
    "A_all_A_inner": "a0 stage-1 A",
    "A_all_R_PAonly": "d1 PA runs only",
    "A_all_R_PAft": "d2 a3 + 6k steps on PA runs",
    "A_all_R_ALLft": "d3 a3 + 6k steps on all runs",
}
# stage 2d repeated on the realigned + topup boxes (stageB_gm_pipeline.sh stage2d_mcsdc)
NAMES_MCSDC = {
    "A_all_R_lr6e-5_mcsdc": "2b R, lr 6e-5, new boxes",
    "A_all_R_PAonly_mcsdc": "d1 PA runs only",
    "A_all_R_PAft_mcsdc": "d2 2b + 6k steps on PA runs",
    "A_all_R_ALLft_mcsdc": "d3 2b + 6k steps on all runs",
    "A_all_R_APonly_mcsdc": "d4 AP runs only",
}
# fine-tunes start from their parent's best checkpoint and are drawn from that step on
FINETUNES = {
    "A_all_R_PAft": "A_all_R_lr6e-5",
    "A_all_R_ALLft": "A_all_R_lr6e-5",
    "A_all_R_PAft_mcsdc": "A_all_R_lr6e-5_mcsdc",
    "A_all_R_ALLft_mcsdc": "A_all_R_lr6e-5_mcsdc",
}


def best_step(model: str, seed: int, fold: int) -> int:
    run = json.loads((ROOT / model / f"seed{seed}" / f"fold{fold}" / "run.json").read_text())
    return int(run.get("best_step") or 0)


def windowed(loss: pl.DataFrame, epoch_steps: int, window: int = WINDOW) -> pl.DataFrame:
    """Mean training loss per ``window`` steps from the per-epoch running means."""
    m = dict(zip(loss["step"].to_list(), loss["loss_epoch_mean"].to_list(), strict=True))
    lr = dict(zip(loss["step"].to_list(), loss["lr"].to_list(), strict=True))
    rows = []
    for end in range(window, max(m) + 1, window):
        start = end - window
        e0 = (end - 1) // epoch_steps * epoch_steps  # first step of the epoch holding ``end``
        if start < e0 or end not in m:  # the window crosses an epoch boundary
            continue
        k1, k2 = start - e0, end - e0
        if k1 and start not in m:
            continue
        tot = k2 * m[end] - (k1 * m[start] if k1 else 0.0)
        rows.append({"step": end, "loss": tot / (k2 - k1), "lr": lr[end]})
    return pl.DataFrame(rows, schema={"step": pl.Int64, "loss": pl.Float64, "lr": pl.Float64})


def load_fit(model: str, seed: int, fold: int) -> dict | None:
    d = ROOT / model / f"seed{seed}" / f"fold{fold}"
    if not (d / "loss.tsv").is_file() or not (d / "run.json").is_file():
        return None
    run = json.loads((d / "run.json").read_text())
    loss = pl.read_csv(d / "loss.tsv", separator="\t")
    if loss.height < 5:
        return None
    w = windowed(loss, int(run["settings"]["steps"]))
    curve = (
        pl.DataFrame(json.loads((d / "val_curve.json").read_text()))
        if (d / "val_curve.json").is_file()
        else None
    )
    offset = best_step(FINETUNES[model], seed, fold) if model in FINETUNES else 0
    return {
        "model": model,
        "seed": seed,
        "fold": fold,
        "offset": offset,
        "loss": w.with_columns(pl.col("step") + offset),
        "val": curve.with_columns(pl.col("step") + offset) if curve is not None else None,
        "best_step": (run.get("best_step") or 0) + offset,
        "s_per_step": float(loss["s_per_step"].median()),
        "train_encoding": run["settings"].get("train_encoding"),
    }


# ------------------------------------------------------------------ page building
INK, MUTED = "var(--viz-ink)", "var(--viz-muted)"
AP, PA, NULL = "var(--viz-ap)", "var(--viz-pa)", "var(--viz-null)"
REF = {"width": 1.5, "dash": True, "opacity": 0.85}  # a reference model's lines


def _xy(df: pl.DataFrame, col: str) -> tuple[list[float], list[float]]:
    return df["step"].to_list(), df[col].to_list()


def _range(arrays: list, pad: float = 0.05) -> tuple[float, float]:
    v = np.concatenate([np.asarray(a, dtype=np.float64) for a in arrays])
    v = v[np.isfinite(v)]
    p = float(np.ptp(v)) * pad or 0.01
    return float(v.min()) - p, float(v.max()) + p


def _x_max(frames: list[pl.DataFrame]) -> int:
    return int(np.ceil(max(int(d["step"].max()) for d in frames) / 2000) * 2000)


def _median_curve(frames: list[pl.DataFrame], col: str) -> pl.DataFrame:
    """The median over fits at each step that every fit has."""
    d = pl.concat([f.select("step", col) for f in frames])
    return (
        d.group_by("step")
        .agg(pl.col(col).median(), pl.len().alias("n"))
        .filter(pl.col("n") == len(frames))
        .sort("step")
    )


def values_table(cols: dict[str, tuple[list, list]], every: int = 2000) -> str:
    """A collapsed table of each plotted series at every ``every`` steps (the table view)."""
    steps = sorted({int(x) for xs, _ in cols.values() for x in xs if int(x) % every == 0})
    lookup = {k: dict(zip((int(x) for x in xs), ys, strict=True)) for k, (xs, ys) in cols.items()}
    head = "<tr><th>step</th>" + "".join(f"<th>{html.escape(k)}</th>" for k in cols) + "</tr>"
    body = "".join(
        f"<tr><td>{st:,}</td>"
        + "".join(
            f"<td>{v:.3f}</td>" if v is not None and np.isfinite(v) else "<td></td>"
            for v in (lookup[k].get(st) for k in cols)
        )
        + "</tr>"
        for st in steps
    )
    return (
        f"<details><summary>Values (every {every // 1000}k steps)</summary>"
        f"<table>{head}{body}</table></details>"
    )


def figure(title: str, sub: str, svg: str, table: str = "") -> str:
    return (
        f'<figure class="vz-fig"><h4>{html.escape(title)}</h4>'
        + (f'<p class="vz-sub">{html.escape(sub)}</p>' if sub else "")
        + f'<div class="vz-scroll">{svg}</div>'
        + table
        + "</figure>"
    )


def legends(*groups: tuple[str, list[dict]]) -> str:
    return (
        '<div class="vz-legends">'
        + "".join(f"<div><b>{html.escape(t)}</b>{html_legend(items)}</div>" for t, items in groups)
        + "</div>"
    )


def arm_block(
    by: dict, ref_model: str, ref_short: str, names: dict[str, str], head: str, text: str
) -> tuple[str, str, str] | None:
    """One row per arm of ``names`` (fold 0, seed 0): its training loss and its inner-
    validation r on AP and PA runs, each against ``ref_model`` (dashed in the r panels)."""
    ref = by.get((ref_model, 0, 0))
    arms = [m for m in names if (m, 0, 0) in by and m != ref_model]
    if ref is None or not arms:
        return None
    fits = [ref, *(by[(m, 0, 0)] for m in arms)]
    x_max = _x_max([f["loss"] for f in fits])
    loss_rng = _range([f["loss"]["loss"] for f in fits])
    vals = [f["val"] for f in fits if f["val"] is not None]
    null = float(ref["val"]["r_null"][0]) if ref["val"] is not None else None
    val_rng = _range([v[f"r_own_{e}"] for v in vals for e in ("AP", "PA")] + [[null or np.nan]])
    rows = []
    for m in arms:
        f, short = by[(m, 0, 0)], names[m].split()[0]
        enc = f["train_encoding"]
        sub = f"Loss on the {enc} runs it trains on" if enc else "Trains on all runs"
        if m in FINETUNES:
            sub += f"; starts from {ref_short}'s best checkpoint (step {f['offset'] // 1000}k)"
        loss_svg = svg_line_panel(
            [
                {
                    **dict(zip(("x", "y"), _xy(ref["loss"], "loss"), strict=True)),
                    "color": MUTED,
                    "width": 1.5,
                    "label": f"{ref_short} (reference)",
                    "end": ref_short,
                },
                {
                    **dict(zip(("x", "y"), _xy(f["loss"], "loss"), strict=True)),
                    "color": INK,
                    "width": 2,
                    "label": short,
                    "end": short,
                },
            ],
            x_max=x_max,
            y_range=loss_rng,
            ylabel="training loss",
            aria=f"Training loss of {names[m]} against {ref_short}",
        )
        panels = [
            figure(
                f"{names[m]}: training loss",
                sub,
                loss_svg,
                values_table({short: _xy(f["loss"], "loss"), ref_short: _xy(ref["loss"], "loss")}),
            )
        ]
        if f["val"] is not None and ref["val"] is not None:
            last = f["val"].row(-1, named=True)
            series = [
                {
                    **dict(zip(("x", "y"), _xy(ref["val"], f"r_own_{e}"), strict=True)),
                    **REF,
                    "color": col,
                    "label": f"{ref_short}, {e}",
                }
                for e, col in (("AP", AP), ("PA", PA))
            ] + [
                {
                    **dict(zip(("x", "y"), _xy(f["val"], f"r_own_{e}"), strict=True)),
                    "color": col,
                    "width": 2,
                    "label": f"{short}, {e}",
                    "end": f"{e} {last[f'r_own_{e}']:.2f}",
                }
                for e, col in (("AP", AP), ("PA", PA))
            ]
            val_svg = svg_line_panel(
                series,
                x_max=x_max,
                y_range=val_rng,
                ylabel="inner-validation r",
                hlines=[(null, f"median null {null:.2f}", NULL)] if null else None,
                aria=f"Inner-validation r of {names[m]} on AP and PA runs, against {ref_short}",
            )
            panels.append(
                figure(
                    f"{names[m]}: inner-validation r",
                    "r with own gaze, AP and PA runs separately",
                    val_svg,
                    values_table(
                        {f"{short} {e}": _xy(f["val"], f"r_own_{e}") for e in ("AP", "PA")}
                        | {f"{ref_short} {e}": _xy(ref["val"], f"r_own_{e}") for e in ("AP", "PA")}
                    ),
                )
            )
        rows.append(f'<div class="vz-row">{"".join(panels)}</div>')
    keys = legends(
        (
            "Loss panels",
            [
                {"label": "the arm named above the panel", "color": INK},
                {"label": f"{names[ref_model]} (reference)", "color": MUTED, "width": 1.5},
            ],
        ),
        (
            "Validation panels",
            [
                {"label": "the arm, AP runs", "color": AP},
                {"label": "the arm, PA runs", "color": PA},
                {"label": f"{ref_short}, AP runs", "color": AP, **REF},
                {"label": f"{ref_short}, PA runs", "color": PA, **REF},
                {"label": "median null (all runs)", "color": NULL, "width": 1.2},
            ],
        ),
    )
    return head, text, keys + "".join(rows)


def spread_block(
    groups: list[tuple[str, list[dict], str]], head: str, text: str, by_encoding: bool
) -> tuple[str, str, str]:
    """Training loss and inner-validation r of several fits per group: the median over a
    group's fits thick, and (for one group) each fit thin. ``groups``: (name, fits, colour);
    the first group is the one under evaluation. With ``by_encoding`` the r panel shows each
    group's median on AP and PA runs (solid: first group, dashed: the others) instead of all
    runs."""
    thin = len(groups) == 1  # with several groups the thin lines of each blur together
    all_fits = [f for _, fs, _ in groups for f in fs]
    x_max = _x_max([f["loss"] for f in all_fits])
    loss_series, val_series, loss_tab, val_tab = [], [], {}, {}
    for gi, (name, fs, col) in enumerate(groups):
        loss_series += [
            {
                **dict(zip(("x", "y"), _xy(f["loss"], "loss"), strict=True)),
                "color": col,
                "width": 1,
                "opacity": 0.3,
            }
            for f in (fs if thin else [])
        ]
        med = _median_curve([f["loss"] for f in fs], "loss")
        loss_series.append(
            {
                **dict(zip(("x", "y"), _xy(med, "loss"), strict=True)),
                "color": col,
                "width": 2.4,
                "label": f"{name}, median of {len(fs)}",
                "end": name.split(",")[0].split()[0],
            }
        )
        loss_tab[f"{name}, median"] = _xy(med, "loss")
        vals = [f["val"] for f in fs if f["val"] is not None]
        if not vals:
            continue
        if by_encoding:
            for e, ec in (("AP", AP), ("PA", PA)):
                m = _median_curve(vals, f"r_own_{e}")
                val_series.append(
                    {
                        **dict(zip(("x", "y"), _xy(m, f"r_own_{e}"), strict=True)),
                        "color": ec,
                        **(
                            {"width": 2, "end": f"{e} {m[f'r_own_{e}'][-1]:.2f}"}
                            if gi == 0
                            else REF
                        ),
                        "label": f"{name}, {e}, median",
                    }
                )
                val_tab[f"{name} {e}"] = _xy(m, f"r_own_{e}")
        else:
            val_series += [
                {
                    **dict(zip(("x", "y"), _xy(v, "r_own"), strict=True)),
                    "color": col,
                    "width": 1,
                    "opacity": 0.3,
                }
                for v in vals
            ]
            m = _median_curve(vals, "r_own")
            val_series.append(
                {
                    **dict(zip(("x", "y"), _xy(m, "r_own"), strict=True)),
                    "color": col,
                    "width": 2.4,
                    "label": f"{name}, median of {len(vals)}",
                    "end": f"{m['r_own'][-1]:.2f}",
                }
            )
            val_tab[f"{name}, median"] = _xy(m, "r_own")
    loss_svg = svg_line_panel(
        loss_series,
        x_max=x_max,
        y_range=_range([s["y"] for s in loss_series]),
        ylabel="training loss",
        aria="Training loss of each fit, with the median over fits",
    )
    panels = [figure("Training loss", "per 500 steps", loss_svg, values_table(loss_tab))]
    if val_series:
        val_svg = svg_line_panel(
            val_series,
            x_max=x_max,
            y_range=_range([s["y"] for s in val_series]),
            ylabel="inner-validation r",
            aria="Inner-validation r of each fit, with the median over fits",
        )
        sub = (
            "r with own gaze, AP and PA runs, median over fits"
            if by_encoding
            else ("r with own gaze, all runs; each fit has its own inner split")
        )
        panels.append(figure("Inner-validation r", sub, val_svg, values_table(val_tab)))
    loss_keys = []
    for name, fs, col in groups:
        loss_keys += [
            {"label": f"{name}: median of {len(fs)} fits", "color": col, "width": 2.4},
        ]
        if thin:
            loss_keys.append({"label": "each fit", "color": col, "width": 1, "opacity": 0.4})
    if by_encoding:
        g0 = groups[0][0]
        val_keys = [
            {"label": f"{g0}, AP runs", "color": AP},
            {"label": f"{g0}, PA runs", "color": PA},
        ] + [
            item
            for name, _, _ in groups[1:]
            for item in (
                {"label": f"{name}, AP runs", "color": AP, **REF},
                {"label": f"{name}, PA runs", "color": PA, **REF},
            )
        ]
        keys = legends(("Loss panel", loss_keys), ("Validation panel", val_keys))
    else:
        keys = legends(("Both panels", loss_keys))
    return head, text, keys + f'<div class="vz-row">{"".join(panels)}</div>'


def lomo_block(lomo: list[dict], ref: dict) -> tuple[str, str, str]:
    """Small multiples: each leave-one-movie-out fit's training loss against the in-movie fit."""
    enc = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
    fits = sorted(lomo, key=lambda f: f["model"])
    x_max = _x_max([f["loss"] for f in [ref, *fits]])
    rng = _range([f["loss"]["loss"] for f in [ref, *fits]])
    panels = []
    for f in fits:
        mv = f["model"].rsplit("_", 1)[1]
        svg = svg_line_panel(
            [
                {
                    **dict(zip(("x", "y"), _xy(ref["loss"], "loss"), strict=True)),
                    "color": MUTED,
                    "width": 1.5,
                    "label": "in-movie (a3)",
                    "end": "a3",
                },
                {
                    **dict(zip(("x", "y"), _xy(f["loss"], "loss"), strict=True)),
                    "color": INK,
                    "width": 2,
                    "label": f"without {mv}",
                    "end": "lomo",
                },
            ],
            x_max=x_max,
            y_range=rng,
            ylabel="training loss",
            aria=f"Training loss without {mv} against the in-movie fit",
        )
        panels.append(
            figure(
                f"Without {mv} ({enc[mv]})",
                "trains on the other three movies",
                svg,
                values_table(
                    {f"without {mv}": _xy(f["loss"], "loss"), "a3": _xy(ref["loss"], "loss")}
                ),
            )
        )
    keys = legends(
        (
            "All four panels",
            [
                {"label": "the fit that never saw the movie named above the panel", "color": INK},
                {"label": "a3: the in-movie fit (all four movies)", "color": MUTED, "width": 1.5},
            ],
        )
    )
    return (
        "Stage 2c: leave one movie out (fold 0)",
        "Each panel is one fit trained on three movies (black) against the fit that saw all four "
        "(grey), on a shared scale.",
        keys + f'<div class="vz-row">{"".join(panels)}</div>',
    )


def sections(fits: list[dict]) -> list[tuple[str, str, str]]:
    """(heading, explanation, figure HTML) for the dashboard and the report. Pages that
    show them include hcpet.viz.SVG_CSS and SVG_HOVER_JS."""
    by = {(f["model"], f["seed"], f["fold"]): f for f in fits}
    out: list[tuple[str, str, str]] = []
    block = arm_block(
        by,
        "A_all_R_lr6e-5",
        "a3",
        NAMES,
        "Fold 0, inner split: stage 2a and 2d arms against a3",
        "One row per arm. Left: its training loss per 500 steps (black) against a3, the 2a "
        "winner (grey); arms trained on one encoding report the loss on those runs, so their "
        "level is not comparable. d2 and d3 start from a3's best checkpoint at step 18k and are "
        "drawn from there. Right: the same fit's inner-validation r on AP and PA runs (solid) "
        "against a3's (dashed).",
    )
    if block is not None:
        out.append(block)
    mc_ref = by.get(("A_all_R_lr6e-5_mcsdc", 0, 0))
    block = arm_block(
        by,
        "A_all_R_lr6e-5_mcsdc",
        "2b",
        NAMES_MCSDC,
        "Fold 0, inner split, realigned + topup boxes: stage 2d arms against 2b's fold-0 model",
        "The per-encoding check repeated on the new boxes, with an AP-only arm (d4). Left: the "
        "arm's training loss (black) against 2b's fold-0 fit on the new boxes (grey). d2 and d3 "
        f"start from its best checkpoint at step {(mc_ref['best_step'] if mc_ref else 0) // 1000}k "
        "and are drawn from there. Right: inner-validation r on AP and PA runs, the arm (solid) "
        "against 2b (dashed).",
    )
    if block is not None:
        out.append(block)
    cv = [f for f in fits if f["model"] == "A_all_R_lr6e-5"]
    if cv:
        seeds = sorted({f["seed"] for f in cv})
        out.append(
            spread_block(
                [(f"R, lr 6e-5, raw boxes ({len(seeds)} seeds)", cv, INK)],
                "Stage 2b: R at lr 6e-5 on every fold",
                f"{len(cv)} fits, one per fold and seed (seeds {', '.join(map(str, seeds))}), "
                "each with its own inner split: each fit thin, the median over fits thick.",
                by_encoding=False,
            )
        )
    mc = [f for f in fits if f["model"] == "A_all_R_lr6e-5_mcsdc"]
    if mc:
        seeds = {f["seed"] for f in mc}
        raw = [f for f in fits if f["model"] == "A_all_R_lr6e-5" and f["seed"] in seeds]
        out.append(
            spread_block(
                [("realigned + topup", mc, INK), ("raw-EPI boxes", raw, MUTED)],
                "Stage 2b on the realigned + topup-corrected boxes vs the raw-EPI boxes",
                "The same recipe (R, lr 6e-5) and the same folds; only the boxes differ "
                "(docs/preproc7t.md). Left: the median over folds of the training loss, new "
                "boxes black and raw boxes grey. Right: the median over folds of the inner-validation r on AP and "
                "PA runs, new boxes solid and raw boxes dashed. The inner splits follow each box "
                "set's placement gate, so their subjects can differ slightly.",
                by_encoding=True,
            )
        )
    lomo = [f for f in fits if "_lomo_" in f["model"]]
    ref = by.get(("A_all_R_lr6e-5", 0, 0))
    if lomo and ref is not None:
        out.append(lomo_block(lomo, ref))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_loss.html"))
    args = ap.parse_args(argv)
    fits = []
    for d in sorted(ROOT.glob("*/seed*/fold*")):
        model = d.parent.parent.name
        if "smoke" in model or model.startswith("pretrained") or model == "A_all_A":
            continue
        f = load_fit(model, int(d.parent.name[4:]), int(d.name[4:]))
        if f is not None:
            fits.append(f)
    if not fits:
        raise SystemExit(f"no loss.tsv under {ROOT}")
    tab = pl.concat(
        [
            f["loss"].with_columns(
                model=pl.lit(f["model"]), seed=pl.lit(f["seed"]), fold=pl.lit(f["fold"])
            )
            for f in fits
        ]
    )
    SCORES.mkdir(parents=True, exist_ok=True)
    tab.write_csv(SCORES / "loss_curves.tsv", separator="\t")
    summary = pl.DataFrame(
        [
            {
                "fit": f"{f['model']} s{f['seed']} f{f['fold']}",
                "trains on": f["train_encoding"] or "all",
                "loss, first 500": float(f["loss"]["loss"][0]),
                "loss, last 2k": float(
                    f["loss"].filter(pl.col("step") > pl.col("step").max() - 2000)["loss"].mean()
                ),
                "best step": f["best_step"],
                "s/step": f["s_per_step"],
            }
            for f in fits
        ]
    )
    css = (
        ":root{color-scheme:light dark}"
        "body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;max-width:1180px;"
        "margin:2em auto;padding:0 1em;color:var(--viz-ink);background:var(--viz-surface)}"
        "h2{margin:2.2em 0 .3em}p{max-width:80ch;line-height:1.5}"
        "table.sum{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}"
        "table.sum td,table.sum th{border-bottom:1px solid var(--viz-grid);padding:4px 8px;"
        "text-align:right}table.sum td:first-child,table.sum th:first-child{text-align:left}"
    )
    parts = [
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Group-median training loss</title><style>{SVG_CSS}{css}</style></head><body>",
        "<h1>Training-loss and validation curves of the group-median fits</h1>",
        f"<p>{html.escape((__doc__ or '').split(chr(10) + chr(10))[1])}</p>",
        "<p>Colours keep one meaning on every panel: black, the fit under evaluation; grey, the "
        "reference fit; blue and orange, AP and PA runs; aqua, the median-as-prediction null. "
        "Dashed lines are the reference. Hover or focus a panel for the values at a step; each "
        "panel's values are also in the table beneath it.</p>",
    ]
    for head, text, body in sections(fits):
        parts.append(f"<h2>{html.escape(head)}</h2><p>{html.escape(text)}</p>{body}")
    rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{v:.3f}</td>" if isinstance(v, float) else f"<td>{html.escape(str(v))}</td>"
            for v in r
        )
        + "</tr>"
        for r in summary.iter_rows()
    )
    parts.append(
        "<h2>Table</h2><table class='sum'><thead><tr>"
        + "".join(f"<th>{html.escape(c)}</th>" for c in summary.columns)
        + f"</tr></thead><tbody>{rows}</tbody></table>"
        f"<script>{SVG_HOVER_JS}</script></body></html>"
    )
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("".join(parts))
    print(f"{len(fits)} fits -> {args.html}, {SCORES / 'loss_curves.tsv'}")
    with pl.Config(tbl_rows=40, tbl_width_chars=200, float_precision=3):
        print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
