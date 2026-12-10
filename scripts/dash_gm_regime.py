# ruff: noqa: RUF001  (the page text uses typographic minus, times and dashes)
"""Report of the per-encoding training-regime plan (analysis env).

docs/superpowers/plans/2026-12-10-per-encoding-training-regime.md; the runner is
scripts/gm_regime.py. The page shows, per pipeline (AP, PA):
- the lr range test (step 1b);
- inner-validation r and training loss of every step-2 setting, as the mean over the tuning
  folds (seed 0, folds 0-2), against the incumbent and the median null;
- every decision the runner took, with its numbers;
- the state of every unit of work.

Writes results/dashboard/dash_gm_regime.html (inline SVG via hcpet.viz.svg_line_panel).

    uv run python scripts/dash_gm_regime.py
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hcpet import gmregime as rules
from hcpet.viz import SVG_CSS, SVG_HOVER_JS, svg_line_panel

PROJ = Path(__file__).resolve().parents[1]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, PROJ / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rg = _load("gm_regime")
gl = _load("plot_gm_loss")  # figure, values_table, legends, colours
INK, MUTED, NULL, REF = gl.INK, gl.MUTED, gl.NULL, gl.REF
WINDOW = 500
FAMILIES = [  # (label, tag prefix (with {e} and {p}), lr source)
    ("lr 6e-5 from the pretrained model", "rg_2a_{e}_p6e-5"),
    ("high peak from the pretrained model", "rg_2a_{e}_p{phi}"),
    ("lr 2e-5 from pooled R", "rg_2c_{e}_ft2e-5"),
    ("lr 6e-5 from pooled R", "rg_2c_{e}_ft6e-5"),
]


# ----------------------------------------------------------------------------- data
def fold_dir(tag: str, fold: int) -> Path:
    return rg.out_of(tag, rg.TUNE_SEED, fold)


def val_curve(tag: str, fold: int, e: str) -> pl.DataFrame | None:
    f = fold_dir(tag, fold) / "val_curve.json"
    if not f.is_file():
        return None
    c = pl.DataFrame(json.loads(f.read_text()))
    if f"r_own_{e}" not in c.columns:
        return None
    return c.select(
        pl.col("step").cast(pl.Float64),
        pl.col(f"r_own_{e}").alias("r"),
        pl.col(f"r_null_{e}").alias("null"),
    )


def loss_curve(tag: str, fold: int) -> pl.DataFrame | None:
    """Mean training loss per 500 steps: from loss_window (the new trainer) or, for the
    incumbent's older logs, from the per-epoch running means (plot_gm_loss.windowed)."""
    d = fold_dir(tag, fold)
    if not (d / "loss.tsv").is_file():
        return None
    loss = pl.read_csv(d / "loss.tsv", separator="\t")
    if loss.height < 2:
        return None
    if "loss_window" in loss.columns:
        w = loss.with_columns(((pl.col("step") - 1) // WINDOW * WINDOW + WINDOW).alias("win"))
        return (
            w.group_by("win")
            .agg(pl.col("loss_window").mean().alias("loss"), pl.len().alias("n"))
            .filter(pl.col("n") == WINDOW // 100)
            .select(pl.col("win").cast(pl.Float64).alias("step"), "loss")
            .sort("step")
        )
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").is_file() else None
    spe = int(run["settings"]["steps"]) if run else 2000
    w = gl.windowed(loss, spe)
    return w.select(pl.col("step").cast(pl.Float64), "loss")


def fold_mean(frames: list[pl.DataFrame], col: str) -> pl.DataFrame | None:
    """Mean over folds of the i-th point of each curve (the folds validate at the same
    fractions of a pass), at the folds' mean step; only points every fold has."""
    frames = [f for f in frames if f is not None and f.height]
    if not frames:
        return None
    n = min(f.height for f in frames)
    return pl.DataFrame(
        {
            "step": np.mean([f["step"].to_numpy()[:n] for f in frames], axis=0),
            col: np.mean([f[col].to_numpy()[:n] for f in frames], axis=0),
        }
    )


def decision(name: str) -> dict[str, Any] | None:
    f = rg.ROOT / "decisions" / f"{name}.json"
    return json.loads(f.read_text()) if f.is_file() else None


# ----------------------------------------------------------------------------- page parts
def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1e-2 and v != 0 else f"{v:.4f}".rstrip("0").rstrip(".")
    return html.escape(str(v))


def flat_table(d: dict[str, Any], prefix: str = "") -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for k, v in d.items():
        key = f"{prefix} › {k}" if prefix else str(k)
        if isinstance(v, dict):
            rows += flat_table(v, key)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for i, x in enumerate(v):
                rows += flat_table(x, f"{key}[{i}]")
        else:
            rows.append(
                (key, _fmt(v) if not isinstance(v, list) else html.escape(", ".join(map(str, v))))
            )
    return rows


def decisions_html() -> str:
    names = ["step1ab", "step2", "step2final", "step3", "final", "step4"]
    out = []
    for n in names:
        d = decision(n)
        if d is None:
            continue
        rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{v}</td></tr>" for k, v in flat_table(d))
        out.append(
            f"<details{' open' if n == names[-1] or n == 'step2final' else ''}><summary>"
            f"<b>{html.escape(n)}</b></summary><table class='kv'>{rows}</table></details>"
        )
    return "".join(out) or "<p>No decision yet.</p>"


def status_html() -> str:
    units = rg.all_units()
    done = {u["id"] for u in units if rg.is_done(u)}
    rows, counts = [], {"done": 0, "running": 0, "waiting": 0, "failed": 0}
    for u in sorted(units, key=lambda x: (x["step"], x["id"])):
        age = rg.claim_age(u["id"])
        info = ""
        if u["id"] in done:
            st = "done"
            f = rg._p("done", u["id"])
            meta = json.loads(f.read_text()) if f.exists() else {}
            info = (
                f"{meta.get('minutes', '')} min on {meta.get('worker', '')}"
                if "minutes" in meta
                else ""
            )
        elif rg.failed_for_good(u["id"]):
            st = "failed"
        elif age is not None and age < rg.STALE_S:
            st = "running"
            info = json.loads((rg._p("claims", u["id"]) / "owner.json").read_text())["worker"]
        else:
            st = "waiting"
        counts[st] += 1
        rows.append(
            f"<tr><td>{u['step']}</td><td>{html.escape(u['id'])}</td><td>{st}</td><td>{html.escape(str(info))}</td></tr>"
        )
    head = ", ".join(f"{v} {k}" for k, v in counts.items())
    return (
        f"<p>{len(units)} units: {head}.</p><details><summary>Every unit</summary>"
        f"<table class='kv'><tr><th>step</th><th>unit</th><th>state</th><th>where</th></tr>{''.join(rows)}</table></details>"
    )


def range_html(e: str) -> str:
    f = rg.out_of(f"rg_1b_range_{e}", 0, 0) / "lr_range.tsv"
    if not f.is_file():
        return ""
    t = pl.read_csv(f, separator="\t")
    lr, loss = t["lr"].to_numpy(), t["batch_loss"].to_numpy()
    sm = rules.smooth_loss(loss)
    l_star, p_hi = rules.peak_from_range(lr, loss)
    lo, hi = float(np.nanpercentile(sm, 1)), float(np.nanpercentile(sm, 99))
    svg = svg_line_panel(
        [
            {
                "x": t["step"].to_list(),
                "y": loss.tolist(),
                "color": MUTED,
                "width": 1,
                "opacity": 0.5,
                "label": "batch loss",
            },
            {
                "x": t["step"].to_list(),
                "y": sm.tolist(),
                "color": INK,
                "width": 2,
                "label": "smoothed",
            },
        ],
        x_max=float(t["step"].max()),
        y_range=(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)),
        ylabel="training loss",
        xlabel="step (lr rises ×10 every 1,000 steps: 1e-6 → 1e-3)",
        aria=f"lr range test on the {e} runs",
    )
    sub = f"Smoothed loss lowest at lr {l_star:.2g}; the high peak is clip(L*/10) = {p_hi:.2g}. Fold 0, {e} runs."
    return gl.figure(f"{e}: lr range test (step 1b)", sub, svg)


def family_tags(e: str, phi: str | None) -> list[tuple[str, str]]:
    out = []
    for label, pat in FAMILIES:
        if "{phi}" in pat and phi is None:
            continue
        out.append((label, pat.format(e=e, phi=phi)))
    return out


def pipeline_html(e: str) -> str:
    d1 = decision("step1ab")
    phi = rg.p_label(d1["range"][e]["P_hi"]) if d1 else None
    inc_tag = f"{e}only_mcsdc"
    inc_val = fold_mean([val_curve(inc_tag, k, e) for k in rg.TUNE_FOLDS], "r")
    inc_loss = fold_mean([loss_curve(inc_tag, k) for k in rg.TUNE_FOLDS], "loss")
    nulls = [c["null"][0] for k in rg.TUNE_FOLDS if (c := val_curve(inc_tag, k, e)) is not None]
    null = float(np.mean(nulls)) if nulls else None
    panels = []
    for label, stem in family_tags(e, phi):
        stable = fold_mean([val_curve(f"{stem}_s", k, e) for k in rg.TUNE_FOLDS], "r")
        if stable is None:
            continue
        branches = sorted(
            {p.name.removeprefix(f"A_all_R_{stem}_c") for p in rg.OUT.glob(f"A_all_R_{stem}_c*")}
        )
        vs = [
            {
                "x": stable["step"].to_list(),
                "y": stable["r"].to_list(),
                "color": INK,
                "width": 1.5,
                "label": "stable lr",
            }
        ]
        ls = []
        st_loss = fold_mean([loss_curve(f"{stem}_s", k) for k in rg.TUNE_FOLDS], "loss")
        if st_loss is not None:
            ls.append(
                {
                    "x": st_loss["step"].to_list(),
                    "y": st_loss["loss"].to_list(),
                    "color": INK,
                    "width": 1.5,
                    "label": "stable lr",
                }
            )
        tab = {"stable": (stable["step"].to_list(), stable["r"].to_list())}
        for b in branches:
            bv = fold_mean([val_curve(f"{stem}_c{b}", k, e) for k in rg.TUNE_FOLDS], "r")
            if bv is not None:
                vs.append(
                    {
                        "x": bv["step"].to_list(),
                        "y": bv["r"].to_list(),
                        "color": INK,
                        "width": 2.5,
                        "label": f"cooldown at {b}",
                        "end": f"{b} {bv['r'][-1]:.3f}",
                    }
                )
                tab[f"cooldown {b}"] = (bv["step"].to_list(), bv["r"].to_list())
            bl = fold_mean([loss_curve(f"{stem}_c{b}", k) for k in rg.TUNE_FOLDS], "loss")
            if bl is not None:
                ls.append(
                    {
                        "x": bl["step"].to_list(),
                        "y": bl["loss"].to_list(),
                        "color": INK,
                        "width": 2.5,
                        "label": f"cooldown at {b}",
                    }
                )
        if inc_val is not None:
            vs.append(
                {
                    "x": inc_val["step"].to_list(),
                    "y": inc_val["r"].to_list(),
                    "color": MUTED,
                    **REF,
                    "label": "incumbent",
                    "end": "incumbent",
                }
            )
            tab["incumbent"] = (inc_val["step"].to_list(), inc_val["r"].to_list())
        if inc_loss is not None:
            ls.append(
                {
                    "x": inc_loss["step"].to_list(),
                    "y": inc_loss["loss"].to_list(),
                    "color": MUTED,
                    **REF,
                    "label": "incumbent",
                }
            )
        x_max = max(max(s["x"]) for s in vs + ls)
        x_max = float(np.ceil(x_max / 5000) * 5000)
        v_rng = gl._range([s["y"] for s in vs] + [[null if null is not None else np.nan]])
        vsvg = svg_line_panel(
            vs,
            x_max=x_max,
            y_range=v_rng,
            ylabel=f"inner-validation r ({e} runs)",
            hlines=[(null, f"median null {null:.2f}", NULL)] if null is not None else None,
            aria=f"{e}: inner-validation r of {label}",
        )
        panels.append(
            gl.figure(
                f"{e}: {label}",
                "Mean over the tuning folds (seed 0, folds 0–2)",
                vsvg,
                gl.values_table(tab, every=5000),
            )
        )
        if ls:
            lsvg = svg_line_panel(
                ls,
                x_max=x_max,
                y_range=gl._range([s["y"] for s in ls]),
                ylabel=f"training loss ({e} runs)",
                aria=f"{e}: training loss of {label}",
            )
            panels.append(
                gl.figure(
                    f"{e}: {label}, training loss",
                    "Mean per 500 steps, mean over the tuning folds",
                    lsvg,
                )
            )
    if not panels:
        return ""
    keys = gl.legends(
        (
            "Lines",
            [
                {"label": "stable (constant) lr", "color": INK, "width": 1.5},
                {
                    "label": "cooldown branch (labelled with where it starts)",
                    "color": INK,
                    "width": 2.5,
                },
                {"label": "incumbent (stage 2d recipe)", "color": MUTED, **REF},
                {"label": "median null", "color": NULL, "width": 1.2},
            ],
        ),
    )
    return keys + f'<div class="vz-row">{"".join(panels)}</div>'


def page() -> str:
    css = (
        SVG_CSS
        + "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1180px;margin:24px auto;"
        "padding:0 16px;color:var(--viz-ink);background:var(--viz-surface);color-scheme:light dark}"
        "h1{font-size:22px}h2{font-size:18px;margin-top:28px}p{line-height:1.5;max-width:860px}"
        "table.kv{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}"
        "table.kv th,table.kv td{padding:2px 10px;border-bottom:1px solid var(--viz-grid);text-align:left}"
        "table.kv th{font-weight:500;color:var(--viz-ink2)}details{margin:6px 0}"
    )
    parts = [
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Group-median training regime</title>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{css}</style></head><body>",
        "<h1>Per-encoding training regime (AP and PA as two pipelines)</h1>",
        f"<p>Built {time.strftime('%Y-%m-%d %H:%M')}. Plan: docs/superpowers/plans/2026-12-10-per-encoding-training-regime.md. "
        "Every choice uses the inner-validation subjects of the tuning folds only; the outer test chooses nothing. "
        "A setting is adopted only if its mean per-subject gain is above both 2 seed SE and +0.005 and more than half "
        "the subjects improve.</p>",
        "<h2>Decisions</h2>",
        decisions_html(),
    ]
    for e in rg.ENCS:
        parts += [f"<h2>{e} pipeline</h2>", range_html(e), pipeline_html(e)]
    parts += [
        "<h2>Units of work</h2>",
        status_html(),
        f"<script>{SVG_HOVER_JS}</script></body></html>",
    ]
    return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_regime.html"))
    args = ap.parse_args(argv)
    import os

    os.chdir(PROJ)
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(page())
    print(f"wrote {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
