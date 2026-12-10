"""Training-loss and inner-validation curves of every group-median fit (analysis env).

The trainer logs, every 100 steps, Keras' running mean of the training loss since the start
of the epoch (loss.tsv: step, lr, loss_epoch_mean, s_per_step). This script turns that into
the mean loss of each 500-step window, (k2*m2 - k1*m1) / (k2 - k1) within an epoch, so the
curve shows the loss at that point in training and not an average since the epoch began.
The loss is deepMReye's training loss on the runs each fit trains on (augmented, group-median
labels); arms trained on different runs (PA-only) are not comparable in level.

Writes results/dashboard/dash_gm_loss.html (inline SVG, light/dark aware) and
data/generated/gm_cv/scores/loss_curves.tsv. ``sections()`` returns the SVG panels for the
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

ROOT = Path("data/generated/stageB_gm")
SCORES = Path("data/generated/gm_cv/scores")
WINDOW = 500
CAR, PRU, GREY = "var(--car)", "var(--pru)", "var(--prod)"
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


# ------------------------------------------------------------------ SVG
def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo
    step = 10 ** np.floor(np.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    return [float(t) for t in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)]


def panel(
    series: list[dict],
    *,
    title: str,
    ylabel: str,
    x_max: float,
    y_range: tuple[float, float] | None = None,
    hlines: list[tuple[float, str]] | None = None,
    w: int = 440,
    h: int = 250,
) -> str:
    """A line panel. Each series: x, y, color, width, opacity, label, dash, end_label."""
    x0, x1, y0, y1 = 52, w - 92, 30, h - 36
    ys = np.concatenate([np.asarray(s["y"], float) for s in series if len(s["y"])])
    ys = ys[np.isfinite(ys)]
    lo, hi = y_range or (float(ys.min()), float(ys.max()))
    if hlines:
        lo, hi = min(lo, *(v for v, _ in hlines)), max(hi, *(v for v, _ in hlines))
    pad = (hi - lo) * 0.06 or 0.01
    lo, hi = lo - pad, hi + pad

    def X(v: float) -> float:
        return x0 + v / x_max * (x1 - x0)

    def Y(v: float) -> float:
        return y1 - (v - lo) / (hi - lo) * (y1 - y0)

    out = [
        f'<svg viewBox="0 0 {w} {h}" style="display:block;width:100%;height:auto" '
        'xmlns="http://www.w3.org/2000/svg" font-family="Literata,Georgia,serif" font-size="11">',
        f'<text x="{x0}" y="16" font-size="13" font-weight="600" fill="var(--ink)">{html.escape(title)}</text>',
    ]
    for t in _ticks(lo, hi, 4):
        out.append(
            f'<line x1="{x0}" x2="{x1}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--rule)"/>'
        )
        out.append(
            f'<text x="{x0 - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" fill="var(--mute)">{t:g}</text>'
        )
    out.extend(
        f'<text x="{X(t):.1f}" y="{y1 + 16}" text-anchor="middle" fill="var(--mute)">{t / 1000:g}k</text>'
        for t in _ticks(0, x_max, 4)
    )
    out.append(
        f'<text x="{(x0 + x1) / 2:.1f}" y="{h - 4}" text-anchor="middle" fill="var(--mute)">training step</text>'
    )
    out.append(
        f'<text transform="translate(12 {(y0 + y1) / 2:.1f}) rotate(-90)" text-anchor="middle" fill="var(--mute)">{html.escape(ylabel)}</text>'
    )
    out.append(f'<line x1="{x0}" x2="{x1}" y1="{y1}" y2="{y1}" stroke="var(--mute)"/>')
    for v, lab in hlines or []:
        out.append(
            f'<line x1="{x0}" x2="{x1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--ink)" stroke-dasharray="4 3"/>'
            f'<text x="{x0 + 4}" y="{Y(v) - 4:.1f}" fill="var(--mute)">{html.escape(lab)}</text>'
        )
    ends: list[tuple[float, str, str]] = []
    for s in series:
        pts = [(X(a), Y(b)) for a, b in zip(s["x"], s["y"], strict=True) if np.isfinite(b)]
        if len(pts) < 2:
            continue
        d = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
        dash = ' stroke-dasharray="5 3"' if s.get("dash") else ""
        out.append(
            f'<polyline points="{d}" fill="none" stroke="{s["color"]}" stroke-width="{s.get("width", 2)}" '
            f'stroke-opacity="{s.get("opacity", 1)}" stroke-linejoin="round" stroke-linecap="round"{dash}>'
            f"<title>{html.escape(s['label'])}</title></polyline>"
        )
        if s.get("end_label"):
            ends.append((pts[-1][1], s["end_label"], s["color"]))
    ends.sort()
    last = -1e9
    for yy, lab, col in ends:  # direct labels, nudged apart
        yy = max(yy, last + 12)
        last = yy
        out.append(f'<circle cx="{x1 + 5}" cy="{yy - 3:.1f}" r="3" fill="{col}"/>')
        out.append(
            f'<text x="{x1 + 11}" y="{yy + 1:.1f}" fill="var(--ink)">{html.escape(lab)}</text>'
        )
    out.append("</svg>")
    return "".join(out)


def arm_block(
    by: dict, ref_model: str, ref_short: str, names: dict[str, str], head: str, text: str
) -> tuple[str, str, list[str]] | None:
    """One row per arm of ``names`` (fold 0, seed 0): training loss and inner-validation r,
    each against ``ref_model``. The dashed line is the encoding the arm trains on (PA if all)."""
    ref = by.get((ref_model, 0, 0))
    arms = [m for m in names if (m, 0, 0) in by and m != ref_model]
    if ref is None or not arms:
        return None
    x_max = max(int(by[(m, 0, 0)]["loss"]["step"].max()) for m in (ref_model, *arms))
    x_max = int(np.ceil(x_max / 2000) * 2000)
    null = float(ref["val"]["r_null"][0]) if ref["val"] is not None else None
    loss_panels: list[str] = []
    val_panels: list[str] = []
    for m in arms:
        f = by[(m, 0, 0)]
        enc = f" (loss on {f['train_encoding']} runs)" if f["train_encoding"] else ""
        lines = [
            {
                "x": ref["loss"]["step"],
                "y": ref["loss"]["loss"],
                "color": GREY,
                "width": 1.5,
                "label": names[ref_model],
                "end_label": ref_short,
            },
            {
                "x": f["loss"]["step"],
                "y": f["loss"]["loss"],
                "color": CAR,
                "width": 2,
                "label": names[m] + enc,
                "end_label": names[m].split()[0],
            },
        ]
        loss_panels.append(panel(lines, title=names[m] + enc, ylabel="training loss", x_max=x_max))
        if f["val"] is not None:
            dash = f["train_encoding"] or "PA"
            vs = [
                {
                    "x": ref["val"]["step"],
                    "y": ref["val"]["r_own"],
                    "color": GREY,
                    "width": 1.5,
                    "label": f"{ref_short}, all inner-val runs",
                    "end_label": ref_short,
                },
                {
                    "x": f["val"]["step"],
                    "y": f["val"]["r_own"],
                    "color": CAR,
                    "width": 2,
                    "label": names[m] + ", all runs",
                    "end_label": "all",
                },
                {
                    "x": f["val"]["step"],
                    "y": f["val"][f"r_own_{dash}"],
                    "color": CAR,
                    "width": 1.5,
                    "dash": True,
                    "label": names[m] + f", {dash} runs",
                    "end_label": dash,
                },
            ]
            val_panels.append(
                panel(
                    vs,
                    title=names[m],
                    ylabel="inner-val r vs own gaze",
                    x_max=x_max,
                    y_range=(0.1, 0.8),
                    hlines=[(null, "null")] if null else None,
                )
            )
    return (
        head,
        text,
        [p for pair in zip(loss_panels, val_panels, strict=False) for p in pair]
        + loss_panels[len(val_panels) :],
    )


def sections(fits: list[dict]) -> list[tuple[str, str, list[str]]]:
    """(heading, explanation, [svg panels]) for the dashboard and the report."""
    by = {(f["model"], f["seed"], f["fold"]): f for f in fits}
    out: list[tuple[str, str, list[str]]] = []
    ref = by.get(("A_all_R_lr6e-5", 0, 0))
    block = arm_block(
        by,
        "A_all_R_lr6e-5",
        "a3",
        NAMES,
        "Fold 0, inner split: stage 2a and 2d arms against a3",
        "Each row is one arm. Left: training loss per 500 steps (red) against a3, the 2a "
        "winner (grey). d2 and d3 start from a3's best checkpoint at step 18k and are drawn "
        "from there. Right: the inner-validation r of the same fit (solid: all runs, dashed: PA runs; dashed black: "
        "the inner median null, all runs).",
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
        "The per-encoding check repeated on the new boxes, with an AP-only arm (d4). Left: "
        "training loss per 500 steps (red) against 2b's fold-0 fit on the new boxes (grey). "
        f"d2 and d3 start from its best checkpoint at step "
        f"{(mc_ref['best_step'] if mc_ref else 0) // 1000}k and are drawn from there. Right: "
        "the inner-validation r of the same fit (solid: all runs, dashed: the runs the arm "
        "trains on, PA for d1-d3 and AP for d4; dashed black: the inner median null, all runs).",
    )
    if block is not None:
        out.append(block)
    cv = [f for f in fits if f["model"] == "A_all_R_lr6e-5"]
    if cv:
        lines, vs = [], []
        last = {f["seed"]: f["fold"] for f in sorted(cv, key=lambda f: (f["seed"], f["fold"]))}
        for f in sorted(cv, key=lambda f: (f["seed"], f["fold"])):
            col = CAR if f["seed"] == 0 else PRU
            lab = f"seed {f['seed']} fold {f['fold']}"
            end = f"seed {f['seed']}" if last[f["seed"]] == f["fold"] else None
            lines.append(
                {
                    "x": f["loss"]["step"],
                    "y": f["loss"]["loss"],
                    "color": col,
                    "width": 1.2,
                    "opacity": 0.75,
                    "label": lab,
                    "end_label": end,
                }
            )
            if f["val"] is not None:
                vs.append(
                    {
                        "x": f["val"]["step"],
                        "y": f["val"]["r_own"],
                        "color": col,
                        "width": 1.2,
                        "opacity": 0.75,
                        "label": lab,
                        "end_label": end,
                    }
                )
        out.append(
            (
                "Stage 2b: R at lr 6e-5 on every fold (seed 0 red, seed 1 blue)",
                "Ten fits, one per fold and seed, each with its own inner split. Left: training loss "
                "per 500 steps. Right: inner-validation r vs own gaze; each fold keeps its best "
                "checkpoint.",
                [
                    panel(
                        lines, title="training loss, 10 fits", ylabel="training loss", x_max=20000
                    ),
                    panel(
                        vs,
                        title="inner-validation r, 10 fits",
                        ylabel="inner-val r vs own gaze",
                        x_max=20000,
                        y_range=(0.1, 0.8),
                    ),
                ],
            )
        )
    mc = [f for f in fits if f["model"] == "A_all_R_lr6e-5_mcsdc"]
    if mc:
        lines, vs = [], []
        for model, col, w, tag in (
            ("A_all_R_lr6e-5", GREY, 1.0, "raw-EPI boxes"),
            ("A_all_R_lr6e-5_mcsdc", CAR, 1.4, "realigned + topup"),
        ):
            seeds = {f["seed"] for f in mc}
            group = sorted(
                (f for f in fits if f["model"] == model and f["seed"] in seeds),
                key=lambda f: (f["seed"], f["fold"]),
            )
            for i, f in enumerate(group):
                end = tag if i == len(group) - 1 else None
                lab = f"{tag}, seed {f['seed']} fold {f['fold']}"
                lines.append(
                    {
                        "x": f["loss"]["step"],
                        "y": f["loss"]["loss"],
                        "color": col,
                        "width": w,
                        "opacity": 0.8,
                        "label": lab,
                        "end_label": end,
                    }
                )
                if f["val"] is not None:
                    vs.append(
                        {
                            "x": f["val"]["step"],
                            "y": f["val"]["r_own"],
                            "color": col,
                            "width": w,
                            "opacity": 0.8,
                            "label": lab,
                            "end_label": end,
                        }
                    )
        out.append(
            (
                "Stage 2b on the realigned + topup-corrected boxes (red) vs the raw-EPI boxes (grey)",
                "The same recipe (R, lr 6e-5) and the same folds; only the boxes differ "
                "(docs/preproc7t.md). The inner splits follow each box set's placement gate, so "
                "the inner-validation subjects can differ slightly. Left: training loss per 500 "
                "steps. Right: inner-validation r vs own gaze.",
                [
                    panel(lines, title="training loss", ylabel="training loss", x_max=20000),
                    panel(
                        vs,
                        title="inner-validation r",
                        ylabel="inner-val r vs own gaze",
                        x_max=20000,
                        y_range=(0.1, 0.8),
                    ),
                ],
            )
        )
    lomo = [f for f in fits if "_lomo_" in f["model"]]
    if lomo and ref is not None:
        lines = [
            {
                "x": ref["loss"]["step"],
                "y": ref["loss"]["loss"],
                "color": GREY,
                "width": 1.5,
                "label": "in-movie (a3)",
                "end_label": "in-movie",
            }
        ]
        for f in sorted(lomo, key=lambda f: f["model"]):
            mv = f["model"].rsplit("_", 1)[1]
            lines.append(
                {
                    "x": f["loss"]["step"],
                    "y": f["loss"]["loss"],
                    "color": CAR,
                    "width": 1.2,
                    "opacity": 0.8,
                    "label": f"without {mv}",
                    "end_label": f"no M{mv[-1]}",
                }
            )
        out.append(
            (
                "Stage 2c: leave one movie out (fold 0)",
                "Training loss of the four fits that never saw one movie (red, labelled by the movie "
                "left out) against the in-movie fit (grey).",
                [panel(lines, title="training loss", ylabel="training loss", x_max=20000)],
            )
        )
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
        ":root{color-scheme:light dark;--ink:light-dark(#10131a,#e6e8ee);--mute:light-dark(#5b6170,#9aa1b2);"
        "--rule:light-dark(#dfe2e8,#2a2f3a);--car:light-dark(#c1121f,#ff5a63);--pru:light-dark(#0b4f8a,#6fb1ec);"
        "--prod:light-dark(#8a909c,#8a909c);--bg:light-dark(#fff,#0f1217)}"
        "body{font-family:Literata,Georgia,serif;max-width:1180px;margin:2em auto;padding:0 1em;color:var(--ink);background:var(--bg)}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,560px));gap:14px 22px}"
        "table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid var(--rule);padding:4px 8px;text-align:right}"
        "td:first-child,th:first-child{text-align:left}p{max-width:72ch}"
    )
    parts = [
        f"<!doctype html><html><head><meta charset='utf-8'><title>Group-median training loss</title><style>{css}</style></head><body>",
        "<h1>Training-loss curves of the group-median fits</h1>",
        f"<p>{html.escape(__doc__.split(chr(10) + chr(10))[1])}</p>",
    ]
    for head, text, svgs in sections(fits):
        parts.append(
            f"<h2>{html.escape(head)}</h2><p>{html.escape(text)}</p><div class='grid'>{''.join(svgs)}</div>"
        )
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
        "<h2>Table</h2><table><thead><tr>"
        + "".join(f"<th>{html.escape(c)}</th>" for c in summary.columns)
        + f"</tr></thead><tbody>{rows}</tbody></table></body></html>"
    )
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("".join(parts))
    print(f"{len(fits)} fits -> {args.html}, {SCORES / 'loss_curves.tsv'}")
    with pl.Config(tbl_rows=40, tbl_width_chars=200, float_precision=3):
        print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
