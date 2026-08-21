"""Data loaders and figures for the PA phase-encoding decision (notebooks/02_pa_decision.py).

Everything reads the materialized pipeline outputs under ``data/generated/`` (paths relative
to the repo root, like the stage scripts). The corrected-arm loaders return ``None`` until
``scripts/stageB_pa_corrected.sh`` has produced them, so the notebook renders the full
evidence base immediately and picks up the verdict on re-run once the experiment finishes.
Figure style follows the validated categorical palette: AP = blue, PA = orange, the
corrected arm = blue vs an uncorrected gray baseline; identity is never color-alone.
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import stats

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

GEN = Path("data/generated")
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
COL = {
    "AP": "#2a78d6",  # categorical slot 1 (blue)
    "PA": "#eb6834",  # categorical slot 2 (orange)
    "corrected": "#2a78d6",
    "uncorrected": "#9a9891",  # neutral baseline, not a series hue
    "accent": "#1baf7a",  # categorical slot 3 (aqua) — reference lines
    "ink": "#0b0b0b",
    "muted": "#52514e",
}
AP_REFERENCE_R = 0.82  # AP held-out median (validation_mm.csv) — the bar PA is judged against
VERDICT_DELTA = 0.15  # same threshold topup_compare.py used


def _median(series: pl.Series) -> float:
    med = series.median()
    return float(med) if isinstance(med, int | float) else float("nan")


def _style(ax: Axes) -> None:
    """Recessive axes: no top/right spines, light dotted grid behind the marks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e4e0", lw=0.6, ls=":")
    ax.set_axisbelow(True)


def load_validation(dirname: str) -> pl.DataFrame | None:
    """Read a validation_mm.csv (any arm) with numeric casts and an encoding column."""
    path = GEN / dirname / "validation_mm.csv"
    if not path.is_file():
        return None
    table = pl.read_csv(path, infer_schema_length=None)
    # cast only the columns present: an arm whose held-out runs all dropped out has no
    # r_aplus/ceil column at all, and polars raises rather than ignoring the missing name.
    numeric = [c for c in ("euc", "r_cbar", "r_aplus", "ceil") if c in table.columns]
    return table.with_columns(
        *[pl.col(c).cast(pl.Float64, strict=False) for c in numeric],
        pl.col("movie").replace_strict(ENC, default="?").alias("encoding"),
        pl.col("subject").cast(pl.String),
    )


def load_boxquality() -> pl.DataFrame | None:
    path = GEN / "encoding_boxquality.parquet"
    return pl.read_parquet(path) if path.is_file() else None


def load_topup6() -> pl.DataFrame | None:
    """The July 6-run predict-only topup test (confounded by distribution shift)."""
    path = GEN / "topup_test" / "topup_compare.csv"
    if not path.is_file():
        return None
    return pl.read_csv(path, infer_schema_length=None).with_columns(
        pl.col("subject").cast(pl.String)
    )


def experiment_status() -> dict[str, object]:
    """Where scripts/stageB_pa_corrected.sh currently stands (cheap filesystem checks)."""
    corr = GEN / "stageB_pa_corr"
    cohort = GEN / "stageB_pa" / "cohort.csv"
    runs: set[tuple[str, str]] = set()
    if cohort.is_file():
        runs = {(r["subject"], r["movie"]) for r in csv.DictReader(cohort.open())}
    corrected = sum(
        1
        for s, m in runs
        if (GEN / "topup_test" / f"{s}_{m}" / "movie_corrected.nii.gz").is_file()
        or (corr / "masks" / f"mask_{s}_7T_tfMRI_{m}_PA.p").is_file()
    )
    failed_file = corr / "topup_failed.txt"
    failed = failed_file.read_text().split() if failed_file.is_file() else []
    preflight = corr / "preflight_fieldmaps.csv"
    preflight_ok = None
    if preflight.is_file():
        rows = list(csv.DictReader(preflight.open()))
        preflight_ok = sum(
            1
            for r in rows
            if r["fmap_pa"] == "True" and r["fmap_ap"] == "True" and r["epi"] == "True"
        )
    return {
        "cohort_runs": len(runs),
        "preflight_complete": preflight_ok,
        "topup_corrected": corrected,
        "topup_failed_runs": len(failed) // 2,
        "masks_extracted": len(list((corr / "masks").glob("mask_*.p"))) if corr.is_dir() else 0,
        "train_done": (corr / "TRAIN.done").is_file(),
        "corrected_scored": (corr / "validation_mm.csv").is_file(),
    }


def paired_heldout(
    uncorrected: pl.DataFrame | None, corrected: pl.DataFrame | None
) -> pl.DataFrame | None:
    """Held-out runs scored in BOTH arms (intersection — the fair comparison set)."""
    if uncorrected is None or corrected is None:
        return None
    keep = ["subject", "movie", "r_aplus", "euc"]
    unc = uncorrected.filter(
        (pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite()
    ).select(keep)
    cor = corrected.filter(
        (pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite()
    ).select(keep)
    pairs = unc.join(cor, on=["subject", "movie"], suffix="_corr").rename(
        {"r_aplus": "r_aplus_uncorr", "euc": "euc_uncorr"}
    )
    return pairs if pairs.height else None


def verdict(pairs: pl.DataFrame | None) -> dict[str, object] | None:
    """The decisive comparison: held-out median r vs own EyeLink, corrected - uncorrected."""
    if pairs is None:
        return None
    med_u = _median(pairs["r_aplus_uncorr"])
    med_c = _median(pairs["r_aplus_corr"])
    delta = med_c - med_u
    return {
        "n": pairs.height,
        "median_uncorrected": med_u,
        "median_corrected": med_c,
        "delta": delta,
        "rescued": delta > VERDICT_DELTA,
    }


def _gate_corr(val: pl.DataFrame | None, encoding: str | None = None) -> tuple[float, int]:
    """corr(euc, accuracy) on held-out runs — how well confidence SELECTS good runs."""
    if val is None:
        return float("nan"), 0
    held = val.filter((pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite())
    if encoding is not None:
        held = held.filter(pl.col("encoding") == encoding)
    euc, acc = held["euc"].to_numpy(), held["r_aplus"].to_numpy()
    if acc.size < 4:
        return float("nan"), int(acc.size)
    return float(np.corrcoef(euc, acc)[0, 1]), int(acc.size)


def deployability(
    val_mm: pl.DataFrame | None,
    val_pa: pl.DataFrame | None,
    val_corr: pl.DataFrame | None,
    pairs: pl.DataFrame | None,
) -> dict[str, object]:
    """Can PA traces be SHIPPED? Needs either high accuracy or a working confidence gate.

    The AP pipeline is deployable because ``euc`` predicts accuracy strongly (corr ~ -0.9),
    so bad runs can be dropped. These numbers say whether PA has any such handle.
    """
    ap_gate, ap_n = _gate_corr(val_mm, "AP")
    unc_gate, unc_n = _gate_corr(val_pa)
    cor_gate, cor_n = _gate_corr(val_corr)
    oracle = float("nan")
    spread_max = float("nan")
    if pairs is not None:
        best = np.maximum(pairs["r_aplus_uncorr"].to_numpy(), pairs["r_aplus_corr"].to_numpy())
        oracle = float(np.median(best))
        spread_max = float(
            np.max(np.abs(pairs["r_aplus_corr"].to_numpy() - pairs["r_aplus_uncorr"].to_numpy()))
        )
    return {
        "paired_n": 0 if pairs is None else pairs.height,
        "ap_gate": ap_gate,
        "ap_gate_n": ap_n,
        "pa_uncorrected_gate": unc_gate,
        "pa_uncorrected_gate_n": unc_n,
        "pa_corrected_gate": cor_gate,
        "pa_corrected_gate_n": cor_n,
        "oracle_best_of_both": oracle,
        "max_run_swing": spread_max,
    }


def fig_gate_strength(
    val_mm: pl.DataFrame, val_pa: pl.DataFrame, val_corr: pl.DataFrame | None
) -> Figure:
    """Does confidence (euc) identify the good runs? It must, for a trace to be shippable."""
    panels = [
        ("AP pipeline (deployed)", val_mm.filter(pl.col("encoding") == "AP"), COL["AP"]),
        ("PA uncorrected", val_pa, COL["PA"]),
        ("PA topup-corrected", val_corr, COL["corrected"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), sharey=True)
    for ax, (title, val, color) in zip(axes, panels, strict=True):
        if val is None:
            ax.set_title(f"{title}\n(not available)", fontsize=10)
            _style(ax)
            continue
        held = val.filter((pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite())
        euc, acc = held["euc"].to_numpy(), held["r_aplus"].to_numpy()
        corr = float(np.corrcoef(euc, acc)[0, 1]) if acc.size > 3 else float("nan")
        ax.scatter(euc, acc, s=44, color=color, alpha=0.85, edgecolors="white", linewidths=1.2)
        ax.axhline(0.3, ls=":", lw=1, color=COL["muted"])
        ax.set_xlabel("euc (predicted error)")
        ax.set_title(f"{title}\ncorr = {corr:+.2f}  (n={acc.size})", fontsize=10)
        _style(ax)
    axes[0].set_ylabel("accuracy: r vs own EyeLink")
    fig.suptitle(
        "Can confidence pick out the good runs? Strong negative corr = yes (shippable)",
        fontsize=11.5,
    )
    fig.tight_layout()
    return fig


def gate_sweep(val: pl.DataFrame | None, thresholds: list[float] | None = None) -> pl.DataFrame:
    """Yield/accuracy of a strict euc gate — would confidence let us ship a PA subset?

    ``min_r`` is the number that matters for a release: it is the worst trace a customer
    would receive under that threshold.
    """
    cols = ["euc_max", "n_selected", "n_total", "median_r", "min_r"]
    if val is None:
        return pl.DataFrame(schema=dict.fromkeys(cols, pl.Float64))
    held = val.filter((pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite())
    euc, acc = held["euc"].to_numpy(), held["r_aplus"].to_numpy()
    if acc.size == 0:
        return pl.DataFrame(schema=dict.fromkeys(cols, pl.Float64))
    if thresholds is None:
        thresholds = [round(float(t), 2) for t in np.quantile(euc, [0.2, 0.3, 0.4, 0.5, 0.7])]
    rows = []
    for t in sorted(set(thresholds)):
        sel = euc <= t
        if not sel.any():
            continue
        rows.append(
            {
                "euc_max": float(t),
                "n_selected": int(sel.sum()),
                "n_total": int(acc.size),
                "median_r": float(np.median(acc[sel])),
                "min_r": float(acc[sel].min()),
            }
        )
    return pl.DataFrame(rows)


def pa_stakes() -> dict[str, object]:
    """What a working PA model unlocks, from the materialized tables."""
    pa_epis = len(list((GEN / "stageB_all").glob("mask_*_PA.p")))
    run_table = Path("results/dashboard/run_table.csv")
    good_pa = 0
    if run_table.is_file():
        tiers = pl.read_csv(run_table, infer_schema_length=None)
        good_pa = tiers.filter(
            (pl.col("tier") == "good") & pl.col("movie").is_in(["MOVIE2", "MOVIE3"])
        ).height
    cov_path = GEN / "salvage_ap" / "coverage.csv"
    ap_trusted = ap_runs = ap_subjects = 0
    if cov_path.is_file():
        cov = pl.read_csv(cov_path, infer_schema_length=None)
        ap_runs = cov.height
        ap_trusted = cov.filter(
            pl.col("trusted").cast(pl.String).str.to_lowercase() == "true"
        ).height
        ap_subjects = cov["subject"].n_unique()
    return {
        "pa_epis_preprocessed": pa_epis,
        "pa_runs_with_good_eyelink": good_pa,
        "pa_runs_without_any_trace": pa_epis - good_pa,
        "ap_salvage_runs": ap_runs,
        "ap_salvage_trusted": ap_trusted,
        "ap_salvage_subjects": ap_subjects,
    }


def fig_encoding_gap(val_mm: pl.DataFrame) -> Figure:
    """Per-run held-out accuracy by phase encoding — the core asymmetry."""
    held = val_mm.filter((pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite())
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rng = np.random.default_rng(0)
    for i, enc in enumerate(["AP", "PA"]):
        vals = held.filter(pl.col("encoding") == enc)["r_aplus"].to_numpy()
        ax.scatter(
            np.full(vals.size, i) + rng.normal(0, 0.05, vals.size),
            vals,
            s=42,
            color=COL[enc],
            alpha=0.85,
            edgecolors="white",
            linewidths=1.2,
            label=f"{enc} (n={vals.size})",
        )
        med = float(np.median(vals))
        ax.hlines(med, i - 0.18, i + 0.18, color=COL["ink"], lw=2.2)
        ax.annotate(
            f"median {med:.2f}", (i + 0.22, med), va="center", fontsize=9, color=COL["muted"]
        )
    ax.axhline(0.84, ls="--", lw=1, color=COL["accent"])
    ax.annotate(
        "deepMReye paper bar 0.84", (0.5, 0.845), fontsize=8, color=COL["accent"], ha="center"
    )
    ax.axhline(0, color=COL["ink"], lw=0.5)
    ax.set_xticks([0, 1], ["AP (MOVIE1/4)", "PA (MOVIE2/3)"])
    ax.set_ylabel("held-out r vs own EyeLink")
    ax.set_title("Multi-movie model, held-out GOOD runs: recovery splits by phase encoding")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    _style(ax)
    fig.tight_layout()
    return fig


def fig_boxquality(bq: pl.DataFrame) -> Figure:
    """deepMReye INPUT quality: eyeball-box tSNR by encoding, non-degenerate GOOD runs."""
    clean = bq.filter(~pl.col("degenerate"))
    ap = clean.filter(pl.col("encoding") == "AP")["eyeball_tsnr"].drop_nulls().to_numpy()
    pa = clean.filter(pl.col("encoding") == "PA")["eyeball_tsnr"].drop_nulls().to_numpy()
    _, pval = stats.mannwhitneyu(ap, pa, alternative="two-sided")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    rng = np.random.default_rng(1)
    for i, (enc, vals) in enumerate([("AP", ap), ("PA", pa)]):
        ax.scatter(
            vals,
            np.full(vals.size, i) + rng.normal(0, 0.06, vals.size),
            s=30,
            color=COL[enc],
            alpha=0.7,
            edgecolors="white",
            linewidths=1.0,
        )
        ax.vlines(float(np.median(vals)), i - 0.22, i + 0.22, color=COL["ink"], lw=2.2)
    ax.set_yticks([0, 1], [f"AP (n={ap.size})", f"PA (n={pa.size})"])
    ax.set_xlabel("eyeball-box tSNR (uncorrected EPIs)")
    ax.set_title(
        f"The input differs: PA eyeball tSNR is half of AP\n"
        f"(medians AP {np.median(ap):.1f} vs PA {np.median(pa):.1f}, Mann-Whitney p={pval:.2g})"
    )
    _style(ax)
    ax.grid(axis="x", color="#e5e4e0", lw=0.6, ls=":")
    fig.tight_layout()
    return fig


def fig_pa_bimodal(val_pa: pl.DataFrame) -> Figure:
    """Per-run PA held-out accuracy (uncorrected baseline) — bimodal, so no blanket discard."""
    held = (
        val_pa.filter((pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite())
        .sort("r_aplus", descending=True)
        .with_columns(
            (pl.col("subject") + pl.lit("·") + pl.col("movie").str.slice(-1)).alias("run")
        )
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    xs = np.arange(held.height)
    ax.bar(xs, held["r_aplus"].to_numpy(), width=0.62, color=COL["PA"])
    ax.axhline(AP_REFERENCE_R, ls="--", lw=1, color=COL["AP"])
    ax.annotate(
        f"AP reference {AP_REFERENCE_R:.2f}",
        (held.height - 0.5, AP_REFERENCE_R + 0.02),
        ha="right",
        fontsize=8,
        color=COL["AP"],
    )
    ax.axhline(0, color=COL["ink"], lw=0.5)
    ax.set_xticks(xs, held["run"].to_list(), rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("held-out r vs own EyeLink")
    ax.set_title("PA-only model (uncorrected): a few runs recover fine — the failure is bimodal")
    _style(ax)
    fig.tight_layout()
    return fig


def _slopegraph(ax: Axes, pairs: list[tuple[str, float, float]], label_all: bool) -> None:
    anchors: list[tuple[str, float]] = []
    for name, u, c in pairs:
        ok = np.isfinite(u) and np.isfinite(c)
        ax.plot([0, 1], [u, c], color=COL["muted"] if ok else "#d0cfc9", lw=1.1, alpha=0.75)
        ax.plot(0, u, "o", color=COL["uncorrected"], ms=6)
        if np.isfinite(c):
            ax.plot(1, c, "o", color=COL["corrected"], ms=6)
        anchors.append((name, c if np.isfinite(c) else u))
    if label_all and anchors:
        # dodge colliding right-edge labels apart (bottom-up, minimum gap in data units)
        ys = np.array([a[1] for a in anchors])
        span = float(np.nanmax(ys) - np.nanmin(ys)) or 1.0
        gap = 0.045 * span
        order = np.argsort(ys)
        dodged = ys.copy()
        for prev, nxt in itertools.pairwise(order):
            if dodged[nxt] - dodged[prev] < gap:
                dodged[nxt] = dodged[prev] + gap
        for (name, _), y in zip(anchors, dodged, strict=True):
            ax.annotate(name, (1.03, float(y)), va="center", fontsize=8)
    ax.set_xlim(-0.25, 1.45)
    ax.set_xticks([0, 1], ["uncorrected", "topup-corrected"])
    ax.axhline(0, color=COL["ink"], lw=0.5)


def fig_topup6(t6: pl.DataFrame) -> Figure:
    """The July predict-only test: rescued the worst, broke the best — distribution shift."""
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    rows = [
        (
            str(r["subject"]),
            float(r["r_uncorrected"]) if r["r_uncorrected"] is not None else float("nan"),
            float(r["r_corrected"]) if r["r_corrected"] is not None else float("nan"),
        )
        for r in t6.iter_rows(named=True)
    ]
    _slopegraph(ax, rows, label_all=True)
    ax.set_ylabel("PA recovery r vs own EyeLink")
    ax.set_title(
        "6-run topup test, UNCORRECTED-trained model (confounded):\n"
        "correction rescues the worst run and breaks the best"
    )
    _style(ax)
    fig.tight_layout()
    return fig


def fig_arm_comparison(pairs: pl.DataFrame) -> Figure:
    """The decisive corrected-on-corrected comparison, per held-out run + medians."""
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    rows = [
        (f"{r['subject']}·{r['movie'][-1]}", r["r_aplus_uncorr"], r["r_aplus_corr"])
        for r in pairs.iter_rows(named=True)
    ]
    _slopegraph(ax, rows, label_all=pairs.height <= 14)
    med_u = _median(pairs["r_aplus_uncorr"])
    med_c = _median(pairs["r_aplus_corr"])
    ax.plot([0, 1], [med_u, med_c], color=COL["ink"], lw=3, label="median")
    ax.axhline(AP_REFERENCE_R, ls="--", lw=1, color=COL["accent"])
    ax.annotate(
        f"AP reference {AP_REFERENCE_R:.2f}",
        (0.5, AP_REFERENCE_R + 0.02),
        ha="center",
        fontsize=8,
        color=COL["accent"],
    )
    ax.set_ylabel("held-out r vs own EyeLink")
    ax.set_title(
        f"Corrected-on-corrected vs uncorrected baseline (n={pairs.height} held-out runs)\n"
        f"median {med_u:+.2f} → {med_c:+.2f}  (Δ {med_c - med_u:+.2f}; verdict bar ±{VERDICT_DELTA})"
    )
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig
