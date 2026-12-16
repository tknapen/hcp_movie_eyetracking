# ruff: noqa: RUF001  (typographic symbols are page text)
"""One dashboard of every EyeLink data-quality check this project uses.

The PI (2026-12-16): "a full dashboard on the eyelink data quality assessments we've been
using". It reads the tables the checks already wrote; it recomputes nothing but summaries:

  Stage A (June)        data/generated/usability_table.tsv (+ _recovered.tsv for the 500 Hz
                        and single-marker runs): gates on valid / interpolated / on-screen
                        fractions and the clock, then the tier from r with the offline C̄
  conservative clean    data/generated/gm/conservative/<movie>/<subject>.{parquet,qa.json}
  (Dec, group median)   per-TR removal by reason, TRs kept, flicker as a diagnostic
  quality report        data/generated/gm/quality/runs_quality.tsv: calibration, offset,
                        drift, jitter, validity trend, r with an independent reference
  TR-grid validation    data/generated/gm/tr_grid_validation.tsv: the fitted TR grid vs the
                        markers on every full-marker run

Writes results/dashboard/dash_eyelink_qa.html.

    uv run python scripts/build_dash_eyelink_qa.py
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy.stats import spearmanr

from hcpet import segments
from hcpet.viz import ENC, FAINT, GRID, INK, INK2, MUTED, STYLE, plot_dot_rows, plot_step_hists

plt.switch_backend("Agg")

GEN = Path("data/generated")
QA_YAML = Path("configs/qa.yaml")
OUT = Path("results/dashboard/dash_eyelink_qa.html")
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
MOVIES = tuple(NTR)
SUBJ = {"subject": pl.String}

# Pools of the quality report (build_quality_report.py): GOOD = the Stage-A GOOD tier
# (original or recovered); other usable = on a TR grid but not GOOD; rejected = no TR grid.
POOL_C = {"GOOD": INK, "other usable": MUTED, "offline rig": INK}
POOL_DASH = frozenset({"offline rig"})
TIER_C = {"good": INK, "usable_with_care": MUTED, "unusable": FAINT}
TIER_NAME = {"good": "GOOD", "usable_with_care": "usable with care", "unusable": "unusable"}
REASONS = ("missing", "edge", "blink", "speed", "dmz")
REASON_NAME = {
    "missing": "missing (no pupil / NaN)",
    "edge": "on or past the screen edge",
    "blink": "EyeLink blink",
    "speed": "speed > ceiling",
    "dmz": "dead zone around the above",
    "flicker": "flicker (diagnostic, not removed)",
}


# ------------------------------------------------------------------ data
def stage_a() -> pl.DataFrame:
    """Stage-A metrics per HCP run: the original table, with the recovered grading where the
    original could not grade the run (parse error) or the recovered one supersedes it."""
    u = pl.read_csv(
        GEN / "usability_table.tsv",
        separator="\t",
        schema_overrides=SUBJ,
        infer_schema_length=10000,
    )
    r = pl.read_csv(
        GEN / "usability_table_recovered.tsv",
        separator="\t",
        schema_overrides=SUBJ,
        infer_schema_length=10000,
    )
    cols = [
        "valid_fraction",
        "interpolated_fraction",
        "on_screen_fraction",
        "blink_fraction",
        "flicker_fraction",
        "corr_to_normative_x",
        "corr_to_normative_y",
        "clock_ok",
        "n_content_tr",
        "tier",
    ]
    m = u.join(
        r.select("subject", "movie", *[pl.col(c).alias(f"{c}__r") for c in cols]),
        on=["subject", "movie"],
        how="left",
    )
    use_r = pl.col("tier__r").is_not_null() & (pl.col("tier") == "unusable")
    m = m.with_columns(
        [pl.when(use_r).then(pl.col(f"{c}__r")).otherwise(pl.col(c)).alias(c) for c in cols]
        + [use_r.alias("recovered_grading"), pl.col("tier").alias("tier_original")]
    )
    return m.select("subject", "movie", *cols, "recovered_grading", "tier_original", "error")


def quality() -> pl.DataFrame:
    q = pl.read_csv(
        GEN / "gm" / "quality" / "runs_quality.tsv",
        separator="\t",
        schema_overrides=SUBJ,
        infer_schema_length=10000,
    )
    return q.with_columns(
        pl.when(pl.col("dataset") == "offline")
        .then(pl.lit("offline rig"))
        .otherwise(pl.col("pool"))
        .alias("pool")
    )


def per_tr(hcp: pl.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    """Per movie: valid-fraction and flicker-fraction rasters [run, TR] and the runs' pools,
    runs ordered GOOD first, then other usable, each by fraction of TRs kept."""
    out = {}
    for mv in MOVIES:
        runs = (
            hcp.filter((pl.col("movie") == mv) & pl.col("usable").fill_null(False))
            .with_columns((pl.col("pool") != "GOOD").alias("_o"))
            .sort(["_o", "frac_tr_valid"], descending=[False, True])
        )
        val, fl, pools = [], [], []
        for s, p in zip(runs["subject"], runs["pool"], strict=True):
            f = GEN / "gm" / "conservative" / mv / f"{s}.parquet"
            if not f.is_file():
                continue
            t = pl.read_parquet(f, columns=["valid_fraction", "flicker_fraction"])
            val.append(t["valid_fraction"].to_numpy()[: NTR[mv]])
            fl.append(t["flicker_fraction"].to_numpy()[: NTR[mv]])
            pools.append(p)
        out[mv] = (np.vstack(val).astype(float), np.vstack(fl).astype(float), pools)
    return out


# ------------------------------------------------------------------ html helpers
def svg(fig: plt.Figure, alt: str) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="svg", bbox_inches="tight")
    plt.close(fig)
    data = base64.b64encode(b.getvalue()).decode()
    return f'<img class="fig" alt="{html.escape(alt)}" src="data:image/svg+xml;base64,{data}"/>'


def table(rows: list[list[object]], head: list[str], cls: str = "kv") -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join(
        "<tr>"
        + "".join(
            f"<td>{c if isinstance(c, str) and c.startswith('<') else html.escape(str(c))}</td>"
            for c in r
        )
        + "</tr>"
        for r in rows
    )
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def tiles(items: list[tuple[str, str, str]]) -> str:
    return (
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><div class="v">{html.escape(v)}</div><div class="k">{html.escape(k)}</div>'
            f'<div class="s">{html.escape(s)}</div></div>'
            for v, k, s in items
        )
        + "</div>"
    )


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def vline(ax: plt.Axes, x: float, label: str) -> None:
    ax.axvline(x, color=INK2, lw=1, ls=":", zorder=2)
    ax.annotate(
        label,
        (x, 0.98),
        xycoords=("data", "axes fraction"),
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.5,
        color=INK2,
    )


# ------------------------------------------------------------------ sections
def sec_checks(cfg: dict, a: pl.DataFrame, hcp: pl.DataFrame, grid: pl.DataFrame) -> str:
    th, cons, fl = cfg["thresholds"], cfg["conservative"], cfg["flicker"]
    cn = cfg["corr_to_normative"]
    g = a.filter(pl.col("valid_fraction").is_not_null())
    cmin = pl.min_horizontal("corr_to_normative_x", "corr_to_normative_y")
    n = g.height
    u = hcp.filter(pl.col("usable").fill_null(False))
    rows = [
        [
            "Stage A",
            "Valid fraction",
            "samples that survive blink and flicker masking, over movie TRs",
            f"≥ {th['valid_fraction_min']}",
            "thresholds.valid_fraction_min",
            f"{(g['valid_fraction'] < th['valid_fraction_min']).sum()} / {n}",
        ],
        [
            "Stage A",
            "Interpolated fraction",
            f"samples filled by interpolation (gaps ≤ {cfg['interp_max_gap_ms']:.0f} ms)",
            f"≤ {th['interpolated_fraction_max']}",
            "thresholds.interpolated_fraction_max",
            f"{(g['interpolated_fraction'] > th['interpolated_fraction_max']).sum()} / {n}",
        ],
        [
            "Stage A",
            "On-screen fraction",
            "valid samples inside the screen",
            f"≥ {th['on_screen_fraction_min']}",
            "thresholds.on_screen_fraction_min",
            f"{(g['on_screen_fraction'] < th['on_screen_fraction_min']).sum()} / {n}",
        ],
        [
            "Stage A",
            "Clock",
            "|fitted TR spacing − 1000 ms|",
            f"≤ {th['clock_slope_ms_tol']} ms",
            "thresholds.clock_slope_ms_tol",
            f"{(~g['clock_ok']).sum()} / {n}",
        ],
        [
            "Stage A",
            "r with the offline C̄ (both axes)",
            "per-TR Pearson r of the run's 1 Hz gaze with "
            "the offline group mean, x and y; the smaller one counts",
            f"GOOD ≥ {cn['good_min']}, care ≥ {cn['borderline_min']}",
            "corr_to_normative",
            f"{g.filter(cmin < cn['good_min']).height} / {n} below GOOD",
        ],
        [
            "Stage A",
            "Flicker mask",
            "windows that move fast and double back: RMS speed > "
            f"{fl['min_oscillation_velocity_deg_s']:.0f}°/s, straightness < "
            f"{fl['max_oscillation_straightness']}, y {fl['vertical_factor']}× stricter; padded "
            f"{fl['pad_ms']:.0f} ms",
            "masked",
            "flicker",
            "enters the valid fraction",
        ],
        [
            "Conservative",
            "Sample removal",
            "missing ∪ on/past edge ∪ 2-D speed > "
            f"{cons['max_speed_deg_s']:.0f}°/s ∪ EyeLink blink, ± {cons['dmz_ms']:.0f} ms dead zone; "
            "no interpolation",
            "removed",
            "conservative.*",
            "—",
        ],
        [
            "Conservative",
            "TR kept",
            "more than this share of the TR's nominal samples survive",
            f"> {cons['min_valid_fraction']}",
            "conservative.min_valid_fraction",
            "per TR",
        ],
        [
            "Conservative",
            "Run on a TR grid",
            "markers present and |median TRIALID spacing − 1000 ms| "
            f"≤ {cons['clock_tol_ms']} ms, or a fitted grid",
            "required",
            "conservative.clock_tol_ms",
            f"{hcp.height - u.height} / {hcp.height}",
        ],
        [
            "Conservative",
            "Contributor",
            "a GOOD run with at least this share of TRs kept joins the group median",
            f"≥ {cons['contrib_min_tr_frac']}",
            "conservative.contrib_min_tr_frac",
            f"{hcp.filter(pl.col('pool') == 'GOOD').height - hcp['contributor'].fill_null(False).sum()}"
            f" / {hcp.filter(pl.col('pool') == 'GOOD').height} GOOD",
        ],
        [
            "Conservative",
            "Flicker",
            "per-TR flicker fraction, reported, not removed "
            f"(flicker_mode: {cons['flicker_mode']})",
            "diagnostic",
            "conservative.flicker_mode",
            "—",
        ],
        [
            "Timing",
            "Fitted TR grid",
            "for runs with one or partial markers: a grid at the median "
            "EyeLink TR; a marker > 100 ms off it rejects the run",
            "validated",
            "tr_grid_validation.tsv",
            f"{hcp.filter(pl.col('tr_grid') == 'fitted').height} runs use it",
        ],
        [
            "Report",
            "Calibration, offset, drift, jitter, validity trend",
            "described per run; none of them gates a run",
            "none",
            "build_quality_report.py",
            "—",
        ],
    ]
    return table(
        rows,
        ["stage", "check", "what it measures", "threshold", "configs/qa.yaml key", "runs failing"],
        cls="kv wide",
    )


def fig_funnel(a: pl.DataFrame, hcp: pl.DataFrame, cfg: dict) -> tuple[str, list[list[object]]]:
    th, cn = cfg["thresholds"], cfg["corr_to_normative"]
    m = hcp.select("subject", "movie", "encoding", "usable", "contributor").join(
        a, on=["subject", "movie"], how="left"
    )
    cmin = pl.min_horizontal("corr_to_normative_x", "corr_to_normative_y")
    basic = (
        (pl.col("valid_fraction") >= th["valid_fraction_min"])
        & (pl.col("interpolated_fraction") <= th["interpolated_fraction_max"])
        & (pl.col("on_screen_fraction") >= th["on_screen_fraction_min"])
        & pl.col("clock_ok")
    )
    stages = [
        ("recordings", pl.lit(True)),
        ("on a TR grid", pl.col("usable").fill_null(False)),
        ("valid ≥ 0.70", pl.col("valid_fraction") >= th["valid_fraction_min"]),
        ("+ on-screen, interp., clock", basic),
        (f"+ r ≥ {cn['borderline_min']} both axes", basic & (cmin >= cn["borderline_min"])),
        (f"+ r ≥ {cn['good_min']}: GOOD", pl.col("tier") == "good"),
        ("+ ≥ 25% TRs kept: contributor", pl.col("contributor").fill_null(False)),
    ]
    rows, counts = [], {}
    for name, cond in stages:
        sel = m.filter(cond.fill_null(False))
        counts[name] = {e: sel.filter(pl.col("encoding") == e).height for e in ENC}
        rows.append(
            [name, sel.height, sel["subject"].n_unique(), counts[name]["AP"], counts[name]["PA"]]
        )
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.6, 3.6), constrained_layout=True)
        y = np.arange(len(stages))[::-1]
        for k, e in enumerate(ENC):
            v = np.array([counts[s][e] for s, _ in stages])
            ax.barh(y + (0.2 if k == 0 else -0.2), v, height=0.38, color=ENC[e], label=e)
            for yy, vv in zip(y, v, strict=True):
                ax.text(
                    vv + 3,
                    yy + (0.2 if k == 0 else -0.2),
                    str(vv),
                    va="center",
                    fontsize=8.5,
                    color=INK2,
                )
        ax.set_yticks(y, [s for s, _ in stages])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("runs")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.3)
        alt = "Runs left after each check, AP and PA"
        return svg(fig, alt), rows


def fig_stage_a(a: pl.DataFrame, cfg: dict) -> str:
    th = cfg["thresholds"]
    g = a.filter(pl.col("valid_fraction").is_not_null())
    panels = [
        (
            "valid_fraction",
            "valid fraction",
            np.linspace(0, 1, 26),
            th["valid_fraction_min"],
            "≥ 0.70",
        ),
        ("flicker_fraction", "flicker fraction (masked)", np.linspace(0, 0.8, 33), None, ""),
        (
            "on_screen_fraction",
            "on-screen fraction",
            np.linspace(0.5, 1, 26),
            th["on_screen_fraction_min"],
            "≥ 0.85",
        ),
        (
            "interpolated_fraction",
            "interpolated fraction",
            np.linspace(0, 0.5, 26),
            th["interpolated_fraction_max"],
            "≤ 0.30",
        ),
    ]
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 4, figsize=(15, 3.4), constrained_layout=True)
        for ax, (col, lab, bins, thr, tl) in zip(axs, panels, strict=True):
            vals = {TIER_NAME[t]: g.filter(pl.col("tier") == t)[col].to_numpy() for t in TIER_C}
            plot_step_hists(
                vals,
                colors={TIER_NAME[t]: c for t, c in TIER_C.items()},
                bins=bins,
                ax=ax,
                xlabel=lab,
            )
            if thr is not None:
                vline(ax, thr, tl)
        return svg(fig, "Stage-A gate metrics by final tier")


def fig_corr(a: pl.DataFrame, cfg: dict) -> str:
    cn = cfg["corr_to_normative"]
    g = a.filter(pl.col("corr_to_normative_x").is_not_null())
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.8, 4.6), constrained_layout=True)
        for t in ("unusable", "usable_with_care", "good"):
            s = g.filter(pl.col("tier") == t)
            ax.scatter(
                s["corr_to_normative_x"],
                s["corr_to_normative_y"],
                s=14,
                color=TIER_C[t],
                edgecolors="white",
                linewidths=0.4,
                label=f"{TIER_NAME[t]} (n = {s.height})",
                zorder=3,
            )
        for v, lab in ((cn["good_min"], "GOOD"), (cn["borderline_min"], "care")):
            ax.axvline(v, color=INK2, ls=":", lw=1)
            ax.axhline(v, color=INK2, ls=":", lw=1)
            ax.annotate(
                lab, (v, -0.48), xytext=(3, 0), textcoords="offset points", fontsize=8.5, color=INK2
            )
        ax.set_xlim(-0.5, 1)
        ax.set_ylim(-0.5, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("r with offline C̄, horizontal")
        ax.set_ylabel("r with offline C̄, vertical")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.3)
        return svg(fig, "Stage-A correlation with the offline mean, x against y")


def fig_removal(q: pl.DataFrame) -> str:
    pools = ("GOOD", "other usable", "offline rig")
    vals = {
        REASON_NAME[r]: {
            p: float(q.filter(pl.col("pool") == p)[f"{r}_mean"].median()) for p in pools
        }
        for r in (*REASONS, "flicker")
    }
    styles = {
        "GOOD": {"color": INK, "s": 46, "marker": "o"},
        "other usable": {"color": MUTED, "s": 46, "marker": "o"},
        "offline rig": {
            "facecolor": "white",
            "edgecolor": INK,
            "linewidths": 1.4,
            "s": 46,
            "marker": "o",
        },
    }
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
        plot_dot_rows(
            vals,
            styles=styles,
            ax=ax,
            xlabel="share of samples (median over runs); reasons overlap",
            label="GOOD",
        )
        return svg(fig, "Samples removed by reason, per pool")


def fig_kept(q: pl.DataFrame, cfg: dict) -> str:
    cons = cfg["conservative"]
    pools = ("GOOD", "other usable", "offline rig")
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.5), constrained_layout=True)
        plot_step_hists(
            {p: q.filter(pl.col("pool") == p)["frac_tr_valid"].to_numpy() for p in pools},
            colors=POOL_C,
            dashed=POOL_DASH,
            bins=np.linspace(0, 1, 26),
            ax=axs[0],
            xlabel=f"share of TRs kept (> {cons['min_valid_fraction']:.0%} samples valid)",
        )
        vline(axs[0], cons["contrib_min_tr_frac"], "contributor ≥ 25%")
        plot_step_hists(
            {p: q.filter(pl.col("pool") == p)["flicker_mean"].to_numpy() for p in pools},
            colors=POOL_C,
            dashed=POOL_DASH,
            bins=np.linspace(0, 0.7, 29),
            ax=axs[1],
            xlabel="flicker fraction (diagnostic, mean over TRs)",
        )
        return svg(fig, "TRs kept and flicker per pool")


def fig_raster(rasters: dict) -> str:
    cmap = LinearSegmentedColormap.from_list("valid", ["#ffffff", INK])
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(
            2, 4, figsize=(15, 7.2), height_ratios=[4, 1.2], constrained_layout=True, sharex="col"
        )
        for k, mv in enumerate(MOVIES):
            val, _, pools = rasters[mv]
            ax = axs[0, k]
            im = ax.imshow(
                np.nan_to_num(val, nan=0.0),
                aspect="auto",
                cmap=cmap,
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            ng = sum(p == "GOOD" for p in pools)
            ax.axhline(ng - 0.5, color=INK2, lw=1.2, ls="--")
            ax.set_yticks(
                [ng / 2, ng + (len(pools) - ng) / 2], [f"GOOD\n{ng}", f"other\n{len(pools) - ng}"]
            )
            ax.tick_params(axis="y", length=0)
            ax.grid(False)
            enc = "AP" if mv in ("MOVIE1", "MOVIE4") else "PA"
            ax.set_title(f"{mv} ({enc})")
            seg = segments.build_segment_table(mv, NTR[mv])["segment"].to_numpy()
            ax2 = axs[1, k]
            for gname, color in (("GOOD", INK), ("other", MUTED)):
                rows = [i for i, p in enumerate(pools) if (p == "GOOD") == (gname == "GOOD")]
                ax2.plot(np.nanmean(val[rows], axis=0), color=color, lw=1.2, label=gname)
            edges = np.flatnonzero(np.diff(np.r_[0, (seg == "rest").astype(int), 0]))
            for a0, b0 in zip(edges[::2], edges[1::2], strict=True):
                ax2.axvspan(a0, b0, color=GRID, lw=0, zorder=0)
            ax2.set_ylim(0, 1)
            ax2.set_xlabel("TR (s)")
            if k == 0:
                ax2.set_ylabel("mean valid")
                ax2.legend(loc="lower left", ncol=2, fontsize=8)
        fig.colorbar(im, ax=axs[0, :], shrink=0.6, label="share of the TR's samples valid")
        return svg(fig, "Per-TR validity of every run, per movie")


def fig_trend(q: pl.DataFrame) -> str:
    pools = ("GOOD", "other usable", "offline rig")
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
        plot_step_hists(
            {p: q.filter(pl.col("pool") == p)["valid_slope"].to_numpy() for p in pools},
            colors=POOL_C,
            dashed=POOL_DASH,
            bins=np.linspace(-0.3, 0.3, 31),
            ax=axs[0],
            xlabel="change in valid share per 10 min",
            fmt="+.3f",
        )
        vline(axs[0], 0, "")
        d = {
            p: (
                q.filter(pl.col("pool") == p)["valid_last_quarter"]
                - q.filter(pl.col("pool") == p)["valid_first_quarter"]
            ).to_numpy()
            for p in pools
        }
        plot_step_hists(
            d,
            colors=POOL_C,
            dashed=POOL_DASH,
            bins=np.linspace(-0.6, 0.6, 31),
            ax=axs[1],
            xlabel="valid share, last quarter − first quarter",
            fmt="+.3f",
        )
        vline(axs[1], 0, "")
        return svg(fig, "Validity over the course of a run")


def fig_calibration(hcp: pl.DataFrame) -> str:
    h = hcp.filter(pl.col("usable").fill_null(False))
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.6), constrained_layout=True)
        ks = [0, 1, 2, 3]
        for j, (p, c) in enumerate((("GOOD", INK), ("other usable", MUTED))):
            g = h.filter(pl.col("pool") == p)
            n = g.height
            v = [g.filter(pl.col("n_calibrations").clip(0, 3) == k).height / n for k in ks]
            axs[0].bar(
                np.array(ks) + (j - 0.5) * 0.38, v, width=0.36, color=c, label=f"{p} (n = {n})"
            )
        axs[0].set_xticks(ks, ["0 (none\nin file)", "1", "2", "3+"])
        axs[0].set_ylabel("share of runs")
        axs[0].set_xlabel("calibrations in the recording")
        axs[0].grid(axis="x", visible=False)
        axs[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
        for p, c in (("other usable", MUTED), ("GOOD", INK)):
            g = h.filter((pl.col("pool") == p) & pl.col("cal_to_trial1_s").is_not_null())
            axs[1].scatter(
                g["cal_to_trial1_s"] / 60,
                g["r_ref"],
                s=10,
                color=c,
                edgecolors="white",
                linewidths=0.3,
                label=f"{p} (n = {g.height})",
            )
        axs[1].set_xscale("log")
        axs[1].xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20]))
        axs[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axs[1].xaxis.set_minor_formatter(NullFormatter())
        axs[1].set_xlabel("last calibration to movie start (min)")
        axs[1].set_ylabel("r with the offline median")
        axs[1].legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
        plot_step_hists(
            {
                p: h.filter(pl.col("pool") == p)["gain_ratio_yx"].to_numpy()
                for p in ("GOOD", "other usable")
            },
            colors=POOL_C,
            bins=np.linspace(0, 2.5, 26),
            ax=axs[2],
            xlabel="calibration gain ratio y / x",
        )
        return svg(fig, "Calibration records")


def fig_offset(q: pl.DataFrame) -> str:
    pools = ("GOOD", "other usable", "offline rig")
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 4, figsize=(15, 3.5), constrained_layout=True)
        h = q.filter(pl.col("pool") != "offline rig")
        for p, c in (("other usable", MUTED), ("GOOD", INK)):
            g = h.filter(pl.col("pool") == p)
            axs[0].scatter(
                g["offset_x_dva"],
                g["offset_y_dva"],
                s=9,
                color=c,
                edgecolors="white",
                linewidths=0.3,
                label=f"{p} (n = {g.height})",
            )
        axs[0].axhline(0, color=FAINT, lw=1)
        axs[0].axvline(0, color=FAINT, lw=1)
        axs[0].set_xlim(-6, 6)
        axs[0].set_ylim(-6, 6)
        axs[0].set_aspect("equal")
        axs[0].set_xlabel("median gaze x (dva from centre)")
        axs[0].set_ylabel("median gaze y (dva)")
        axs[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
        b = np.linspace(-3, 3, 31)
        plot_step_hists(
            {p: q.filter(pl.col("pool") == p)["rest_slope_x"].to_numpy() for p in pools},
            colors=POOL_C,
            dashed=POOL_DASH,
            bins=b,
            ax=axs[1],
            xlabel="rest-block drift x (dva / 10 min)",
            fmt="+.2f",
        )
        plot_step_hists(
            {p: q.filter(pl.col("pool") == p)["rest_slope_y"].to_numpy() for p in pools},
            colors=POOL_C,
            dashed=POOL_DASH,
            bins=b,
            ax=axs[2],
            xlabel="rest-block drift y (dva / 10 min)",
            fmt="+.2f",
        )
        plot_step_hists(
            {
                p: np.fmax(
                    q.filter(pl.col("pool") == p)["drift_range_x"].to_numpy(),
                    q.filter(pl.col("pool") == p)["drift_range_y"].to_numpy(),
                )
                for p in pools
            },
            colors=POOL_C,
            dashed=POOL_DASH,
            bins=np.linspace(0, 5, 26),
            ax=axs[3],
            xlabel="residual drift range, worse axis (dva)",
        )
        return svg(fig, "Offset and drift")


def fig_noise(q: pl.DataFrame) -> str:
    pools = ("GOOD", "other usable", "offline rig")
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.5), constrained_layout=True)
        b = np.linspace(0, 3.5, 36)
        for ax, ax_name in zip(axs[:2], ("x", "y"), strict=True):
            plot_step_hists(
                {p: q.filter(pl.col("pool") == p)[f"jitter_{ax_name}"].to_numpy() for p in pools},
                colors=POOL_C,
                dashed=POOL_DASH,
                bins=b,
                ax=ax,
                xlabel=f"jitter {ax_name}: median |TR-to-TR change| of the residual (dva)",
            )
        plot_step_hists(
            {p: q.filter(pl.col("pool") == p)["r_ref"].to_numpy() for p in pools},
            colors=POOL_C,
            dashed=POOL_DASH,
            bins=np.linspace(-0.2, 1, 25),
            ax=axs[2],
            xlabel="r with an independent median (mean of x, y)",
        )
        return svg(fig, "Noise and agreement")


def fig_predictors(q: pl.DataFrame) -> tuple[str, list[list[object]]]:
    h = q.filter(pl.col("pool").is_in(["GOOD", "other usable"]))
    feats = [
        ("frac_tr_valid", "TRs kept"),
        ("flicker_mean", "flicker"),
        ("edge_mean", "edge time"),
        ("missing_mean", "missing samples"),
        ("blink_mean", "blinks"),
        ("speed_mean", "speed"),
        ("jitter_x", "jitter x"),
        ("jitter_y", "jitter y"),
        ("drift_range_x", "residual drift x"),
        ("drift_range_y", "residual drift y"),
        ("rest_range_max", "rest-block range"),
        ("valid_slope", "validity trend"),
        ("n_calibrations", "calibrations"),
        ("cal_to_trial1_s", "cal. to movie"),
    ]
    vals, rows = {}, []
    for col, name in feats:
        row = {}
        for p, g in (("all usable", h), ("GOOD", h.filter(pl.col("pool") == "GOOD"))):
            s = g.select(col, "r_ref").drop_nulls()
            rho = float(spearmanr(s[col], s["r_ref"]).statistic) if s.height > 10 else np.nan
            row[p] = rho
        vals[name] = row
        rows.append([name, f"{row['all usable']:+.2f}", f"{row['GOOD']:+.2f}"])
    order = sorted(vals, key=lambda k: -abs(vals[k]["all usable"]))
    vals = {k: vals[k] for k in order}
    styles = {"all usable": {"color": MUTED, "s": 46}, "GOOD": {"color": INK, "s": 46}}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 0.8 + 0.36 * len(vals)), constrained_layout=True)
        ax.axvline(0, color=FAINT, lw=1)
        plot_dot_rows(
            vals, styles=styles, ax=ax, xlabel="Spearman ρ with r with the offline median (per run)"
        )
        ax.set_xlim(-0.8, 0.8)
        return svg(fig, "What predicts agreement"), rows


def fig_subjects(hcp: pl.DataFrame) -> str:
    per = hcp.group_by("subject").agg(
        (pl.col("pool") == "GOOD").sum().alias("good"),
        ((pl.col("pool") == "GOOD") & (pl.col("encoding") == "AP")).sum().alias("ap"),
        ((pl.col("pool") == "GOOD") & (pl.col("encoding") == "PA")).sum().alias("pa"),
    )
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True)
        k = np.arange(5)
        v = [per.filter(pl.col("good") == i).height for i in k]
        axs[0].bar(k, v, color=INK, width=0.6)
        for i, n in zip(k, v, strict=True):
            axs[0].text(i, n + 1, str(n), ha="center", fontsize=8.5, color=INK2)
        axs[0].set_xlabel("GOOD runs per subject (of 4)")
        axs[0].set_ylabel(f"subjects (n = {per.height})")
        axs[0].grid(axis="x", visible=False)
        m = np.zeros((3, 3), int)
        for a_, p_ in zip(per["ap"], per["pa"], strict=True):
            m[a_, p_] += 1
        axs[1].imshow(
            m, cmap=LinearSegmentedColormap.from_list("n", ["#ffffff", INK]), origin="lower"
        )
        for i in range(3):
            for j in range(3):
                axs[1].text(
                    j,
                    i,
                    str(m[i, j]),
                    ha="center",
                    va="center",
                    color="white" if m[i, j] > m.max() / 2 else INK,
                    fontsize=9,
                )
        axs[1].set_xticks(range(3))
        axs[1].set_yticks(range(3))
        axs[1].set_xlabel("GOOD PA runs (MOVIE2, MOVIE3)")
        axs[1].set_ylabel("GOOD AP runs (MOVIE1, MOVIE4)")
        axs[1].grid(False)
        return svg(fig, "GOOD runs per subject")


def fig_grid(grid: pl.DataFrame) -> str:
    v = grid.filter(pl.col("r_x").is_not_null())
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True)
        plot_step_hists(
            {"full-marker runs": np.fmin(v["r_x"], v["r_y"]).to_numpy()},
            colors={"full-marker runs": INK},
            bins=np.linspace(0.95, 1, 26),
            ax=axs[0],
            xlabel="r, gaze on fitted vs marker grid (worse axis)",
            fmt=".3f",
        )
        plot_step_hists(
            {"full-marker runs": v["p95_diff_dva"].to_numpy()},
            colors={"full-marker runs": INK},
            bins=np.linspace(0, 2.2, 23),
            ax=axs[1],
            xlabel="95th-percentile per-TR gaze difference (dva)",
        )
        return svg(fig, "Fitted TR grid against the markers")


def inventory(hcp: pl.DataFrame, off: pl.DataFrame) -> str:
    rows = []
    for mv in MOVIES:
        g = hcp.filter(pl.col("movie") == mv)
        rows.append(
            [
                mv,
                g["encoding"].drop_nulls().first(),
                g.height,
                g["subject"].n_unique(),
                g.filter(pl.col("sampling_rate_hz") == 1000).height,
                g.filter(pl.col("sampling_rate_hz") == 500).height,
                g.filter(pl.col("tr_grid") == "markers").height,
                g.filter(pl.col("tr_grid") == "fitted").height,
                g.filter(~pl.col("usable").fill_null(False)).height,
                g.filter(pl.col("cal_result") == "FAILED").height,
                off.filter(pl.col("movie") == mv).height,
            ]
        )
    return table(
        rows,
        [
            "movie",
            "PE",
            "runs",
            "subjects",
            "1000 Hz",
            "500 Hz (remote)",
            "markers",
            "fitted grid",
            "no grid",
            "cal. FAILED",
            "offline runs",
        ],
    )


def run_table(hcp: pl.DataFrame, a: pl.DataFrame) -> str:
    m = hcp.join(
        a.select(
            "subject",
            "movie",
            "valid_fraction",
            "flicker_fraction",
            "on_screen_fraction",
            "corr_to_normative_x",
            "corr_to_normative_y",
            "recovered_grading",
        ),
        on=["subject", "movie"],
        how="left",
    ).sort(["subject", "movie"])

    def f(v: object, d: int = 2) -> str:
        return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"

    rows = [
        [
            r["subject"],
            r["movie"],
            r["encoding"] or "",
            f"{int(r['sampling_rate_hz'] or 0)}",
            r["tr_grid"] or "",
            TIER_NAME.get(r["tier_final"] or "", "")
            + (" (rec.)" if r["recovered_grading"] else ""),
            "yes" if r["contributor"] else "",
            f(r["valid_fraction"]),
            f(r["flicker_fraction"]),
            f(r["on_screen_fraction"]),
            f(r["corr_to_normative_x"]),
            f(r["corr_to_normative_y"]),
            f(r["frac_tr_valid"]),
            f(r["flicker_mean"]),
            f(r["edge_mean"]),
            f(r["jitter_x"]),
            f(r["jitter_y"]),
            f(r["rest_range_max"]),
            f(r["r_ref"]),
            str(r["n_calibrations"] if r["n_calibrations"] is not None else ""),
        ]
        for r in m.iter_rows(named=True)
    ]
    head = [
        "subject",
        "movie",
        "PE",
        "Hz",
        "TR grid",
        "Stage-A tier",
        "contrib.",
        "A: valid",
        "A: flicker",
        "A: on-screen",
        "A: r x",
        "A: r y",
        "C: TRs kept",
        "C: flicker",
        "C: edge",
        "jitter x",
        "jitter y",
        "rest range",
        "r indep.",
        "cal.",
    ]
    return '<div class="scroll">' + table(rows, head, cls="kv runs sortable") + "</div>"


SORT_JS = """
document.querySelectorAll('table.sortable th').forEach((th,i)=>{th.style.cursor='pointer';
th.addEventListener('click',()=>{const tb=th.closest('table').tBodies[0];
const rows=[...tb.rows];const asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
rows.sort((a,b)=>{const x=a.cells[i].textContent,y=b.cells[i].textContent;
const nx=parseFloat(x),ny=parseFloat(y);
if(!isNaN(nx)&&!isNaN(ny))return asc?nx-ny:ny-nx;return asc?x.localeCompare(y):y.localeCompare(x)});
rows.forEach(r=>tb.appendChild(r))})});
"""

CSS = (
    "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1240px;margin:24px auto;"
    "padding:0 16px;color:#191919;background:#fff}h1{font-size:23px;margin-bottom:4px}"
    "h2{font-size:18px;margin-top:34px;border-top:1px solid #e7e7e7;padding-top:14px}"
    "h3{font-size:15px;margin:18px 0 6px}p,li{line-height:1.5;max-width:900px}"
    ".sub{color:#666}img.fig{max-width:100%;display:block;margin:8px 0}"
    "table.kv{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums;margin:8px 0}"
    "table.kv th,table.kv td{padding:3px 10px;border-bottom:1px solid #e7e7e7;text-align:left;vertical-align:top}"
    "table.kv th{font-weight:600;color:#666;position:sticky;top:0;background:#fff}"
    "table.wide td:nth-child(3){max-width:420px}"
    ".scroll{max-height:560px;overflow:auto;border:1px solid #e7e7e7}"
    "table.runs td{white-space:nowrap}"
    ".tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:14px 0}"
    ".tile{border:1px solid #e7e7e7;border-radius:6px;padding:10px 12px}"
    ".tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}"
    ".tile .k{font-size:13px;color:#191919;margin-top:2px}.tile .s{font-size:12px;color:#666;margin-top:3px}"
    ".note{background:#f6f6f6;border-left:3px solid #9c9c9c;padding:8px 12px;margin:10px 0}"
    "nav a{margin-right:14px;font-size:13.5px}"
)


def page() -> str:
    cfg = yaml.safe_load(QA_YAML.read_text())
    a = stage_a()
    q = quality()
    hcp = q.filter(pl.col("dataset") == "hcp")
    off = q.filter(pl.col("dataset") == "offline")
    grid = pl.read_csv(
        GEN / "gm" / "tr_grid_validation.tsv",
        separator="\t",
        schema_overrides=SUBJ,
        infer_schema_length=10000,
    )
    rasters = per_tr(hcp)

    good = hcp.filter(pl.col("pool") == "GOOD")
    usable = hcp.filter(pl.col("usable").fill_null(False))
    n_rec = int(((a["tier_original"] != "good") & (a["tier"] == "good")).sum())
    funnel_svg, funnel_rows = fig_funnel(a, hcp, cfg)
    pred_svg, _ = fig_predictors(q)
    gv = grid.filter(pl.col("r_x").is_not_null())
    med = lambda df, c: float(df[c].median())  # noqa: E731

    summary_rows = []
    for p in ("GOOD", "other usable", "rejected", "offline rig"):
        g = q.filter(pl.col("pool") == p)
        summary_rows.append(
            [
                p,
                g.height,
                g["subject"].n_unique(),
                f(med(g, "frac_tr_valid")),
                f(med(g, "removed_fraction_in_tr")),
                f(med(g, "flicker_mean")),
                f(med(g, "jitter_x")),
                f(med(g, "jitter_y")),
                f(med(g, "rest_range_max")),
                f(med(g, "r_ref")),
            ]
        )

    parts = [
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>EyeLink data quality</title><meta name='viewport' content='width=device-width,"
        f"initial-scale=1'><style>{CSS}</style></head><body>",
        "<h1>EyeLink data quality: every check we use</h1>",
        f"<p class='sub'>HCP 7T movie runs, in-scanner EyeLink; the offline replication rig "
        f"alongside as a reference. Built {time.strftime('%Y-%m-%d %H:%M')} from the existing QA "
        "tables (scripts/build_dash_eyelink_qa.py); thresholds read from configs/qa.yaml.</p>",
        "<nav><a href='#checks'>Checks</a><a href='#funnel'>Funnel</a><a href='#timing'>Timing</a>"
        "<a href='#stagea'>Stage A</a><a href='#cons'>Conservative clean</a>"
        "<a href='#run'>Over the run</a><a href='#cal'>Calibration</a><a href='#drift'>Offset and drift</a>"
        "<a href='#noise'>Noise and agreement</a><a href='#subj'>Subjects</a>"
        "<a href='#caveats'>Caveats</a><a href='#runs'>Every run</a></nav>",
        tiles(
            [
                (
                    str(hcp.height),
                    "in-scanner runs",
                    f"{hcp['subject'].n_unique()} subjects × 4 movies",
                ),
                (
                    str(usable.height),
                    "on a TR grid",
                    f"{hcp.filter(pl.col('tr_grid') == 'fitted').height} "
                    f"on a fitted grid; {hcp.height - usable.height} rejected",
                ),
                (
                    str(good.height),
                    "Stage-A GOOD runs",
                    f"{good['subject'].n_unique()} subjects; {n_rec} from the recovered grading",
                ),
                (
                    str(int(hcp["contributor"].fill_null(False).sum())),
                    "group-median contributors",
                    "GOOD and ≥ 25% of TRs kept",
                ),
                (
                    pct(med(good, "frac_tr_valid")),
                    "TRs kept, GOOD (median)",
                    f"other usable {pct(med(hcp.filter(pl.col('pool') == 'other usable'), 'frac_tr_valid'))}; "
                    f"offline {pct(med(off, 'frac_tr_valid'))}",
                ),
                (
                    f"{med(good, 'r_ref'):.2f}",
                    "r with offline median, GOOD",
                    f"other usable {med(hcp.filter(pl.col('pool') == 'other usable'), 'r_ref'):.2f}",
                ),
            ]
        ),
        "<h2 id='checks'>The checks</h2>",
        "<p>Two cleaners grade the same recordings. <b>Stage A</b> (June) decides the tier of a "
        "run: it masks blinks and flicker, interpolates short gaps, applies four gates and then "
        "asks how well the run follows the offline group mean C̄. The <b>conservative clean</b> "
        "(December, for the group-median labels) removes samples without interpolating and keeps "
        "a TR only if most of its samples survive; flicker is only reported. The <b>quality "
        "report</b> describes each run (calibration, drift, noise) without gating it. 'Runs "
        "failing' counts in-scanner runs; Stage-A gates overlap.</p>",
        sec_checks(cfg, a, hcp, grid),
        "<h3>Per pool (medians over runs)</h3>",
        table(
            summary_rows,
            [
                "pool",
                "runs",
                "subjects",
                "TRs kept",
                "samples removed",
                "flicker",
                "jitter x",
                "jitter y",
                "rest-block range (dva)",
                "r independent",
            ],
        ),
        "<p class='sub'>Pools: GOOD = Stage-A GOOD tier; other usable = on a TR grid, not GOOD; "
        "rejected = no usable TR grid; offline rig = the offline replication (its r is with the "
        "in-scanner GOOD median; in-scanner runs are scored against the offline median).</p>",
        "<h2 id='funnel'>How many runs survive each check</h2>",
        funnel_svg,
        table(funnel_rows, ["after", "runs", "subjects", "AP", "PA"]),
        "<p>The valid-fraction gate removes most runs. That fraction is counted after the flicker "
        "mask (decision ★2 flagged the mask as probably too aggressive), so it measures flicker "
        "as much as tracking loss.</p>",
        "<h2 id='timing'>Recordings and timing</h2>",
        inventory(hcp, off),
        f"<p>{hcp.filter(pl.col('tr_grid') == 'fitted').height} runs carry only the first TRIALID "
        "marker (or lose markers part-way) and get a TR grid fitted at the median EyeLink TR "
        "(1000.058 ms). Fitting the grid on the "
        f"{gv.height} full-marker runs instead of using their markers changes little: per-TR gaze "
        f"r ≥ {float(np.fmin(gv['r_x'], gv['r_y']).min()):.3f} on every run with enough valid TRs "
        f"to score ({int(np.isfinite(np.fmin(gv['r_x'], gv['r_y']).to_numpy()).sum())}; median "
        f"{float(np.nanmedian(np.fmin(gv['r_x'].to_numpy(), gv['r_y'].to_numpy()))):.3f}), median difference "
        f"{med(gv, 'median_diff_dva'):.3f} dva, and the same TR validity on "
        f"{pct(med(gv, 'validity_agree'))} of TRs (median). The markers are rounded to the 60 Hz "
        "display frame, so they carry ±17–33 ms of jitter anyway.</p>",
        fig_grid(grid),
        "<h2 id='stagea'>Stage A: gates and tiers</h2>",
        "<p>Every graded in-scanner run, by its final tier (the recovered grading counts for the "
        "500 Hz and single-marker runs the June parser could not read). Dotted lines: the "
        "thresholds.</p>",
        fig_stage_a(a, cfg),
        "<p>The tier then comes from r with the offline C̄ on both axes. The vertical axis is the "
        "limiter: every usable-with-care run passes on x and fails on y (decision ★4).</p>",
        fig_corr(a, cfg),
        "<h2 id='cons'>Conservative clean: what is removed, what is kept</h2>",
        fig_removal(q),
        fig_kept(q, cfg),
        "<h3>Every TR of every usable run</h3>",
        "<p>One row per run (GOOD on top, then the rest, each sorted by TRs kept); dark = all "
        "samples valid. Below: the mean over runs, rest blocks shaded.</p>",
        fig_raster(rasters),
        "<h2 id='run'>Over the course of a run</h2>",
        "<p>Does tracking get worse as the run goes on? Slope of the per-TR valid share, and last "
        "quarter minus first quarter.</p>",
        fig_trend(q),
        "<h2 id='cal'>Calibration</h2>",
        f"<p>EyeLink's own calibration record, from the .asc header: "
        f"{hcp.filter(pl.col('cal_type') == 'HV5').height} runs used a 5-point (HV5) calibration; "
        f"{hcp.filter(pl.col('cal_result') == 'GOOD').height} report GOOD, "
        f"{hcp.filter(pl.col('cal_result') == 'FAILED').height} FAILED, and "
        f"{hcp.filter(pl.col('n_calibrations') == 0).height} files hold no calibration record. "
        f"Only {good.filter(pl.col('n_calibrations') == 0).height} of those are GOOD runs. "
        "The time since calibration hardly predicts agreement.</p>",
        fig_calibration(hcp),
        "<h2 id='drift'>Offset and drift</h2>",
        "<p>Offset: the run's median gaze against the screen centre (calibration bias; removed by "
        "per-run centring). Rest-block drift: where gaze rests on the blank screen, block by "
        "block, as a slope over the run. Residual drift: the centred run minus the group median, "
        "smoothed over 2 min.</p>",
        fig_offset(q),
        "<h2 id='noise'>Noise and agreement</h2>",
        "<p>Jitter is the TR-to-TR change of the residual (fast noise the others do not share). "
        "Agreement is r with a median the run did not help build.</p>",
        fig_noise(q),
        "<h3>What predicts agreement</h3>",
        "<p>Rank correlation of each per-run measure with that agreement, over all usable "
        "in-scanner runs and over GOOD runs only (GOOD is selected on agreement, so its range is "
        "narrow).</p>",
        pred_svg,
        "<h2 id='subj'>Subjects</h2>",
        fig_subjects(hcp),
        "<h2 id='caveats'>Caveats and open calls</h2>",
        "<ul>"
        "<li><b>Flicker (★2).</b> The Stage-A mask removes a large share of samples and drives the "
        "valid-fraction gate; its three thresholds were calibrated on about two runs. The "
        "conservative clean only reports it.</li>"
        "<li><b>y threshold (★4).</b> GOOD needs r ≥ 0.5 on both axes; vertical is noisier, so a "
        "lower y bar would grow the pool.</li>"
        "<li><b>Circularity.</b> GOOD is selected on r with the offline C̄, so GOOD's agreement "
        "with the offline median is inflated; the other pools are not selected on it.</li>"
        "<li><b>Recovered runs (★★16).</b> The 500 Hz remote-mode and single-marker runs were "
        "graded later with the same thresholds; the fitted grid relies on the fixed EyeLink "
        "clock.</li>"
        "<li><b>Not validated in the files.</b> No EyeLink VALIDATE records exist, so accuracy "
        "after calibration is unknown; the offset is the nearest proxy.</li>"
        "<li><b>Thresholds (10).</b> valid ≥ 0.70, on-screen ≥ 0.85, interp ≤ 0.30, clock 5 ms "
        "come from the plan, not tuned to this data.</li>"
        "</ul>",
        "<h2 id='runs'>Every run</h2>",
        "<p>Click a column to sort. A: Stage-A metrics; C: conservative clean; (rec.): graded by "
        "the recovered pass.</p>",
        run_table(hcp, a),
        f"<script>{SORT_JS}</script></body></html>",
    ]
    return "".join(parts)


def f(v: float, d: int = 2) -> str:
    return "" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page())
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
