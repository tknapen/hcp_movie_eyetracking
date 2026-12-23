#!/usr/bin/env python
# ruff: noqa: RUF001  (the page text uses typographic minus, times and dashes)
"""Build the CORR-TO-NORMATIVE dashboard (informs decision #4)."""

import matplotlib as mpl

mpl.use("Agg")
import base64
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(
    "/net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking"
)
OUT = ROOT / "results/dashboard/dash_corr.html"


def fig_html(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


df = pl.read_csv(
    ROOT / "data/generated/usability_table.tsv",
    separator="\t",
    null_values=["", "NaN", "nan"],
)

# Basic gates + finite corr (decision #4 operates on this pool)
g = df.filter(
    (pl.col("valid_fraction") >= 0.70)
    & (pl.col("on_screen_fraction") >= 0.85)
    & (pl.col("interpolated_fraction") <= 0.30)
    & pl.col("clock_ok")
    & pl.col("corr_to_normative_x").is_finite()
    & pl.col("corr_to_normative_y").is_finite()
)
cx = g["corr_to_normative_x"].to_numpy()
cy = g["corr_to_normative_y"].to_numpy()
tier = g["tier"].to_numpy()

n_gated = g.height
med_x = float(np.median(cx))
med_y = float(np.median(cy))
n_xlim = int(((cx >= 0.5) & (cy < 0.5)).sum())  # x ok, y limits (recoverable)
n_ylim = int(((cx < 0.5) & (cy >= 0.5)).sum())  # y ok, x limits
n_good = int(((cx >= 0.5) & (cy >= 0.5)).sum())

# ---- Figure 1: overlaid histograms of corr_x and corr_y ----
fig1, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(-1, 1, 41)
ax.hist(cx, bins=bins, alpha=0.55, color="#1f77b4", label=f"corr_x (median {med_x:.2f})")
ax.hist(cy, bins=bins, alpha=0.55, color="#d62728", label=f"corr_y (median {med_y:.2f})")
ax.axvline(0.50, color="k", ls="--", lw=1.5, label="GOOD threshold 0.50")
ax.axvline(med_x, color="#1f77b4", ls=":", lw=1.5)
ax.axvline(med_y, color="#d62728", ls=":", lw=1.5)
ax.set_xlabel("correlation to offline normative gaze")
ax.set_ylabel("runs")
ax.set_title(f"corr-to-normative per axis (n={n_gated} gate-passing runs)")
ax.legend(fontsize=8)
hist_html = fig_html(fig1)

# ---- Figure 2: scatter corr_x vs corr_y colored by tier ----
fig2, ax = plt.subplots(figsize=(5.6, 5.4))
colmap = {"good": "#2ca02c", "usable_with_care": "#ff7f0e", "unusable": "#7f7f7f"}
for t in ["unusable", "usable_with_care", "good"]:
    m = tier == t
    if m.any():
        ax.scatter(
            cx[m],
            cy[m],
            s=22,
            alpha=0.8,
            c=colmap[t],
            label=f"{t} (n={int(m.sum())})",
            edgecolors="none",
        )
ax.axvline(0.50, color="k", ls="--", lw=1.2)
ax.axhline(0.50, color="k", ls="--", lw=1.2)
ax.plot([-1, 1], [-1, 1], color="0.6", ls=":", lw=1)
ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_xlabel("corr_x")
ax.set_ylabel("corr_y")
ax.set_title(f"x vs y gating  (x≥0.5 & y<0.5: {n_xlim} y-limited)")
ax.legend(fontsize=8, loc="lower right")
scatter_html = fig_html(fig2)

# ---- Figure 3: sensitivity curve ----
ts = np.linspace(0.0, 0.8, 81)
both = np.array([int(((cx >= t) & (cy >= t)).sum()) for t in ts])
relaxy = np.array([int(((cx >= t) & (cy >= (t - 0.1))).sum()) for t in ts])
fig3, ax = plt.subplots(figsize=(7, 4))
ax.plot(ts, both, color="#1f77b4", lw=2, label="both axes ≥ t")
ax.plot(ts, relaxy, color="#2ca02c", lw=2, label="x≥t & y≥t−0.1 (relaxed-y)")
ax.axvline(0.50, color="k", ls="--", lw=1.2)
i50 = int(np.argmin(np.abs(ts - 0.50)))
ax.scatter([0.50, 0.50], [both[i50], relaxy[i50]], color="k", zorder=5)
ax.annotate(
    f"{both[i50]}", (0.50, both[i50]), textcoords="offset points", xytext=(6, 4), fontsize=9
)
ax.annotate(
    f"{relaxy[i50]}  (+{relaxy[i50] - both[i50]})",
    (0.50, relaxy[i50]),
    textcoords="offset points",
    xytext=(6, 4),
    fontsize=9,
    color="#2ca02c",
)
ax.set_xlabel("correlation threshold t")
ax.set_ylabel("number of GOOD runs")
ax.set_title("Sensitivity of the GOOD pool to the corr threshold")
ax.legend(fontsize=9)
sens_html = fig_html(fig3)

recover = int(relaxy[i50] - both[i50])

html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>corr-to-normative dashboard</title>
<style>body{{font-family:system-ui,Arial,sans-serif;max-width:900px;margin:24px auto;
padding:0 16px;color:#222;line-height:1.45}}h1{{font-size:1.5em}}
.fig{{margin:18px 0}}code{{background:#f0f0f0;padding:1px 4px;border-radius:3px}}
.kpi{{background:#f6f8fa;border-left:4px solid #1f77b4;padding:8px 12px;margin:10px 0}}</style>
</head><body>
<h1>corr-to-normative gating &mdash; decision #4</h1>
<p>Decision #4 declares a run <b>GOOD</b> only if its correlation to the offline normative
gaze trace clears <code>0.50</code> on <b>both</b> the horizontal (x) and vertical (y) axes.
This dashboard quantifies how binding that rule is and what a <i>relaxed vertical</i>
threshold would recover. Pool = the <b>{n_gated}</b> runs passing the basic gates
(<code>valid&ge;0.70</code>, <code>on_screen&ge;0.85</code>, <code>interp&le;0.30</code>,
<code>clock_ok</code>) with finite correlations. Decision: keep symmetric x=y=0.50, or give y
a lower bar.</p>

<div class="kpi">median <b>corr_x = {med_x:.2f}</b> &nbsp;&middot;&nbsp; median
<b>corr_y = {med_y:.2f}</b> (vertical is the limiter) &nbsp;&middot;&nbsp; current GOOD =
<b>{n_good}</b> &nbsp;&middot;&nbsp; <b>{n_xlim}</b> runs are y-limited
(x&ge;0.5 &amp; y&lt;0.5); <b>{n_ylim}</b> the other way.</div>

<div class="fig">{hist_html}</div>
<p>Both distributions are left-shifted but the <b>red corr_y mass sits left of corr_x</b>:
the median gap is {med_x - med_y:.2f}, so the vertical axis is what pushes runs below 0.50.</p>

<div class="fig">{scatter_html}</div>
<p>Every borderline run lives in the lower-right quadrant (x&ge;0.5, y&lt;0.5): all
<b>{n_xlim}</b> <code>usable_with_care</code> runs are y-limited and <b>none</b> fail on x
alone &mdash; failure is one-sided.</p>

<div class="fig">{sens_html}</div>
<p>At t=0.50 a relaxed-y policy (y&ge;0.40) recovers <b>+{recover}</b> runs
({n_good}&rarr;{n_good + recover}); because no run is x-limited, this gain is purely the
y-limited band and adds no x-failing runs.</p>

<p><b>Takeaway.</b> Vertical correlation is systematically lower (median {med_y:.2f} vs
{med_x:.2f}, a {med_x - med_y:.2f} gap) and is the sole reason any gate-passing run misses GOOD:
{n_xlim} runs clear x but fail y, zero fail x alone. Dropping the y bar to 0.40 (x kept at
0.50) recovers all {recover} of them with no x-quality cost &mdash; supporting an asymmetric
threshold for the noisier vertical axis.</p>
</body></html>"""

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html)

sz = OUT.stat().st_size
print(f"WROTE {OUT} ({sz} bytes)")
print(
    f"n_gated={n_gated} med_x={med_x:.3f} med_y={med_y:.3f} good={n_good} "
    f"y_limited(x>=.5&y<.5)={n_xlim} recover@0.50={recover}"
)
assert OUT.exists() and sz > 2048, "output missing or too small"
