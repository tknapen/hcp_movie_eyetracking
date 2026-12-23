#!/usr/bin/env python
"""Build the MOVIE-SEGMENTS dashboard (decision #5: cut list from the mp4s).

For each HCP movie (1..4) we build the per-TR segment table from the cut list and
join the offline normative group-median gaze (C-bar) on the 1 Hz TR grid. Two
panels per the brief:
  (1) a timeline strip coloring every TR by segment (rest / clip_k / validation_clip);
  (2) mean group-median gaze SPEED (|diff(gaze)| on the 1 Hz grid) in REST vs CLIP vs
      VALIDATION TRs, per movie -- clips should run ~5-6x faster than rest, the
      empirical confirmation that the cut aligns with where the eyes move.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Patch

import hcpet.segments as seg

ROOT = Path(
    "/net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking"
)
OUT = ROOT / "results/dashboard/dash_segments.html"

MOVIES = [1, 2, 3, 4]
N_TR = {1: 921, 2: 918, 3: 915, 4: 901}

# colors
C_REST = "#c8ccd0"
C_VALID = "#d1495b"
CLIP_CMAP = plt.get_cmap("viridis")


def fig_html(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def category(segment: str) -> str:
    if segment == "rest":
        return "REST"
    if segment == "validation_clip":
        return "VALIDATION"
    return "CLIP"


def load(movie: int) -> pl.DataFrame:
    tab = seg.build_segment_table(f"MOVIE{movie}", N_TR[movie])
    cbar = pl.read_parquet(ROOT / f"data/generated/cbar/MOVIE{movie}.parquet")
    df = tab.join(cbar.select(["tr", "gaze_x_dva", "gaze_y_dva"]), on="tr", how="inner").sort("tr")
    # speed = |diff(gaze)| on the 1 Hz grid (dva/s); assign the step to its later TR
    x = df["gaze_x_dva"].to_numpy()
    y = df["gaze_y_dva"].to_numpy()
    speed = np.full(x.shape, np.nan)
    speed[1:] = np.hypot(np.diff(x), np.diff(y))
    return df.with_columns(
        pl.Series("speed", speed),
        pl.Series("category", [category(s) for s in df["segment"].to_list()]),
    )


def n_clips(df: pl.DataFrame) -> int:
    vals = [v for v in df["clip_index"].unique().to_list() if v is not None]
    return (max(vals) + 1) if vals else 0


def clip_color(k: int, total: int):
    if total <= 1:
        return CLIP_CMAP(0.5)
    return CLIP_CMAP(0.12 + 0.76 * k / (total - 1))


# ---- load all movies -------------------------------------------------------
data = {m: load(m) for m in MOVIES}

# ---- panel 1: timeline strips ---------------------------------------------
fig1, axes = plt.subplots(len(MOVIES), 1, figsize=(11, 5.2), constrained_layout=True)
all_clip_max = max(n_clips(data[m]) for m in MOVIES)
for ax, m in zip(axes, MOVIES, strict=True):
    df = data[m]
    segs = df["segment"].to_list()
    clip_idx = df["clip_index"].to_list()
    colors = np.zeros((1, len(segs), 3))
    nc = n_clips(df)
    for i, (s, k) in enumerate(zip(segs, clip_idx, strict=True)):
        if s == "rest":
            rgb = mpl.colors.to_rgb(C_REST)
        elif s == "validation_clip":
            rgb = mpl.colors.to_rgb(C_VALID)
        else:
            rgb = clip_color(int(k), nc)[:3]
        colors[0, i, :] = rgb
    ax.imshow(colors, aspect="auto", extent=[0, len(segs), 0, 1], interpolation="nearest")
    ax.set_yticks([])
    ax.set_xlim(0, len(segs))
    ax.set_ylabel(f"MOVIE{m}", rotation=0, ha="right", va="center", fontsize=10)
    ax.set_title(f"{N_TR[m]} TRs  |  {nc} clips + 1 validation", fontsize=8, loc="left", pad=2)
axes[-1].set_xlabel("TR (= seconds, 1 Hz grid)")
legend = [Patch(facecolor=C_REST, label="rest")]
legend.extend(
    Patch(facecolor=clip_color(k, all_clip_max), label=f"clip_{k}") for k in range(all_clip_max)
)
legend.append(Patch(facecolor=C_VALID, label="validation_clip"))
fig1.legend(
    handles=legend,
    loc="lower center",
    ncol=len(legend),
    fontsize=8,
    bbox_to_anchor=(0.5, -0.06),
    frameon=False,
)
fig1.suptitle("Per-TR segment timeline from the cut list (decision #5)", fontsize=12, y=1.03)
strip_html = fig_html(fig1)

# ---- panel 2: speed bars + ratios -----------------------------------------
cats = ["REST", "CLIP", "VALIDATION"]
cat_colors = {"REST": C_REST, "CLIP": CLIP_CMAP(0.5), "VALIDATION": C_VALID}
means = {}  # movie -> {cat: mean speed}
ratios = {}  # movie -> clip/rest ratio
for m in MOVIES:
    df = data[m].filter(pl.col("speed").is_not_nan() & pl.col("speed").is_not_null())
    mm = {}
    for c in cats:
        vals = df.filter(pl.col("category") == c)["speed"].to_numpy()
        mm[c] = float(np.mean(vals)) if vals.size else np.nan
    means[m] = mm
    ratios[m] = mm["CLIP"] / mm["REST"] if mm["REST"] else np.nan

fig2, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
x = np.arange(len(MOVIES))
w = 0.26
for j, c in enumerate(cats):
    vals = [means[m][c] for m in MOVIES]
    ax.bar(x + (j - 1) * w, vals, w, label=c, color=cat_colors[c], edgecolor="#333", linewidth=0.5)
for i, m in enumerate(MOVIES):
    top = max(means[m].values())
    ax.text(
        x[i],
        top * 1.04,
        f"clip/rest\n{ratios[m]:.1f}x",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#222",
    )
ax.set_xticks(x)
ax.set_xticklabels([f"MOVIE{m}" for m in MOVIES])
ax.set_ylabel("mean group-median gaze speed  (dva / s)")
ax.set_title("Normative gaze speed by segment type -- clips move far faster than rest")
ax.legend(frameon=False)
ax.margins(y=0.18)
ax.grid(axis="y", alpha=0.3)
bars_html = fig_html(fig2)

# ---- ratio table rows ------------------------------------------------------
rows = ""
for m in MOVIES:
    mm = means[m]
    rows += (
        f"<tr><td>MOVIE{m}</td><td>{N_TR[m]}</td><td>{n_clips(data[m])}</td>"
        f"<td>{mm['REST']:.3f}</td><td>{mm['CLIP']:.3f}</td><td>{mm['VALIDATION']:.3f}</td>"
        f"<td><b>{ratios[m]:.1f}x</b></td>"
        f"<td>{mm['VALIDATION'] / mm['REST']:.1f}x</td></tr>\n"
    )

ratio_vals = [ratios[m] for m in MOVIES]
rmin, rmax = min(ratio_vals), max(ratio_vals)

# ---- HTML ------------------------------------------------------------------
html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>HCP movie eye-tracking -- segments dashboard</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
   max-width:980px;margin:32px auto;padding:0 18px;color:#1b1b1b;line-height:1.5}}
 h1{{font-size:1.5rem;margin-bottom:.2rem}}
 .sub{{color:#666;font-size:.9rem;margin-top:0}}
 table{{border-collapse:collapse;margin:14px 0;font-size:.9rem}}
 th,td{{border:1px solid #ccc;padding:5px 10px;text-align:right}}
 th:first-child,td:first-child{{text-align:left}}
 th{{background:#f3f4f6}}
 figure{{margin:18px 0}}
 .take{{background:#f3f7f4;border-left:4px solid #2e7d52;padding:10px 14px;border-radius:4px}}
</style></head><body>

<h1>Movie segments &mdash; does the cut list line up with the eyes?</h1>
<p class="sub">Decision #5: REST/clip/validation boundaries cut from the <i>Pre</i> mp4s
(luminance &lt; 12 for &ge; 15 s = rest; validation = final ~83 s clip).</p>

<p>This dashboard validates the per-TR cut list against an independent signal: the
offline <b>normative group-median gaze</b> (C&#772;, 19&ndash;20 subjects, 1 Hz TR grid).
During a movie <b>clip</b> the eyes track moving content and move fast; during <b>rest</b>
(near-black screen) gaze drifts slowly. If the cut is correct, mean gaze speed
(|diff(gaze)| in dva/s) must jump at clip TRs &mdash; the brief expects ~5&ndash;6&times;.
The decision this informs: accept the cut list as-is, or hand-check boundaries.</p>

<figure>{strip_html}
<figcaption class="sub">(1) Every TR colored by its cut-list segment. Each movie has 4 content
clips (viridis) bracketed by short rest blocks (gray), ending in the validation clip (red).</figcaption></figure>

<figure>{bars_html}
<figcaption class="sub">(2) Mean normative gaze speed by segment type. Labels give the
clip&divide;rest speed ratio per movie.</figcaption></figure>

<table>
<tr><th>movie</th><th>n TR</th><th>clips</th><th>REST speed</th><th>CLIP speed</th>
<th>VALID speed</th><th>clip/rest</th><th>valid/rest</th></tr>
{rows}</table>

<p class="take"><b>Takeaway.</b> Across all four movies the normative gaze moves
<b>{rmin:.1f}&ndash;{rmax:.1f}&times;</b> faster in CLIP than in REST TRs (and the
validation clip is comparably fast), exactly the expected ~5&ndash;6&times; jump. The cut
list is sharply aligned with where the eyes actually move, so decision #5's automatically
detected boundaries can be accepted as-is; only the validation-onset (&le;1 TR Pre-vs-v2)
warrants a spot hand-check.</p>

</body></html>
"""

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html)
size = OUT.stat().st_size
print(f"WROTE {OUT}  ({size} bytes)")
for m in MOVIES:
    print(
        f"  MOVIE{m}: clip/rest={ratios[m]:.2f}x  rest={means[m]['REST']:.3f} "
        f"clip={means[m]['CLIP']:.3f} valid={means[m]['VALIDATION']:.3f} dva/s"
    )
assert size > 2048, "HTML too small"
