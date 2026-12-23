#!/usr/bin/env python
# ruff: noqa: RUF001  (the page text uses typographic minus, times and dashes)
"""Build the flagship SUBJECT OVERVIEW dashboard (self-contained HTML)."""

import base64
import html
import io
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = Path(
    "/net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking"
)
DASH = ROOT / "results" / "dashboard"
OUT = DASH / "overview.html"


def fig_html(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


# ---------- load ----------
sub = pl.read_csv(DASH / "subject_overview.csv")
run = pl.read_csv(DASH / "run_table.csv")

# report file index: (subject, movie) -> basename
reports = {}
for f in (DASH / "reports").glob("report_*.html"):
    base = f.name
    parts = base[:-5].split("_")  # report, subj, 7T, tfMRI, MOVIEx, dir
    reports[(parts[1], parts[4])] = base

# per-subject eyeball dashboard links (relative to overview.html)
links = {}
ed = run.filter(pl.col("eyeball_dash")).select(["subject", "movie"])
for r in ed.sort(["subject", "movie"]).iter_rows(named=True):
    key = (str(r["subject"]), r["movie"])
    if key in reports:
        links.setdefault(str(r["subject"]), []).append((r["movie"], "reports/" + reports[key]))

# numpy views
n_good = sub["n_good"].to_numpy()
n_usable = sub["n_usable"].to_numpy()
mean_eyefrac = sub["mean_eyefrac"].to_numpy()
corr_x = sub["corr_x"].to_numpy()
corr_y = sub["corr_y"].to_numpy()

n_subj = sub.height
n_run = run.height
n_with_good = int((n_good >= 1).sum())
n_eyeball_subj = len(links)
n_eyeball_runs = int(run.filter(pl.col("eyeball_dash")).height)
med_cx = float(np.nanmedian(corr_x))
med_cy = float(np.nanmedian(corr_y))

# ---------- figures ----------
GREEN, AMBER, RED = "#2e7d32", "#ef6c00", "#c62828"

# (1) histogram of n_good per subject
f1, a1 = plt.subplots(figsize=(5.2, 3.4))
vals, counts = np.unique(n_good, return_counts=True)
bars = a1.bar(vals, counts, color="#37474f", edgecolor="white")
bars[0].set_color(RED)  # n_good == 0
for b, c in zip(bars, counts, strict=True):
    a1.text(b.get_x() + b.get_width() / 2, c + 1, str(c), ha="center", fontsize=9)
a1.set_xlabel("# GOOD runs per subject")
a1.set_ylabel("# subjects")
a1.set_title(f"Good-run yield  ({n_with_good}/{n_subj} subjects have ≥1 good run)")
a1.set_xticks(vals)
a1.spines[["top", "right"]].set_visible(False)
fig1 = fig_html(f1)

# (2) scatter mean_eyefrac vs corr_y colored by n_good
f2, a2 = plt.subplots(figsize=(5.6, 3.8))
sc = a2.scatter(
    mean_eyefrac,
    corr_y,
    c=n_good,
    cmap="viridis",
    s=34,
    edgecolor="k",
    linewidth=0.3,
    vmin=0,
    vmax=4,
)
a2.axhline(0.5, color=RED, ls="--", lw=1)
a2.text(a2.get_xlim()[0], 0.51, " corr_y = 0.50 GOOD gate", color=RED, fontsize=8, va="bottom")
a2.set_xlabel("mean eye-fraction across runs (%)")
a2.set_ylabel("corr_y (gaze vs normative, vertical)")
a2.set_title("Eye-track presence vs vertical normative agreement")
cb = f2.colorbar(sc, ax=a2)
cb.set_label("# good runs")
a2.spines[["top", "right"]].set_visible(False)
fig2 = fig_html(f2)

# (3) corr_x vs corr_y scatter, one point per subject
f3, a3 = plt.subplots(figsize=(4.8, 4.6))
a3.scatter(
    corr_x, corr_y, c=n_good, cmap="viridis", s=34, edgecolor="k", linewidth=0.3, vmin=0, vmax=4
)
lim = [0.0, 0.8]
a3.plot(lim, lim, color="#9e9e9e", ls=":", lw=1, label="y = x")
a3.axvline(0.5, color=RED, ls="--", lw=0.8)
a3.axhline(0.5, color=RED, ls="--", lw=0.8)
a3.set_xlim(lim)
a3.set_ylim(lim)
a3.set_xlabel("corr_x (horizontal)")
a3.set_ylabel("corr_y (vertical)")
a3.set_title(f"Normative agreement per subject\nmedian corr_x={med_cx:.2f} > corr_y={med_cy:.2f}")
a3.legend(loc="lower right", fontsize=8)
a3.spines[["top", "right"]].set_visible(False)
fig3 = fig_html(f3)


# ---------- sortable table ----------
def fmt(v, n_dash_runs):
    if v is None:
        return ""
    try:
        if v != v:  # NaN
            return ""
    except Exception:
        pass
    return f"{v:.{n_dash_runs}f}"


def tier_of(g, u):
    if g >= 1:
        return ("good", "tier-good")
    if u >= 1:
        return ("usable_with_care", "tier-care")
    return ("unusable", "tier-bad")


def corr_cls(v):
    if v is None or (isinstance(v, float) and v != v):
        return "cnull"
    return "ok" if v >= 0.5 else "lo"


# sort by n_good desc (stable, then mean_eyefrac desc)
order = sub.with_row_index().sort(["n_good", "mean_eyefrac"], descending=[True, True])

rows_html = []
for r in order.iter_rows(named=True):
    s = str(r["subject"])
    g, u = r["n_good"], r["n_usable"]
    tname, tcls = tier_of(g, u)
    # eyeball links cell
    if s in links:
        lk = " ".join(
            f'<a href="{html.escape(p)}" target="_blank">{m} eyeball dashboard</a>'
            for m, p in links[s]
        )
        n_dash = len(links[s])
    else:
        lk = '<span class="muted">–</span>'
        n_dash = 0

    def td(val, n_dash_runs, cls=""):
        txt = fmt(val, n_dash_runs)
        sortv = "-1e9" if txt == "" else txt
        c = f' class="{cls}"' if cls else ""
        return f'<td{c} data-sort="{sortv}">{txt}</td>'

    cells = [
        f'<td data-sort="{s}">{s}</td>',
        f'<td data-sort="{r["n_runs"]}">{r["n_runs"]}</td>',
        td(r["mean_eyefrac"], 1),
        f'<td class="{tcls}" data-sort="{g}" title="{tname}">{g}</td>',
        f'<td data-sort="{u}">{u}</td>',
        td(r["corr_x"], 2, corr_cls(r["corr_x"])),
        td(r["corr_y"], 2, corr_cls(r["corr_y"])),
        td(r["flicker"], 2),
        td(r["valid"], 2),
        f'<td class="links" data-sort="{n_dash}">{lk}</td>',
    ]
    rows_html.append("<tr>" + "".join(cells) + "</tr>")

headers = [
    "subject",
    "n_runs",
    "mean_eyefrac",
    "n_good",
    "n_usable",
    "corr_x",
    "corr_y",
    "flicker",
    "valid",
    "eyeball dashboards",
]
head_html = "".join(
    f'<th onclick="sortTable({i})">{h} <span class="ar"></span></th>' for i, h in enumerate(headers)
)

# ---------- assemble ----------
page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>HCP movie eye-tracking — Subject overview</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
   margin:24px 32px;color:#1a1a1a;max-width:1200px}}
 h1{{margin-bottom:2px}}
 p{{line-height:1.5;max-width:900px}}
 .figs{{display:flex;flex-wrap:wrap;gap:18px;align-items:flex-start;margin:14px 0 8px}}
 table{{border-collapse:collapse;font-size:13px;margin-top:8px}}
 th,td{{border:1px solid #d9d9d9;padding:4px 8px;text-align:right}}
 th{{background:#263238;color:#fff;cursor:pointer;position:sticky;top:0;white-space:nowrap;user-select:none}}
 th:hover{{background:#37474f}}
 td:first-child,th:first-child{{text-align:left;font-weight:600}}
 td.links{{text-align:left}}
 tr:nth-child(even){{background:#fafafa}}
 .tier-good{{background:#c8e6c9;font-weight:700}}
 .tier-care{{background:#ffe0b2;font-weight:700}}
 .tier-bad{{background:#ffcdd2}}
 .ok{{color:#2e7d32}} .lo{{color:#c62828}} .cnull{{color:#bbb}}
 .muted{{color:#bbb}} .links a{{color:#1565c0;margin-right:8px;white-space:nowrap}}
 .ar{{font-size:10px;color:#90a4ae}}
 .legend span{{display:inline-block;padding:2px 7px;border-radius:3px;margin-right:8px;font-size:12px}}
</style></head><body>

<h1>HCP movie eye-tracking — Subject overview</h1>
<p><b>What this is.</b> The flagship index of all <b>{n_subj} subjects</b> ({n_run} runs)
scored across the quality dimensions that gate the deepMReye training pool: good-run yield,
eye-track presence (eyefrac), and agreement with the offline normative gaze (corr_x/corr_y).
<b>Decision it informs:</b> which subjects enter the A+ training pool and which flagged runs
need a human to open the per-run eyeball dashboard. Tier = GOOD (≥1 good run),
usable-with-care (0 good but ≥1 usable), or unusable; the GOOD gate is corr≥0.50 on
<i>both</i> axes (decisions doc ★#4). The eyeball-dashboard column links the
{n_eyeball_runs} deepMReye per-run reports ({n_eyeball_subj} subjects) for direct inspection.</p>

<div class="legend">
 <span class="tier-good">GOOD</span><span class="tier-care">usable-with-care</span>
 <span class="tier-bad">unusable</span>
 &nbsp;&nbsp;corr cells: <span class="ok">≥ 0.50</span> / <span class="lo">&lt; 0.50</span>
</div>

<div class="figs">{fig1}{fig2}{fig3}</div>

<p><b>Takeaway.</b> Only <b>{n_with_good}/{n_subj}</b> subjects ({100 * n_with_good / n_subj:.0f}%)
clear the GOOD gate on ≥1 run, and just <b>{int((n_good == 4).sum())}</b> are good on all 4.
Vertical is the binding constraint (median corr_y {med_cy:.2f} &lt; corr_x {med_cx:.2f}), so a
relaxed y-threshold would be the single biggest lever on pool size. Sort the table by any column;
open the linked eyeball dashboards to spot-check the {n_eyeball_subj} flagged subjects.</p>

<h2>All subjects (sortable — click a header)</h2>
<table id="t"><thead><tr>{head_html}</tr></thead>
<tbody>
{chr(10).join(rows_html)}
</tbody></table>

<script>
let dir = {{}};
function sortTable(c){{
  const tb = document.querySelector('#t tbody');
  const rows = Array.from(tb.rows);
  dir[c] = !dir[c];
  const d = dir[c] ? 1 : -1;
  rows.sort((a,b)=>{{
    let x=a.cells[c].dataset.sort, y=b.cells[c].dataset.sort;
    let nx=parseFloat(x), ny=parseFloat(y);
    if(!isNaN(nx)&&!isNaN(ny)) return (nx-ny)*d;
    return x.localeCompare(y)*d;
  }});
  rows.forEach(r=>tb.appendChild(r));
  document.querySelectorAll('#t th .ar').forEach(s=>s.textContent='');
  document.querySelectorAll('#t th')[c].querySelector('.ar').textContent = dir[c]?'▲':'▼';
}}
</script>
</body></html>"""

OUT.write_text(page)

print("WROTE", OUT, OUT.stat().st_size, "bytes")
print(
    f"subjects={n_subj} runs={n_run} with_good={n_with_good} "
    f"eyeball_subj={n_eyeball_subj} eyeball_runs={n_eyeball_runs} "
    f"med_cx={med_cx:.2f} med_cy={med_cy:.2f}"
)
