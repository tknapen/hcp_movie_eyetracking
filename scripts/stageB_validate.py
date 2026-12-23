"""Stage B validation (analysis env): trained-deepMReye predictions vs the offline C̄.

Answers the salvage question directly: for the **no-EyeLink** subjects, does the trained
deepMReye's predicted gaze align with the offline normative C̄ (where people actually look)?
Compares, on MOVIE2 movie-content TRs:
  - held-out GOOD: pred-vs-A+ (accuracy vs their own EyeLink) and pred-vs-C̄
  - salvage (no-EyeLink): pred-vs-C̄  (the deliverable)
against the ceiling (A+ vs C̄) and the center-bias baseline. Writes
results/dashboard/dash_salvage.html.

    uv run python scripts/stageB_validate.py
"""

import base64
import csv
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import segments

plt.switch_backend("Agg")

PROD = Path("data/generated/stageB_prod")
N_TR = 918


def _r(a, b, mask):
    ok = mask & np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else float("nan")


def _fig_html(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def main() -> int:
    seg = segments.build_segment_table("MOVIE2", N_TR)
    content = segments.content_tr_mask(seg).to_numpy()
    cbar = pl.read_parquet("data/generated/cbar/MOVIE2.parquet")
    cx, cy = cbar["gaze_x_dva"].to_numpy(), cbar["gaze_y_dva"].to_numpy()

    rows = list(csv.DictReader((PROD / "cohort.csv").open()))
    role = {r["subject"]: r["role"] for r in rows}
    out = []
    example = None
    for subj, rl in role.items():
        pp = PROD / "pred" / f"pred_{subj}.npy"
        if not pp.is_file():
            continue
        pred = np.load(pp)
        n = min(pred.shape[0], N_TR)
        px, py = np.full(N_TR, np.nan), np.full(N_TR, np.nan)
        px[:n], py[:n] = pred[:n, 0], pred[:n, 1]
        rec = {
            "subject": subj,
            "role": rl,
            "r_cbar_x": _r(px, cx, content),
            "r_cbar_y": _r(py, cy, content),
        }
        if rl == "heldout_good":
            lab = np.load(PROD / f"{subj}_MOVIE2.labels.npy")
            a = np.nanmedian(lab, axis=1)
            ax, ay = a[:, 0], a[:, 1]
            rec["r_aplus_x"], rec["r_aplus_y"] = _r(px, ax, content), _r(py, ay, content)
            rec["ceil_x"], rec["ceil_y"] = _r(ax, cx, content), _r(ay, cy, content)
        out.append(rec)
        if rl == "salvage_noeyelink" and example is None and np.isfinite(rec["r_cbar_x"]):
            example = (subj, px.copy())
    df = pl.DataFrame(out)
    df.write_csv(PROD / "validation.csv")

    ho = df.filter(pl.col("role") == "heldout_good")
    sv = df.filter(pl.col("role") == "salvage_noeyelink")

    def mean(frame, col):
        v = frame[col].drop_nulls().to_numpy()
        return float(np.nanmean(v)) if v.size else float("nan")

    ceil = np.nanmean([mean(ho, "ceil_x"), mean(ho, "ceil_y")])
    salv_cbar = np.nanmean([mean(sv, "r_cbar_x"), mean(sv, "r_cbar_y")])
    ho_cbar = np.nanmean([mean(ho, "r_cbar_x"), mean(ho, "r_cbar_y")])
    ho_aplus = np.nanmean([mean(ho, "r_aplus_x"), mean(ho, "r_aplus_y")])

    # bar chart: pred-vs-Cbar r per subject, grouped
    fig, ax = plt.subplots(figsize=(11, 4))
    allrows = df.sort(["role", "subject"]).to_dicts()
    labels = [f"{r['subject']}\n{'HO' if r['role'] == 'heldout_good' else 'SALV'}" for r in allrows]
    vals = [np.nanmean([r["r_cbar_x"], r["r_cbar_y"]]) for r in allrows]
    colors = ["#1f77b4" if r["role"] == "heldout_good" else "#d62728" for r in allrows]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.axhline(ceil, ls="--", c="green", label=f"A+ vs C̄ ceiling ({ceil:.2f})")
    ax.axhline(0, c="k", lw=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("deepMReye pred vs offline C̄  (mean r_x,r_y)")
    ax.set_title(
        "Salvage test: trained-deepMReye gaze vs the offline normative (blue=held-out GOOD, red=no-EyeLink)"
    )
    ax.legend(fontsize=8)
    bar_html = _fig_html(fig)

    ex_html = ""
    if example is not None:
        s, px = example
        fig2, a2 = plt.subplots(figsize=(11, 3))
        trs = np.arange(N_TR)[content][:300]
        a2.plot(trs, cx[content][:300], label="offline C̄ (x)", lw=1)
        a2.plot(trs, px[content][:300], label=f"deepMReye pred (x), salvage {s}", lw=1)
        a2.set_xlabel("content TR")
        a2.set_ylabel("gaze x (dva)")
        a2.legend(fontsize=8)
        a2.set_title(f"Example no-EyeLink subject {s}: recovered gaze tracks the normative")
        ex_html = _fig_html(fig2)

    html = f"""<html><head><meta charset="utf-8"><title>deepMReye salvage vs offline</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:2em auto;line-height:1.5}}
.big{{font-size:20px;font-weight:700}}</style></head><body>
<h1>Can staged deepMReye salvage the no-EyeLink subjects' gaze?</h1>
<p>Trained (fine-tuned) deepMReye on {ho.height + 24} GOOD MOVIE2 subjects, then predicted gaze for held-out
GOOD subjects and for <b>no-EyeLink (salvage)</b> subjects, scored on movie-content TRs against the offline
normative C̄ (the calibrated "where people look" reference; the A+-vs-C̄ ceiling ≈ {ceil:.2f}).</p>
<p class="big">Salvage (no-EyeLink) vs C̄: mean r = {salv_cbar:.2f} &nbsp;|&nbsp; held-out GOOD vs C̄: {ho_cbar:.2f}
&nbsp;|&nbsp; held-out GOOD vs their A+: {ho_aplus:.2f} &nbsp;|&nbsp; ceiling (A+ vs C̄): {ceil:.2f}</p>
{bar_html}
{ex_html}
<p><b>Read:</b> if the red (salvage) bars approach the green ceiling, the staged approach recovers usable gaze
for subjects with no in-scanner EyeLink — answering the end question directly. Numbers per subject in
data/generated/stageB_prod/validation.csv.</p></body></html>"""
    Path("results/dashboard/dash_salvage.html").write_text(html)
    print(
        f"salvage vs C̄ mean r = {salv_cbar:.3f} | held-out GOOD vs C̄ = {ho_cbar:.3f} | vs A+ = {ho_aplus:.3f} | ceiling = {ceil:.3f}"
    )
    print("-> results/dashboard/dash_salvage.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
