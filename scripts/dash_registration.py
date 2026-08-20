"""Registration-QC dashboard: every deepMReye-processed run, visually checkable, worst-first.

Per run shows TWO thumbnails from the extracted eyeball box: temporal MEAN (anatomy — is the box
*on* two eyeballs? motion-independent) and temporal STD (eye motion). A registration failure shows
an empty / off-centre / non-orbit mean; a low-motion-but-fine run shows two eyeballs in the mean
with a dim std. Links the deepMReye report_*.html. The sort key is a rough "registration" proxy from
the MEAN (bilateral compact bright structure), NOT motion — but trust the pictures + the report.
-> results/dashboard/dash_registration.html
"""

import base64
import io
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")


def thumb(arr2d, cmap):
    fig, ax = plt.subplots(figsize=(2.1, 1.4))
    ax.imshow(arr2d.T, cmap=cmap, origin="lower")
    ax.axis("off")
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=78, bbox_inches="tight")
    plt.close(fig)
    return '<img src="data:image/png;base64,' + base64.b64encode(b.getvalue()).decode() + '"/>'


masks = {}
for d in ["data/generated/stageB_qc", "data/generated/stageB_smoke", "data/generated/stageB_prod"]:
    for p in Path(d).glob("mask_*.p"):
        masks.setdefault(p.name, p)
rows = []
for name, p in masks.items():
    base = name[len("mask_") : -2]
    m = re.match(r"(\d+)_7T_tfMRI_(MOVIE\d)_(\w+)", base)
    subj, mov, dirn = m.groups() if m else (base, "?", "?")
    with p.open("rb") as fh:
        box = pickle.load(fh)
    mean_mip = box.mean(-1).max(2)
    std_mip = box.std(-1).max(2)
    # registration proxy from the MEAN anatomy: are there two compact bright bilateral regions?
    mm = mean_mip - mean_mip.min()
    mm = mm / (mm.max() + 1e-9)
    nx = mm.shape[0]
    lp, rp = np.percentile(mm[: nx // 2], 99), np.percentile(mm[nx // 2 :], 99)
    bal = min(lp, rp) / max(lp, rp, 1e-6)
    compact = float((mm > 0.6).mean())  # eyes compact -> small hot fraction
    reg = bal * (1 - min(compact * 5, 1))  # bilateral & compact -> high
    rep = f"reports/report_{base}.html"
    has = Path(f"results/dashboard/{rep}").exists()
    rows.append(
        (
            reg,
            subj,
            mov,
            dirn,
            thumb(mean_mip, "gray"),
            thumb(std_mip, "magma"),
            rep if has else None,
        )
    )
rows.sort(key=lambda r: r[0])


def card(reg, subj, mov, dirn, tm, ts, rep):
    lab = (
        ("look closely", "#d62728")
        if reg < 0.25
        else (("~", "#ff9800") if reg < 0.5 else ("looks bilateral", "#2e7d32"))
    )
    link = f'<a href="{rep}">deepMReye report ↗</a>' if rep else "<i>no report</i>"
    return (
        f'<div style="display:inline-block;width:250px;margin:6px;padding:6px;border:1px solid #ccc;'
        f'border-radius:6px;vertical-align:top;font-size:11px">'
        f'<b>{subj}</b> {mov}_{dirn} <span style="color:{lab[1]}">[{lab[0]}]</span><br>'
        f'<span title="temporal MEAN = anatomy">mean</span> {tm}<span title="temporal STD = motion"> std</span> {ts}<br>'
        f"reg-proxy={reg:.2f} · {link}</div>"
    )


cards = "".join(card(*r) for r in rows)
html = f"""<html><head><meta charset=utf-8><title>Registration QC</title>
<style>body{{font-family:sans-serif;margin:1.5em}}</style></head><body>
<h1>deepMReye registration QC — {len(rows)} processed runs (of 725), worst-first</h1>
<p><b>MEAN</b> (grey) shows the anatomy — a good registration puts <i>two eyeballs</i> in the box, whatever
the motion. <b>STD</b> (magma) shows eye motion. The "reg-proxy" sort is a rough bilateral-compactness
heuristic on the mean; <b>trust the pictures and the linked deepMReye report</b>, not the number. Only
{len(rows)}/725 runs are deepMReye-processed (ANTs is the expensive step) — see note.</p>
{cards}
<p style="margin-top:1em"><b>To check ALL runs:</b> (a) cheap SBRef orbit-FOV thumbnail for every run
(nibabel-only, ~seconds/run), or (b) deepMReye-preprocess the full GOOD pool (~145 runs). Say which.</p>
</body></html>"""
Path("results/dashboard/dash_registration.html").write_text(html)
print(f"-> dash_registration.html ({len(rows)} runs). Worst 6 by mean-anatomy proxy:")
for r in rows[:6]:
    print(f"   {r[1]} {r[2]}_{r[3]}  reg-proxy={r[0]:.2f}")
