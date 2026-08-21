"""Multi-movie salvage validation with euc confidence gate (analysis env).

Scores the multi-movie fine-tune's predictions against the per-movie offline C̄:
  - held-out GOOD : pred-vs-own-A+ (accuracy) and pred-vs-C̄, plus the A+-vs-C̄ ceiling
  - salvage       : pred-vs-C̄ (the deliverable), reported WITH the model's euc confidence
Tests whether euc predicts accuracy (the deployable gate). Scores whichever arm HCPET_MM_DIR
points at and writes <arm>/validation_mm.csv plus an HTML page at HCPET_MM_OUT.

    uv run python scripts/stageB_validate_mm.py
    HCPET_MM_DIR=data/generated/stageB_pa_syn \\
      HCPET_MM_OUT=results/dashboard/dash_pa_syn.html \\
      HCPET_MM_PRIOR=data/generated/stageB_pa/validation_mm.csv \\
      uv run python scripts/stageB_validate_mm.py
"""

import base64
import csv
import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import segments

plt.switch_backend("Agg")

MM = Path(os.environ.get("HCPET_MM_DIR", "data/generated/stageB_mm"))
OUT_HTML = Path(os.environ.get("HCPET_MM_OUT", "results/dashboard/dash_salvage.html"))
LABELS = Path("data/generated/labels_all")
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
# Baseline the page compares against. Defaults to the 24-run MOVIE2 result this scorer was
# first written for; point HCPET_MM_PRIOR at another arm's validation_mm.csv to compare
# against THAT (e.g. the Similarity arm when scoring a re-registered one), or set it to
# "none" to drop the comparison entirely rather than assert an unrelated number.
PRIOR = {"salvage_cbar": 0.016, "heldout_aplus": 0.289, "ceiling": 0.624}
PRIOR_LABEL = "24-run MOVIE2"
_prior_env = os.environ.get("HCPET_MM_PRIOR", "")
if _prior_env.lower() == "none":
    PRIOR, PRIOR_LABEL = {}, ""
elif _prior_env and Path(_prior_env).is_file():
    _b = pl.read_csv(_prior_env, infer_schema_length=None)

    def _bmean(role: str, key: str) -> float:
        if key not in _b.columns:
            return float("nan")
        v = (
            _b.filter(pl.col("role") == role)[key]
            .cast(pl.Float64, strict=False)
            .drop_nulls()
            .to_numpy()
        )
        return float(np.nanmean(v)) if v.size else float("nan")

    PRIOR = {
        "salvage_cbar": _bmean("salvage_noeyelink", "r_cbar"),
        "heldout_aplus": _bmean("heldout_good", "r_aplus"),
        "ceiling": _bmean("heldout_good", "ceil"),
    }
    PRIOR_LABEL = str(Path(_prior_env).parent.name)


def _r(a, b, m):
    ok = m & np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else np.nan


def _fig(fig):
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def main() -> int:
    cbar, content = {}, {}
    for mv, n in NTR.items():
        c = pl.read_parquet(f"data/generated/cbar/{mv}.parquet")
        cbar[mv] = (c["gaze_x_dva"].to_numpy(), c["gaze_y_dva"].to_numpy())
        content[mv] = segments.content_tr_mask(segments.build_segment_table(mv, n)).to_numpy()

    role = {
        (r["subject"], r["movie"]): r["role"] for r in csv.DictReader((MM / "cohort_mm.csv").open())
    }
    out = []
    for pf in sorted((MM / "pred").glob("pred_*.npy")):
        rid = pf.name[len("pred_") : -len(".npy")]
        subj, mv = rid.split("_")
        n = NTR[mv]
        pred = np.load(pf)
        euc = np.load(MM / "pred" / f"euc_{rid}.npy")
        px, py = np.full(n, np.nan), np.full(n, np.nan)
        k = min(n, pred.shape[0])
        px[:k], py[:k] = pred[:k, 0], pred[:k, 1]
        cx, cy = cbar[mv]
        rec = {
            "subject": subj,
            "movie": mv,
            "role": role.get((subj, mv), "?"),
            "euc": float(np.nanmedian(euc)),
            "r_cbar": np.nanmean([_r(px, cx, content[mv]), _r(py, cy, content[mv])]),
        }
        if rec["role"] == "heldout_good" and (LABELS / f"{mv}_{subj}.npy").exists():
            a = np.nanmedian(np.load(LABELS / f"{mv}_{subj}.npy"), axis=1)
            rec["r_aplus"] = np.nanmean(
                [_r(px, a[:, 0], content[mv]), _r(py, a[:, 1], content[mv])]
            )
            rec["ceil"] = np.nanmean([_r(a[:, 0], cx, content[mv]), _r(a[:, 1], cy, content[mv])])
        out.append(rec)
    df = pl.DataFrame(out)
    df.write_csv(MM / "validation_mm.csv")

    ho = [r for r in out if r["role"] == "heldout_good"]
    sv = [r for r in out if r["role"] == "salvage_noeyelink"]

    def m(rows, k):
        if not rows:
            return float("nan")
        return float(np.nanmean([r[k] for r in rows if k in r and np.isfinite(r[k])]))

    ho_aplus, ceil = m(ho, "r_aplus"), m(ho, "ceil")
    sv_cbar = m(sv, "r_cbar")
    # euc gate: does confidence predict accuracy on held-out?
    he = [r for r in ho if "r_aplus" in r and np.isfinite(r["r_aplus"])]
    euc_acc = (
        float(np.corrcoef([r["euc"] for r in he], [r["r_aplus"] for r in he])[0, 1])
        if len(he) > 3
        else float("nan")
    )
    thr = float(np.nanmedian([r["euc"] for r in out]))
    sv_conf = [r for r in sv if r["euc"] <= thr]
    sv_cbar_conf = m(sv_conf, "r_cbar")

    # Fig 1: held-out euc vs accuracy
    fig1, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.scatter([r["euc"] for r in he], [r["r_aplus"] for r in he], c="#1f77b4", s=40)
    for r in he:
        ax.annotate(
            f"{r['subject']}·{r['movie'][-1]}", (r["euc"], r["r_aplus"]), fontsize=6, alpha=0.7
        )
    ax.set_xlabel("euc (predicted error — lower = more confident)")
    ax.set_ylabel("accuracy: pred vs own EyeLink (r)")
    ax.set_title(f"Held-out GOOD: does confidence predict accuracy?  corr={euc_acc:+.2f}")
    ax.axvline(thr, ls="--", c="gray", lw=1, label=f"median euc gate={thr:.2f}")
    ax.legend(fontsize=8)
    fig1_html = _fig(fig1)

    # Fig 2: salvage vs C̄ per subject, colored by confidence
    fig2, ax = plt.subplots(figsize=(11, 4))
    sv_s = sorted(sv, key=lambda r: -r["r_cbar"] if np.isfinite(r["r_cbar"]) else 0)
    xs = range(len(sv_s))
    cols = ["#2ca02c" if r["euc"] <= thr else "#d62728" for r in sv_s]
    ax.bar(xs, [r["r_cbar"] for r in sv_s], color=cols)
    ax.axhline(ceil, ls="--", c="green", label=f"A+ vs C̄ ceiling ({ceil:.2f})")
    if PRIOR and np.isfinite(PRIOR.get("salvage_cbar", float("nan"))):
        ax.axhline(
            PRIOR["salvage_cbar"],
            ls=":",
            c="gray",
            label=f"{PRIOR_LABEL} salvage ({PRIOR['salvage_cbar']:.2f})",
        )
    ax.axhline(0, c="k", lw=0.5)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r["subject"] for r in sv_s], fontsize=8)
    ax.set_ylabel("salvage pred vs offline C̄ (mean r)")
    ax.set_title("Salvage (no-EyeLink) vs C̄ — green = confident (euc≤median), red = low-confidence")
    ax.legend(fontsize=8)
    fig2_html = _fig(fig2)

    def arrow(now, key):
        was = PRIOR.get(key, float("nan")) if PRIOR else float("nan")
        if not np.isfinite(was):
            return f"<b>{now:.3f}</b>"
        return f"<b>{now:.3f}</b> <span style='color:#888'>({PRIOR_LABEL}: {was:.3f})</span>"

    html = f"""<html><head><meta charset="utf-8"><title>{MM.name} — salvage validation</title>
<style>body{{font-family:sans-serif;max-width:1050px;margin:2em auto;line-height:1.5}}
.big{{font-size:19px;font-weight:700}}</style></head><body>
<h1>{MM.name}: leave-subject-out validation, {len(df.filter(pl.col("role") == "train")) + len(ho)}-run pool</h1>
<p>Fine-tune on GOOD runs (leave-subject-out), predict held-out GOOD + the no-EyeLink salvage
subjects. Boxes read from <code>{MM}</code>.</p>
<p class="big">Salvage vs C̄: {arrow(sv_cbar, "salvage_cbar")} &nbsp;|&nbsp;
held-out vs A+: {arrow(ho_aplus, "heldout_aplus")} &nbsp;|&nbsp; ceiling {ceil:.2f}</p>
<p>Confidence gate: on held-out GOOD, euc predicts accuracy at <b>corr={euc_acc:+.2f}</b>
(low euc ⇒ accurate). Confident salvage subjects (euc≤{thr:.2f}, n={len(sv_conf)}) vs C̄: <b>{sv_cbar_conf:.3f}</b>.</p>
<h2>1 · Confidence predicts accuracy (held-out)</h2>{fig1_html}
<h2>2 · Salvage vs C̄, by confidence</h2>{fig2_html}
<p style="color:#888">Per-run numbers: {MM}/validation_mm.csv. Held-out {len(ho)} runs,
salvage {len(sv)}. dva, +y up, scored on movie-content TRs.</p></body></html>"""
    OUT_HTML.write_text(html)
    _p = (
        f" | baseline({PRIOR_LABEL}) salvage {PRIOR['salvage_cbar']:.3f}"
        f" heldout {PRIOR['heldout_aplus']:.3f}"
        if PRIOR
        else ""
    )
    print(
        f"[{MM.name}] salvage vs C̄ = {sv_cbar:.3f} | "
        f"held-out vs A+ = {ho_aplus:.3f} | ceiling {ceil:.3f}{_p}"
    )
    print(
        f"euc->accuracy corr = {euc_acc:+.2f} | confident salvage (n={len(sv_conf)}) vs C̄ = {sv_cbar_conf:.3f}"
    )
    print(f"-> {OUT_HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
