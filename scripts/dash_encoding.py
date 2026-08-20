"""Encoding-stratified recovery + salvage report (analysis env).

Compares the fully-separate AP-only and PA-only deepMReye models against the earlier pooled model,
to answer: (1) MECHANISM — does a PA-specialized model recover PA held-out much better than the
pooled 0.25 (pooling artifact) or still ~0.25 (intrinsic distortion)? (2) SALVAGE — do the no-EyeLink
subjects recover on AP runs, and does PA-specialization help their PA runs? Reads predictions from
data/generated/stageB_ap and stageB_pa, the pooled data/generated/stageB_mm/validation_mm.csv, and the
box-quality diagnostic. -> results/dashboard/dash_encoding.html

    uv run python scripts/dash_encoding.py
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

NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
LABELS = Path("data/generated/labels_all")
_cbar, _content = {}, {}


def _prep(mv):
    if mv not in _cbar:
        c = pl.read_parquet(f"data/generated/cbar/{mv}.parquet")
        _cbar[mv] = (c["gaze_x_dva"].to_numpy(), c["gaze_y_dva"].to_numpy())
        _content[mv] = segments.content_tr_mask(
            segments.build_segment_table(mv, NTR[mv])
        ).to_numpy()
    return _cbar[mv], _content[mv]


def _r(a, b, m):
    ok = m & np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else np.nan


def score_dir(mmdir: Path):
    role = {
        (r["subject"], r["movie"]): r["role"] for r in csv.DictReader((mmdir / "cohort.csv").open())
    }
    recs = []
    for pf in sorted((mmdir / "pred").glob("pred_*.npy")):
        rid = pf.name[len("pred_") : -len(".npy")]
        subj, mv = rid.split("_")
        (cx, cy), content = _prep(mv)
        n = NTR[mv]
        pred = np.load(pf)
        px, py = np.full(n, np.nan), np.full(n, np.nan)
        k = min(n, pred.shape[0])
        px[:k], py[:k] = pred[:k, 0], pred[:k, 1]
        euc = np.load(mmdir / "pred" / f"euc_{rid}.npy")
        rec = {
            "subject": subj,
            "movie": mv,
            "encoding": ENC[mv],
            "role": role.get((subj, mv), "?"),
            "euc": float(np.nanmedian(euc)),
            "r_cbar": np.nanmean([_r(px, cx, content), _r(py, cy, content)]),
        }
        if rec["role"] == "heldout_good" and (LABELS / f"{mv}_{subj}.npy").exists():
            a = np.nanmedian(np.load(LABELS / f"{mv}_{subj}.npy"), axis=1)
            rec["r_aplus"] = np.nanmean([_r(px, a[:, 0], content), _r(py, a[:, 1], content)])
        recs.append(rec)
    return recs


def _m(recs, role, key, enc=None):
    v = [
        r[key]
        for r in recs
        if r["role"] == role
        and key in r
        and np.isfinite(r[key])
        and (enc is None or r["encoding"] == enc)
    ]
    return float(np.mean(v)) if v else float("nan"), len(v)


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
    ap = score_dir(Path("data/generated/stageB_ap"))
    pa = score_dir(Path("data/generated/stageB_pa"))
    # pooled reference
    with Path("data/generated/stageB_mm/validation_mm.csv").open() as fh:
        pooled = list(csv.DictReader(fh))
    for r in pooled:
        r["encoding"] = ENC.get(r["movie"], "?")
        for k in ("r_aplus", "r_cbar", "euc"):
            r[k] = float(r[k]) if r.get(k) not in (None, "", "NaN") else float("nan")

    def pm(rows, role, key, enc):
        v = [
            r[key]
            for r in rows
            if r["role"] == role and np.isfinite(r.get(key, float("nan"))) and r["encoding"] == enc
        ]
        return float(np.mean(v)) if v else float("nan"), len(v)

    # held-out recovery (vs own EyeLink A+)
    ho = {
        "pooled AP": pm(pooled, "heldout_good", "r_aplus", "AP"),
        "pooled PA": pm(pooled, "heldout_good", "r_aplus", "PA"),
        "AP-only": _m(ap, "heldout_good", "r_aplus", "AP"),
        "PA-only": _m(pa, "heldout_good", "r_aplus", "PA"),
    }
    # salvage (vs C̄)
    sv = {
        "pooled PA salvage": pm(pooled, "salvage_noeyelink", "r_cbar", "PA"),
        "AP-only salvage": _m(ap, "salvage_noeyelink", "r_cbar", "AP"),
        "PA-only salvage": _m(pa, "salvage_noeyelink", "r_cbar", "PA"),
    }
    # box quality
    bq_txt = ""
    bqf = Path("data/generated/encoding_boxquality.parquet")
    if bqf.exists():
        bq = pl.read_parquet(bqf).filter(~pl.col("degenerate"))
        a = bq.filter(pl.col("encoding") == "AP")["eyeball_tsnr"].drop_nulls().to_numpy()
        p = bq.filter(pl.col("encoding") == "PA")["eyeball_tsnr"].drop_nulls().to_numpy()
        bq_txt = f"Box tSNR: AP median {np.median(a):.2f} (n={a.size}) vs PA {np.median(p):.2f} (n={p.size}), ratio {np.median(p) / np.median(a):.2f}."

    # Fig: held-out by model, salvage by model
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
    ks = list(ho)
    vals = [ho[k][0] for k in ks]
    a1.bar(ks, vals, color=["#9ecae1", "#fdae6b", "#3182bd", "#e6550d"])
    for i, k in enumerate(ks):
        a1.text(i, (ho[k][0] or 0) + 0.01, f"{ho[k][0]:.2f}\nn={ho[k][1]}", ha="center", fontsize=8)
    a1.axhline(0.65, ls="--", c="green", lw=1, label="ceiling ~0.65")
    a1.set_ylim(0, 0.9)
    a1.set_title("Held-out GOOD recovery vs own EyeLink")
    a1.set_ylabel("mean r")
    a1.legend(fontsize=8)
    ks2 = list(sv)
    vals2 = [sv[k][0] for k in ks2]
    a2.bar(ks2, vals2, color=["#888", "#e6550d", "#3182bd"])
    for i, k in enumerate(ks2):
        a2.text(
            i, (sv[k][0] or 0) + 0.005, f"{sv[k][0]:.3f}\nn={sv[k][1]}", ha="center", fontsize=8
        )
    a2.axhline(0, c="k", lw=0.5)
    a2.set_title("Salvage (no-EyeLink) vs offline C̄")
    a2.set_ylabel("mean r")
    fig.suptitle("Separate phase-encoding pipelines: does PA-specialization fix PA?", fontsize=12)
    fig_html = _fig(fig)

    # AP held-out vs C̄ reference (apples-to-apples with salvage, both vs C̄) + euc-gated salvage detail
    ap_ho_cbar = _m(ap, "heldout_good", "r_cbar", "AP")[0]
    thr = float(np.nanmedian([r["euc"] for r in ap]))
    sv_rows = sorted(
        [
            r
            for r in ap
            if r["role"] == "salvage_noeyelink" and np.isfinite(r.get("r_cbar", np.nan))
        ],
        key=lambda r: -r["r_cbar"],
    )
    conf = [r["r_cbar"] for r in sv_rows if r["euc"] <= thr]
    sv_conf = float(np.mean(conf)) if conf else float("nan")
    nsub = len({r["subject"] for r in sv_rows if r["r_cbar"] > 0.3})
    sv_table = "".join(
        f"<tr style='background:{'#eaffea' if r['euc'] <= thr else '#fff'}'>"
        f"<td>{r['subject']}</td><td>{r['movie']}</td><td>{r['euc']:.2f}</td>"
        f"<td style='color:{'#2e7d32' if r['r_cbar'] > 0.3 else '#999'}'>{r['r_cbar']:+.3f}</td></tr>"
        for r in sv_rows
    )
    pa_fixed = (
        (ho["PA-only"][0] - ho["pooled PA"][0]) if np.isfinite(ho["PA-only"][0]) else float("nan")
    )
    verdict = (
        "PA-specialization RECOVERS PA — the gap was largely a pooling artifact"
        if np.isfinite(pa_fixed) and pa_fixed > 0.15
        else "PA stays low even specialized — PA is intrinsically distortion-limited"
    )
    html = f"""<html><head><meta charset="utf-8"><title>Encoding-split deepMReye</title>
<style>body{{font-family:sans-serif;max-width:1050px;margin:2em auto;line-height:1.5}}
.big{{font-size:18px;font-weight:700}} td,th{{padding:3px 10px;border-bottom:1px solid #eee}}</style></head><body>
<h1>Fully separate AP / PA deepMReye pipelines</h1>
<p class="big">Mechanism: PA-only held-out {ho["PA-only"][0]:.2f} vs pooled-PA {ho["pooled PA"][0]:.2f}
&rarr; {verdict}.</p>
<p>AP-only held-out {ho["AP-only"][0]:.2f} (pooled-AP {ho["pooled AP"][0]:.2f}). {bq_txt}</p>
<p class="big">Salvage: AP {sv["AP-only salvage"][0]:.3f} (euc-confident {sv_conf:.3f}) &nbsp;|&nbsp;
PA-specialized {sv["PA-only salvage"][0]:.3f} &nbsp;(pooled-PA was {sv["pooled PA salvage"][0]:.3f}).
Reference: AP held-out vs C̄ = {ap_ho_cbar:.2f}. <b>{nsub}/8 no-EyeLink subjects recover a usable AP run (r&gt;0.3).</b></p>
{fig_html}
<h2>Per-run AP salvage (no-EyeLink) — green rows = euc-confident</h2>
<table><tr><th>subject</th><th>movie</th><th>euc</th><th>r vs C̄</th></tr>{sv_table}</table>
<p style="color:#888">Held-out recovery = pred vs the subject's own EyeLink (A+); salvage = pred vs offline C̄
on movie-content TRs. Mask-QC gate dropped empty boxes. Per-run CSVs in the stageB_ap/stageB_pa dirs.</p>
</body></html>"""
    Path("results/dashboard/dash_encoding.html").write_text(html)
    print("HELD-OUT (vs A+):", {k: (round(v[0], 3), v[1]) for k, v in ho.items()})
    print("SALVAGE (vs C̄):", {k: (round(v[0], 3), v[1]) for k, v in sv.items()})
    print(f"VERDICT: {verdict}")
    print("-> results/dashboard/dash_encoding.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
