"""Coverage + trace export for the all-encoding salvage (analysis env).

Reads the predictions from scripts/stageB_apply_all.py, applies the release gate —
PLACEMENT, the one signal validated against ground truth — exports the per-TR traces, and
renders the coverage dashboard. `euc` ships as an advisory per-TR channel rather than a
gate; see ADVISORY_EUC for the evidence.

    uv run python scripts/dash_salvage_all.py
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import regqa, segments

plt.switch_backend("Agg")

GEN = Path("data/generated")
OUT = GEN / "salvage_syn"
PRED, TRACES = OUT / "pred", OUT / "traces"
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
#: Advisory confidence threshold, NOT a release gate. `euc` is a model-specific scale (the
#: old AP model's median was 1.39, this pooled model's is 1.69 AP / 1.94 PA), and once
#: registration was fixed it stopped predicting quality: corr(euc, r_cbar) is +0.01 here
#: versus -0.34 in the old arm, and median quality is flat across every threshold
#: (0.520 at 1.6 -> 0.528 at 2.6). It is published as a per-TR channel so users can filter,
#: but gating on it would discard ~75% of runs for no measurable quality gain.
ADVISORY_EUC = 1.6
#: The release gate is PLACEMENT, the one signal validated against ground truth
#: (corr -0.81 with held-out recovery; placed-vs-clipped p=6e-17 within AP alone).
COL = {"AP": "#2a78d6", "PA": "#eb6834"}
_cache: dict = {}


def _prep(movie: str):
    if movie not in _cache:
        cbar = pl.read_parquet(GEN / "cbar" / f"{movie}.parquet")
        seg = segments.build_segment_table(movie, NTR[movie])
        _cache[movie] = (
            cbar["gaze_x_dva"].to_numpy(),
            cbar["gaze_y_dva"].to_numpy(),
            segments.content_tr_mask(seg).to_numpy(),
            seg["time_s"].to_numpy(),
            seg["segment"].to_numpy(),
        )
    return _cache[movie]


def _r(a, b, mask):
    ok = mask & np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else np.nan


def _fig(fig) -> str:
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png", dpi=108, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def placement() -> dict[tuple[str, str], float]:
    path = GEN / "regqa" / "boxes.parquet"
    if not path.is_file():
        return {}
    t = pl.read_parquet(path).filter(pl.col("arm") == "reregistered")
    return {
        (str(r["subject"]), str(r["movie"])): float(r["edge_frac"])
        for r in t.iter_rows(named=True)
        if r["edge_frac"] is not None
    }


def main() -> int:
    preds = sorted(PRED.glob("pred_*.npy"))
    if not preds:
        print(f"no predictions in {PRED} — run scripts/stageB_apply_all.py first")
        return 1
    TRACES.mkdir(parents=True, exist_ok=True)
    place = placement()

    rows = []
    for pf in preds:
        rid = pf.name[len("pred_") : -len(".npy")]
        subject, movie = rid.split("_")
        if movie not in NTR:
            continue
        cx, cy, content, tvec, seg = _prep(movie)
        pred = np.load(pf)
        euc = np.load(PRED / f"euc_{rid}.npy")
        n = min(NTR[movie], pred.shape[0])
        px = np.full(NTR[movie], np.nan)
        py = np.full(NTR[movie], np.nan)
        px[:n], py[:n] = pred[:n, 0], pred[:n, 1]
        euc_full = np.full(NTR[movie], np.nan)
        euc_full[:n] = euc[:n]

        med_euc = float(np.nanmedian(euc))
        edge = place.get((subject, movie), float("nan"))
        placed = bool(np.isfinite(edge) and edge <= regqa.EDGE_FRAC_GATE)
        euc_confident = bool(med_euc <= ADVISORY_EUC)
        trusted = placed  # release gate = placement; euc is advisory (see ADVISORY_EUC)
        r_cbar = float(np.nanmean([_r(px, cx, content), _r(py, cy, content)]))

        pl.DataFrame(
            {
                "tr": np.arange(NTR[movie]),
                "time_s": tvec[: NTR[movie]],
                "gaze_x_dva": px,
                "gaze_y_dva": py,
                "euc_conf": euc_full,
                "segment": seg[: NTR[movie]],
                "edge_frac": np.full(NTR[movie], edge),
                "euc_confident": euc_confident,
                "trusted": trusted,
            }
        ).write_parquet(TRACES / f"{rid}.parquet")
        rows.append(
            {
                "subject": subject,
                "movie": movie,
                "encoding": ENC[movie],
                "euc": med_euc,
                "edge_frac": edge,
                "placed": placed,
                "euc_confident": euc_confident,
                "r_cbar": r_cbar,
                "trusted": trusted,
            }
        )

    table = pl.DataFrame(rows)
    table.write_csv(OUT / "coverage.csv")

    trusted = table.filter(pl.col("trusted"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.2))
    for enc in ("AP", "PA"):
        s = table.filter(pl.col("encoding") == enc)
        if s.height:
            a1.hist(
                s["euc"].to_numpy(),
                bins=30,
                alpha=0.7,
                color=COL[enc],
                label=f"{enc} (n={s.height})",
            )
    a1.axvline(ADVISORY_EUC, ls="--", c="k", lw=1, label=f"advisory euc {ADVISORY_EUC}")
    a1.set_xlabel("median euc (confidence)")
    a1.set_ylabel("runs")
    a1.set_title("Confidence, by phase encoding")
    a1.legend(fontsize=8, frameon=False)
    for enc in ("AP", "PA"):
        s = trusted.filter(pl.col("encoding") == enc)["r_cbar"].drop_nulls().to_numpy()
        if s.size:
            a2.hist(s, bins=25, alpha=0.7, color=COL[enc], label=f"{enc} median {np.median(s):.2f}")
    a2.set_xlabel("r vs offline C̄ (trusted runs)")
    a2.set_title("Released trace quality")
    a2.legend(fontsize=8, frameon=False)
    fig_html = _fig(fig)

    per_enc = "".join(
        f"<tr><td>{enc}</td><td>{s.height}</td><td>{int(s['placed'].sum())}</td>"
        f"<td>{int(s['trusted'].sum())}</td><td>{s.filter(pl.col('trusted'))['r_cbar'].median() or float('nan'):.3f}</td>"
        f"<td>{s['subject'].n_unique()}</td></tr>"
        for enc in ("AP", "PA")
        for s in [table.filter(pl.col("encoding") == enc)]
        if s.height
    )
    n_rejected_place = int((~table["placed"]).sum())
    trusted_med = (
        float(trusted["r_cbar"].median() or float("nan")) if trusted.height else float("nan")
    )

    html = f"""<html><head><meta charset="utf-8"><title>Salvage coverage (all encodings)</title>
<style>body{{font-family:sans-serif;max-width:1080px;margin:2em auto;line-height:1.55}}
.big{{font-size:18px;font-weight:700}} td,th{{padding:4px 12px;border-bottom:1px solid #eee;text-align:left}}</style>
</head><body>
<h1>Salvaged gaze for runs without usable EyeLink — all four movies</h1>
<p class="big">{table.height} runs predicted &middot; {table["subject"].n_unique()} subjects &middot;
{trusted.height} released (placement gate) &middot; trusted median r vs C&#772; = {trusted_med:.2f}</p>
<p><b>Release gate = placement</b> (<code>edge_frac &le; {regqa.EDGE_FRAC_GATE}</code>) — the only
signal validated against ground truth (corr -0.81 with held-out recovery). Its absence is why 10
mis-placed runs shipped as trusted in the July release; {n_rejected_place} run(s) here are withheld by it.
<br><b>euc is now advisory, not a gate.</b> It is a model-specific scale and, with registration fixed,
it stopped predicting quality: corr(euc, r vs C&#772;) = +0.01 here vs -0.34 in the old arm, and median
quality is flat across thresholds (0.520 at euc&le;1.6 vs 0.528 at &le;2.6). Gating on it would discard
~75% of runs for no measurable gain, so it ships as a per-TR channel for users who want to filter.</p>
<table><tr><th>encoding</th><th>predicted</th><th>well-placed</th><th>released</th>
<th>median r vs C&#772;</th><th>subjects</th></tr>{per_enc}</table>
{fig_html}
<p style="color:#888">Per-run: <code>{OUT}/coverage.csv</code>; traces:
<code>{TRACES}/&lt;subject&gt;_&lt;movie&gt;.parquet</code> (gaze_x_dva, gaze_y_dva, euc_conf, segment,
edge_frac, trusted). PA is included for the first time — the encoding gap was a registration
artefact (docs/stageB_production.md &sect;5c).</p></body></html>"""
    Path("results/dashboard/dash_salvage_all.html").write_text(html)

    print(f"{table.height} runs / {table['subject'].n_unique()} subjects predicted")
    for enc in ("AP", "PA"):
        s = table.filter(pl.col("encoding") == enc)
        if s.height:
            t = s.filter(pl.col("trusted"))
            print(
                f"  {enc}: {s.height} predicted, {int(s['placed'].sum())} placed, "
                f"{t.height} released, median r_cbar={float(t['r_cbar'].median() or float('nan')):.3f}"
            )
    print(f"-> results/dashboard/dash_salvage_all.html + {TRACES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
