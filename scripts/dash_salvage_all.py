"""Coverage + trace export for the all-encoding salvage (analysis env).

Reads the predictions from scripts/stageB_apply_all.py, applies BOTH release gates —
placement (`edge_frac`, which the released euc-only product lacked) and confidence (`euc`) —
exports the per-TR traces, and renders the coverage dashboard.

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
TRUSTED_EUC = 1.6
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
        trusted = bool(placed and med_euc <= TRUSTED_EUC)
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
    a1.axvline(TRUSTED_EUC, ls="--", c="k", lw=1, label=f"euc gate {TRUSTED_EUC}")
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
{trusted.height} released (placement + confidence gates) &middot; trusted median r vs C&#772; = {trusted_med:.2f}</p>
<p>Both gates apply: the box must be well-placed (<code>edge_frac &le; {regqa.EDGE_FRAC_GATE}</code>)
<b>and</b> the model must be confident (<code>euc &le; {TRUSTED_EUC}</code>). The placement gate is new —
its absence is why 10 mis-placed runs shipped as trusted in the July release. {n_rejected_place}
run(s) here fail it and are withheld rather than released.</p>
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
