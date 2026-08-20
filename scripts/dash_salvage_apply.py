"""Coverage dashboard + trace export for the applied AP-salvage (analysis env).

Reads the AP-model predictions for all no-EyeLink AP runs (data/generated/salvage_ap/pred/),
euc-gates them (trusted = euc <= 1.6, the band where AP recovery held), scores each vs the offline
C̄ where available, EXPORTS the salvaged per-TR gaze traces (the deliverable) to
data/generated/salvage_ap/traces/<subj>_<movie>.parquet, and renders a coverage/QC dashboard.
-> results/dashboard/dash_salvage_apply.html

    uv run python scripts/dash_salvage_apply.py
"""

import base64
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import segments

plt.switch_backend("Agg")

PRED = Path("data/generated/salvage_ap/pred")
TRACES = Path("data/generated/salvage_ap/traces")
NTR = {"MOVIE1": 921, "MOVIE4": 901}
TRUSTED_EUC = 1.6
_cache = {}


def _prep(mv):
    if mv not in _cache:
        c = pl.read_parquet(f"data/generated/cbar/{mv}.parquet")
        content = segments.content_tr_mask(segments.build_segment_table(mv, NTR[mv])).to_numpy()
        _cache[mv] = (
            c["gaze_x_dva"].to_numpy(),
            c["gaze_y_dva"].to_numpy(),
            content,
            c["time_s"].to_numpy(),
        )
    return _cache[mv]


def _r(a, b, m):
    ok = m & np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else np.nan


def _fig(fig):
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png", dpi=108, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def main() -> int:
    TRACES.mkdir(parents=True, exist_ok=True)
    rows = []
    for pf in sorted(PRED.glob("pred_*.npy")):
        rid = pf.name[len("pred_") : -len(".npy")]
        subj, mv = rid.split("_")
        if mv not in NTR:
            continue
        cx, cy, content, tvec = _prep(mv)
        pred = np.load(pf)
        euc = np.load(PRED / f"euc_{rid}.npy")
        n = min(NTR[mv], pred.shape[0])
        px, py = np.full(NTR[mv], np.nan), np.full(NTR[mv], np.nan)
        px[:n], py[:n] = pred[:n, 0], pred[:n, 1]
        med_euc = float(np.nanmedian(euc))
        rc = np.nanmean([_r(px, cx, content), _r(py, cy, content)])
        trusted = med_euc <= TRUSTED_EUC
        # export the salvaged trace (the deliverable)
        pl.DataFrame(
            {
                "tr": np.arange(NTR[mv]),
                "time_s": tvec[: NTR[mv]],
                "gaze_x_dva": px,
                "gaze_y_dva": py,
                "euc_conf": np.pad(euc[:n], (0, NTR[mv] - n), constant_values=np.nan),
                "trusted": trusted,
            }
        ).write_parquet(TRACES / f"{rid}.parquet")
        rows.append(
            {"subject": subj, "movie": mv, "euc": med_euc, "r_cbar": rc, "trusted": trusted}
        )
    if not rows:
        print("no predictions yet")
        return 0
    df = pl.DataFrame(rows)
    df.write_csv(Path("data/generated/salvage_ap") / "coverage.csv")
    n_runs = df.height
    n_subj = df["subject"].n_unique()
    n_trust = int(df["trusted"].sum())
    trust_rc = df.filter(pl.col("trusted"))["r_cbar"].drop_nulls().to_numpy()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.hist(df["euc"].to_numpy(), bins=30, color="#3182bd")
    a1.axvline(TRUSTED_EUC, ls="--", c="r", label=f"trusted gate euc={TRUSTED_EUC}")
    a1.set_xlabel("median euc (confidence)")
    a1.set_ylabel("runs")
    a1.set_title("Confidence distribution")
    a1.legend(fontsize=8)
    a2.hist(df["r_cbar"].drop_nulls().to_numpy(), bins=30, color="#bbb", label="all")
    if trust_rc.size:
        a2.hist(
            trust_rc,
            bins=30,
            color="#2ca02c",
            alpha=0.8,
            label=f"trusted (median {np.median(trust_rc):.2f})",
        )
    a2.set_xlabel("r vs offline C̄")
    a2.set_title("Salvaged gaze vs normative")
    a2.legend(fontsize=8)
    fig_html = _fig(fig)
    trust_med = float(np.median(trust_rc)) if trust_rc.size else float("nan")

    html = f"""<html><head><meta charset="utf-8"><title>Applied AP-salvage coverage</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:2em auto;line-height:1.5}}.big{{font-size:18px;font-weight:700}}</style></head><body>
<h1>AP-salvage applied to all no-EyeLink subjects — coverage</h1>
<p class="big">{n_runs} runs predicted &nbsp;|&nbsp; {n_subj} subjects &nbsp;|&nbsp;
{n_trust} trusted (euc&le;{TRUSTED_EUC}) &nbsp;|&nbsp; trusted median r vs C̄ = {trust_med:.2f}</p>
<p>Salvaged per-TR gaze traces exported to data/generated/salvage_ap/traces/&lt;subj&gt;_&lt;movie&gt;.parquet
(columns: gaze_x_dva, gaze_y_dva, euc_conf, trusted). Target set = 298 no-EyeLink AP runs; this refreshes
as preprocessing completes. PA runs (MOVIE2/MOVIE3) are excluded — low-yield by encoding.</p>
{fig_html}
<p style="color:#888">Per-run: data/generated/salvage_ap/coverage.csv.</p></body></html>"""
    Path("results/dashboard/dash_salvage_apply.html").write_text(html)
    print(
        f"coverage: {n_runs} runs, {n_subj} subjects, {n_trust} trusted; "
        f"trusted median r_cbar={np.median(trust_rc):.3f}"
        if trust_rc.size
        else f"coverage: {n_runs} runs"
    )
    print("-> results/dashboard/dash_salvage_apply.html + data/generated/salvage_ap/traces/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
