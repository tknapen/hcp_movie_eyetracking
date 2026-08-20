"""Compare PA deepMReye recovery WITH vs WITHOUT topup distortion correction (analysis env).

For each topup-tested PA run (data/generated/topup_test/<SUBJ>_<MOVIE>/), scores the corrected and
uncorrected predictions against the subject's own EyeLink A+ (recovery r) and reports the eyeball-box
tSNR change. The decisive number: if corrected r >> uncorrected r (~0.25), PA is salvageable with
topup and must NOT be discarded. -> results/dashboard/dash_topup.html + printed table.

    uv run python scripts/topup_compare.py
"""

import pickle
from pathlib import Path

import numpy as np
import polars as pl

from hcpet import segments

NTR = {"MOVIE2": 918, "MOVIE3": 915}
LABELS = Path("data/generated/labels_all")
TOPUP = Path("data/generated/topup_test")
_cache = {}


def _content(mv):
    if mv not in _cache:
        _cache[mv] = segments.content_tr_mask(segments.build_segment_table(mv, NTR[mv])).to_numpy()
    return _cache[mv]


def _r(a, b, m):
    ok = m & np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else np.nan


def _recov(pred, subj, mv):
    n = NTR[mv]
    lab = LABELS / f"{mv}_{subj}.npy"
    if not lab.is_file():
        return np.nan
    a = np.nanmedian(np.load(lab), axis=1)
    px, py = np.full(n, np.nan), np.full(n, np.nan)
    k = min(n, pred.shape[0])
    px[:k], py[:k] = pred[:k, 0], pred[:k, 1]
    c = _content(mv)
    return float(np.nanmean([_r(px, a[:, 0], c), _r(py, a[:, 1], c)]))


def _tsnr(maskpath):
    if maskpath is None or not Path(maskpath).is_file():
        return np.nan
    with Path(maskpath).open("rb") as fh:
        box = pickle.load(fh)
    nz = box.sum(-1) != 0
    if nz.mean() < 0.02:
        return np.nan
    tmean, tstd = box.mean(-1), box.std(-1)
    eye = nz & (tmean >= np.percentile(tmean[nz], 95))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = tmean[eye] / tstd[eye]
    return float(np.nanmedian(v[np.isfinite(v)]))


def _umask(subj, mv):
    base = f"{subj}_7T_tfMRI_{mv}_PA"
    return next(
        (
            f"data/generated/{d}/mask_{base}.p"
            for d in ("stageB_all", "stageB_prod", "stageB_qc", "stageB_pa")
            if Path(f"data/generated/{d}/mask_{base}.p").is_file()
        ),
        None,
    )


def main() -> int:
    rows = []
    for d in sorted(TOPUP.glob("*_MOVIE*")):
        subj, mv = d.name.split("_")
        if not (d / "pred_corrected.npy").is_file():
            continue
        rc = _recov(np.load(d / "pred_corrected.npy"), subj, mv)
        ru = (
            _recov(np.load(d / "pred_uncorrected.npy"), subj, mv)
            if (d / "pred_uncorrected.npy").is_file()
            else np.nan
        )
        rows.append(
            {
                "subject": subj,
                "movie": mv,
                "r_uncorrected": ru,
                "r_corrected": rc,
                "delta_r": rc - ru,
                "tsnr_uncorr": _tsnr(_umask(subj, mv)),
                "tsnr_corr": _tsnr(d / f"mask_{subj}_{mv}_corrected.p"),
            }
        )
    if not rows:
        print("no corrected predictions yet")
        return 0
    df = pl.DataFrame(rows)
    df.write_csv(TOPUP / "topup_compare.csv")
    mu = float(np.nanmean(df["r_uncorrected"].to_numpy()))
    mc = float(np.nanmean(df["r_corrected"].to_numpy()))
    print(df)
    print(
        f"\nPA recovery vs A+:  uncorrected {mu:.3f}  ->  topup-corrected {mc:.3f}  (delta {mc - mu:+.3f})"
    )
    print(
        f"eyeball tSNR: uncorr {np.nanmean(df['tsnr_uncorr']):.1f} -> corr {np.nanmean(df['tsnr_corr']):.1f}"
    )
    verdict = (
        "TOPUP RESCUES PA -> do NOT discard; add distortion correction to the pipeline"
        if mc - mu > 0.15
        else "topup does not rescue PA -> PA deficit is not (only) uncorrected distortion"
    )
    print(f"VERDICT: {verdict}")
    html = f"""<html><head><meta charset=utf-8><title>Topup vs no-topup (PA)</title>
<style>body{{font-family:sans-serif;max-width:900px;margin:2em auto}}td,th{{padding:4px 12px;border-bottom:1px solid #eee}}.big{{font-size:18px;font-weight:700}}</style></head><body>
<h1>Does topup distortion correction rescue PA deepMReye recovery?</h1>
<p class="big">PA recovery vs own EyeLink: uncorrected {mu:.2f} &rarr; topup-corrected {mc:.2f} (&Delta;{mc - mu:+.2f}). {verdict}.</p>
<table><tr><th>subject</th><th>movie</th><th>r uncorrected</th><th>r corrected</th><th>&Delta;r</th><th>tSNR unc&rarr;corr</th></tr>
{"".join(f"<tr><td>{r['subject']}</td><td>{r['movie']}</td><td>{r['r_uncorrected']:.3f}</td><td>{r['r_corrected']:.3f}</td><td>{r['delta_r']:+.3f}</td><td>{r['tsnr_uncorr']:.1f}&rarr;{r['tsnr_corr']:.1f}</td></tr>" for r in rows)}
</table></body></html>"""
    Path("results/dashboard/dash_topup.html").write_text(html)
    print("-> results/dashboard/dash_topup.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
