"""Data-side test: are PA eyeball boxes systematically worse than AP? (analysis env)

Directly compares deepMReye's INPUT quality by phase-encoding direction, to disambiguate the
AP>>PA recovery gap: intrinsic PA distortion (data-limited) vs a pooling artifact (model-side).
For every GOOD run, loads the extracted eyeball box and computes: nonzero fraction, eyeball-voxel
tSNR (temporal mean / temporal std of the top-5% bright voxels), and motion energy (temporal
variance). Groups AP (MOVIE1+MOVIE4) vs PA (MOVIE2+MOVIE3), reports medians + Mann-Whitney.
-> data/generated/encoding_boxquality.parquet + printed verdict.

    uv run python scripts/analysis_encoding_boxquality.py
"""

import pickle
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

DIRS = ["stageB_all", "stageB_prod", "stageB_qc", "stageB_smoke"]
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
PEDIR = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}


def _mask_path(base):
    return next(
        (
            f"data/generated/{d}/mask_{base}.p"
            for d in DIRS
            if Path(f"data/generated/{d}/mask_{base}.p").exists()
        ),
        None,
    )


def metrics(box):
    nz = box.sum(-1) != 0  # voxels ever nonzero
    nzfrac = float(nz.mean())
    if nzfrac < 0.02:
        return {
            "nonzero_frac": nzfrac,
            "eyeball_tsnr": np.nan,
            "motion": np.nan,
            "degenerate": True,
        }
    tmean = box.mean(-1)
    tstd = box.std(-1)
    inbox = tmean[nz]
    thr = np.percentile(inbox, 95)
    eye = nz & (tmean >= thr)  # bright eyeball voxels
    with np.errstate(divide="ignore", invalid="ignore"):
        tsnr = tmean[eye] / tstd[eye]
    return {
        "nonzero_frac": nzfrac,
        "eyeball_tsnr": float(np.nanmedian(tsnr[np.isfinite(tsnr)])),
        "motion": float(np.nanmedian((tstd[eye]) ** 2)),
        "degenerate": False,
    }


def main() -> int:
    good = pl.read_csv("results/dashboard/run_table.csv").filter(pl.col("tier") == "good")
    rows = []
    for r in good.iter_rows(named=True):
        subj, mv = str(r["subject"]), r["movie"]
        if mv not in ENC:
            continue
        base = f"{subj}_7T_tfMRI_{mv}_{PEDIR[mv]}"
        mp = _mask_path(base)
        if mp is None:
            continue
        with Path(mp).open("rb") as fh:
            box = pickle.load(fh)
        m = metrics(box)
        m.update({"subject": subj, "movie": mv, "encoding": ENC[mv]})
        rows.append(m)
        print(
            f"  {base}: enc={ENC[mv]} tSNR={m['eyeball_tsnr']:.2f} nz={m['nonzero_frac']:.2f} "
            f"{'DEGENERATE' if m['degenerate'] else ''}",
            flush=True,
        )
    df = pl.DataFrame(rows)
    df.write_parquet("data/generated/encoding_boxquality.parquet")
    good_df = df.filter(~pl.col("degenerate"))
    ap = good_df.filter(pl.col("encoding") == "AP")
    pa = good_df.filter(pl.col("encoding") == "PA")
    print("\n===== AP vs PA eyeball-box quality (non-degenerate GOOD runs) =====")
    print(f"n: AP={ap.height} PA={pa.height} | degenerate boxes: {df['degenerate'].sum()}")
    for col in ["eyeball_tsnr", "motion", "nonzero_frac"]:
        a, p = ap[col].drop_nulls().to_numpy(), pa[col].drop_nulls().to_numpy()
        _, pv = stats.mannwhitneyu(a, p, alternative="two-sided")
        print(
            f"  {col:14s}: AP median={np.median(a):.3f}  PA median={np.median(p):.3f}  "
            f"ratio(PA/AP)={np.median(p) / np.median(a):.2f}  Mann-Whitney p={pv:.3g}"
        )
    print(
        "\nVERDICT: if PA tSNR is significantly LOWER, PA input is degraded (intrinsic, data-limited);"
    )
    print("if AP~PA, the recovery gap is a model/pooling effect, not the input.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
