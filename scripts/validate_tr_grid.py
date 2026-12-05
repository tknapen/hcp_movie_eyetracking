"""Validate the fitted TR grid against the real TRIALID markers (analysis env, CPU).

49 HCP runs carry only ``TRIALID 1`` (16 at 500 Hz, 33 at 1 kHz). The conservative
cleaner gives them a TR grid fitted from that one marker (hcpet.conservative.tr_grid,
``tr_clock_ms`` = the median TR length on the EyeLink clock). This script measures what
that costs, on every run that HAS all its markers: clean it twice under the baseline
parameters, once with the markers and once from ``TRIALID 1`` alone on the fitted grid,
and compare the two per-TR paths.

It also re-derives ``tr_clock_ms``: the least-squares TR length of every full-marker run.

Writes <out>/tr_grid_validation.tsv (one row per run) and prints a summary.

    uv run python scripts/validate_tr_grid.py --jobs 32
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.config import load_conservative_config, load_project_config
from hcpet.conservative import pearson_finite
from hcpet.eyelink import clean_run_samples, load_run_samples

sys.path.insert(0, str(Path(__file__).parent))
from build_conservative_traces import META, RUN_TABLE, asc_path

OUT = Path("data/generated/gm")


def validate_one(subject: str, movie: str, asc: Path) -> dict[str, object]:
    row: dict[str, object] = {"subject": subject, "movie": movie}
    n_tr = META[movie][2]
    params = load_conservative_config()
    try:
        s = load_run_samples(asc)
    except Exception as exc:
        return row | {"error": f"{type(exc).__name__}: {exc}"}
    present = (s.trialid >= 1) & (s.trialid <= n_tr)
    row |= {"sampling_rate_hz": s.sampling_rate_hz, "n_markers": int(present.sum())}
    if present.sum() != n_tr:
        return row | {"error": "incomplete markers"}
    k, t = s.trialid[present], s.onset_ms[present]
    slope = float(np.polyfit(k, t, 1)[0])
    one = dataclasses.replace(s, trialid=s.trialid[:1], onset_ms=s.onset_ms[:1])
    a = clean_run_samples(s, n_tr=n_tr, params=params)
    b = clean_run_samples(one, n_tr=n_tr, params=params)
    pa = a.per_tr.select("gaze_x_dva_c", "gaze_y_dva_c").fill_null(np.nan).to_numpy()
    pb = b.per_tr.select("gaze_x_dva_c", "gaze_y_dva_c").fill_null(np.nan).to_numpy()
    fa, fb = np.isfinite(pa).all(1), np.isfinite(pb).all(1)
    both = fa & fb
    all_trs = np.ones(n_tr, dtype=bool)
    d = np.hypot(*(pa[both] - pb[both]).T) if both.any() else np.array([np.nan])
    grid = b.qa
    return row | {
        "error": "",
        "slope_ms": slope,
        "grid_end_offset_ms": float(t[-1] - (t[0] + (n_tr - 1) * params.tr_clock_ms)),
        "fitted_usable": bool(grid["usable"]),
        "usable": bool(a.qa["usable"]),
        "frac_tr_valid": float(fa.mean()),
        "frac_tr_valid_fitted": float(fb.mean()),
        "validity_agree": float((fa == fb).mean()),
        "r_x": pearson_finite(pa[:, 0], pb[:, 0], all_trs, min_n=params.min_scored_trs),
        "r_y": pearson_finite(pa[:, 1], pb[:, 1], all_trs, min_n=params.min_scored_trs),
        "median_diff_dva": float(np.median(d)),
        "p95_diff_dva": float(np.percentile(d, 95)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    root = load_project_config().paths.hcp_raw_root
    runs = (
        pl.read_csv(RUN_TABLE, schema_overrides={"subject": pl.String})
        .select("subject", "movie")
        .filter(pl.col("movie").is_in(list(META)))
        .sort("movie", "subject")
        .rows()[: args.limit]
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(validate_one, s, m, asc_path(root, s, m)) for s, m in runs]
        rows = [f.result() for f in as_completed(futs)]
    df = pl.from_dicts(rows, infer_schema_length=None).sort("movie", "subject")
    args.out.mkdir(parents=True, exist_ok=True)
    df.write_csv(args.out / "tr_grid_validation.tsv", separator="\t")
    ok = df.filter(pl.col("error") == "")
    print(f"{ok.height} full-marker runs of {df.height}")
    print(
        ok.select(
            pl.col("slope_ms").median().alias("slope_median"),
            pl.col("slope_ms").quantile(0.05).alias("slope_p05"),
            pl.col("slope_ms").quantile(0.95).alias("slope_p95"),
        )
    )
    good = ok.filter(pl.col("usable"))
    print(f"{good.height} usable with markers; fitted grid usable: {good['fitted_usable'].sum()}")
    q = [0.0, 0.05, 0.5, 0.95, 1.0]
    for c in ("grid_end_offset_ms", "r_x", "r_y", "validity_agree", "median_diff_dva"):
        v = good[c].drop_nulls().drop_nans()
        print(f"  {c:22s}", " ".join(f"{v.quantile(x):9.4f}" for x in q))
    by_rate = good.group_by("sampling_rate_hz").agg(
        pl.len(), pl.col("r_x").median(), pl.col("r_y").median(), pl.col("median_diff_dva").median()
    )
    print(by_rate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
