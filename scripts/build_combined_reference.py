"""The third putative training trace: the median of every valid trace, in-scanner + offline.

The PI (2026-12-05): "a third putative training set based on all possible valid traces,
even combining in scanner and offline gaze samples for maximal median robustness".

Contributors, per movie: every in-scanner run that cleaned, passed the clock/marker gates
and kept >= contrib_min_tr_frac of its TRs, WHATEVER its Stage-A tier (the usable pool),
plus every offline run that contributes to the offline reference. Each contributes its
centred per-TR path from the same conservative cleaner (build_conservative_traces.py, one
parameter set for both datasets); the label is the per-axis nanmedian across them (NaN
below min_contrib), re-centred, exactly like the other two references.

Writes <out>/reference/: runs.tsv (contributors and their dataset), median/<MOVIE>.npy
(+ _n, _mad), checks.tsv (support, split-half, LOO r, r with the GOOD-pool and offline
medians and with C-bar), params.json.

    uv run python scripts/build_combined_reference.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.config import ConservativeParams
from hcpet.conservative import center_run, group_median_path, pearson_finite
from hcpet.gmsweep import reference_metrics

sys.path.insert(0, str(Path(__file__).parent))
from build_gaze_reference import GEN, NTR, SUBJ, content_mask, paths

PARAM_KEYS_MAY_DIFFER = ("truth_pool", "include_recovered")


def pool(gm: Path, movie: str, *, rule: str, min_tr_frac: float) -> list[str]:
    runs = pl.read_csv(gm / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ)
    runs = runs.filter(pl.col("movie") == movie)
    if rule == "contributor":
        return sorted(runs.filter(pl.col("contributor"))["subject"])
    ok = (
        (pl.col("error").fill_null("") == "")
        & pl.col("usable").fill_null(False)
        & (pl.col("frac_tr_valid").fill_null(0.0) >= min_tr_frac)
    )
    return sorted(runs.filter(ok)["subject"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hcp", type=Path, default=GEN / "gm")
    ap.add_argument("--offline", type=Path, default=GEN / "gm_offline")
    ap.add_argument("--out", type=Path, default=GEN / "gm_combined")
    args = ap.parse_args(argv)
    pj = {
        k: json.loads((v / "reference" / "params.json").read_text())
        for k, v in (("hcp", args.hcp), ("offline", args.offline))
    }
    diff = sorted(
        k
        for k in pj["hcp"]
        if k not in PARAM_KEYS_MAY_DIFFER and pj["hcp"][k] != pj["offline"].get(k)
    )
    if diff:
        raise SystemExit(f"in-scanner and offline traces were cleaned differently: {diff}")
    params = ConservativeParams(**pj["hcp"])
    ref = args.out / "reference"
    (ref / "median").mkdir(parents=True, exist_ok=True)

    run_rows, checks = [], []
    for mv in NTR:
        content = content_mask(mv)
        allm = np.ones(NTR[mv], bool)
        h = pool(args.hcp, mv, rule="usable", min_tr_frac=params.contrib_min_tr_frac)
        o = pool(args.offline, mv, rule="contributor", min_tr_frac=params.contrib_min_tr_frac)
        st = np.concatenate([paths(args.hcp, mv, h), paths(args.offline, mv, o)])
        run_rows += [{"dataset": "hcp", "movie": mv, "subject": s} for s in h]
        run_rows += [{"dataset": "offline", "movie": mv, "subject": s} for s in o]
        cb = pl.read_parquet(GEN / "cbar" / f"{mv}.parquet").select("gaze_x_dva", "gaze_y_dva")
        m = reference_metrics(
            st,
            cbar=cb.to_numpy().astype(np.float64),
            content=content,
            min_contrib=params.min_contrib,
        )
        med = group_median_path(st, min_contrib=params.min_contrib)
        label = m["label"]
        np.save(ref / "median" / f"{mv}.npy", label)
        np.save(ref / "median" / f"{mv}_n.npy", med.n_contrib)
        np.save(ref / "median" / f"{mv}_mad.npy", med.mad)
        others = {
            k: np.load(v / "reference" / "median" / f"{mv}.npy")
            for k, v in (("good", args.hcp), ("offline", args.offline))
        }
        row = {
            "movie": mv,
            "n_hcp": len(h),
            "n_offline": len(o),
            "n_per_tr_min": m["n_per_tr_min"],
            "n_per_tr_median": m["n_per_tr_median"],
            "frac_tr_label": m["frac_tr_label"],
            "split_half_x": m["split_half_x"],
            "split_half_y": m["split_half_y"],
            "loo_r_median": m["loo_r_median"],
            "r_cbar_x": m["r_cbar_x"],
            "r_cbar_y": m["r_cbar_y"],
        }
        for k, v in others.items():
            for a, ax in enumerate("xy"):
                row[f"r_{k}_{ax}"] = pearson_finite(label[:, a], v[:, a], allm, min_n=100)
        # the in-scanner-only half of this pool, for the share the offline runs move it
        hm = center_run(group_median_path(st[: len(h)], min_contrib=params.min_contrib).median)[0]
        for a, ax in enumerate("xy"):
            row[f"r_hcp_usable_{ax}"] = pearson_finite(label[:, a], hm[:, a], allm, min_n=100)
        checks.append(row)

    pl.DataFrame(run_rows).write_csv(ref / "runs.tsv", separator="\t")
    chk = pl.DataFrame(checks)
    chk.write_csv(ref / "checks.tsv", separator="\t")
    (ref / "params.json").write_text(
        json.dumps(params.model_dump() | {"pool": "hcp usable + offline"}, indent=1)
    )
    with pl.Config(tbl_cols=-1, tbl_width_chars=250):
        print(chk)
    print(f"-> {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
