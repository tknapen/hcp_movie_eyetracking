"""Cross-cohort smoke validation: compare the two *direct* eye-tracking datasets.

Runs Stage A (in-scanner HCP EyeLink) and Stage C (offline binocular replication) on one
HCP movie and compares them on the shared 1 Hz movie grid:

  HCP A+ (per subject)  vs  offline normative C̄  ->  r_x, r_y, median Euclidean error
  offline leave-one-subject-out ceiling           ->  the best any trace can do vs C̄
  validation lag (HCP A+ vs C̄)                    ->  should peak at 0 (+/- 1 TR)

This is a *smoke* check (a handful of subjects), not the full validation matrix — it
exercises the whole pipeline end to end on real data. It needs the lab data roots and is
NOT part of ``just check`` (which stays synthetic/offline). Run on the server:

    uv run python scripts/validate_stages.py --movie MOVIE2_HO1 --n-offline 12 --n-hcp 3

See docs/PLAN.md Stage A/C/D-aim-1 and docs/stage_ac_progress.md.
"""

import argparse
from pathlib import Path

import polars as pl

from hcpet import offline
from hcpet.config import load_project_config
from hcpet.eyelink import process_run
from hcpet.offline import (
    build_normative,
    parse_offline,
    stimulus_drivenness_ceiling,
    to_second_grid,
)
from hcpet.validate import cross_method_metrics

OFFLINE_ROOT = Path("/tank/shared/2025/K3/data/bids")
# HCP movie key (project.yaml) -> (run dir suffix, MOV tag, expected n_tr)
HCP_MOVIE = {
    "MOVIE1_CC1": ("tfMRI_MOVIE1_AP", "MOV1", 921),
    "MOVIE2_HO1": ("tfMRI_MOVIE2_PA", "MOV2", 918),
    "MOVIE3_CC2": ("tfMRI_MOVIE3_PA", "MOV3", 915),
    "MOVIE4_HO2": ("tfMRI_MOVIE4_AP", "MOV4", 901),
}


def offline_cbar(movie_tag: str, n_seconds: int, k: int) -> tuple[pl.DataFrame, list[pl.DataFrame]]:
    """Build the offline normative C̄ for one movie from up to ``k`` subjects."""
    target = movie_tag if movie_tag.startswith("7T_") else f"7T_{movie_tag}"
    grids: list[pl.DataFrame] = []
    for sub in sorted(OFFLINE_ROOT.glob("sub-*")):
        for run in range(4):
            ev = sub / "func" / f"{sub.name}_run-{run}_task-movie_events.tsv"
            if offline.movie_for_run(ev) != target:
                continue
            asc = sub / "func" / f"{sub.name}_run-{run}_task-movie.asc"
            if not asc.is_file():
                continue
            run_obj = parse_offline(asc, eye="left", movie_duration_s=float(n_seconds))
            grids.append(to_second_grid(run_obj.trace, n_seconds=n_seconds))
            print(
                f"  offline {sub.name} run-{run}: valid={run_obj.valid_fraction:.2f} flicker={run_obj.flicker_fraction:.2f}"
            )
            break
        if len(grids) >= k:
            break
    return build_normative(grids, movie_tag), grids


def hcp_subjects_for_movie(mov_tag: str, eyefrac_min: float, limit: int) -> list[str]:
    """High-eyefrac HCP subject IDs for a movie, from the Gate-0 summary TSV."""
    tsv = Path("data/generated/gate0_summary.tsv")
    if not tsv.is_file():
        return []
    df = pl.read_csv(tsv, separator="\t", infer_schema_length=2000)
    run_key = "MOVIE" + mov_tag[-1]
    sel = (
        df.filter((pl.col("run") == run_key) & (pl.col("eyefrac") >= eyefrac_min))
        .sort("eyefrac", descending=True)
        .head(limit)
    )
    return [str(s) for s in sel["subject"].to_list()]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movie", default="MOVIE2_HO1", choices=list(HCP_MOVIE))
    p.add_argument("--n-offline", type=int, default=12)
    p.add_argument("--n-hcp", type=int, default=3)
    p.add_argument("--eyefrac-min", type=float, default=90.0)
    p.add_argument(
        "--max-lag", type=int, default=10, help="widen to probe a large clock/version offset"
    )
    args = p.parse_args()

    run_dir, mov_tag, n_tr = HCP_MOVIE[args.movie]
    print(f"== {args.movie} (n_tr={n_tr}) ==")

    print(f"Stage C: building offline C̄ from up to {args.n_offline} subjects...")
    cbar, grids = offline_cbar(args.movie, n_seconds=n_tr, k=args.n_offline)
    ceiling = stimulus_drivenness_ceiling(grids)
    print(
        f"  C̄ from {len(grids)} subjects; LOO ceiling r_x={ceiling['ceiling_r_x']:.2f} r_y={ceiling['ceiling_r_y']:.2f}"
    )

    hcp_root = load_project_config().paths.hcp_raw_root
    subjects = hcp_subjects_for_movie(mov_tag, args.eyefrac_min, args.n_hcp)
    print(f"Stage A: {len(subjects)} HCP subjects {subjects}")
    rows = []
    for subj in subjects:
        asc = (
            hcp_root
            / subj
            / "unprocessed"
            / "7T"
            / run_dir
            / "LINKED_DATA"
            / "EYETRACKER"
            / f"{subj}_7T_{mov_tag}_eyetrack.asc"
        )
        if not asc.is_file():
            print(f"  {subj}: missing {asc.name}")
            continue
        _, cleaned, grid = process_run(asc, n_tr_expected=n_tr)
        m = cross_method_metrics(grid, cbar, label_left=f"hcp-{subj}", label_right="offline-Cbar")
        lag = offline.alignment_lag_test(grid, cbar, max_lag_tr=args.max_lag)
        # correlation after applying the best lag (does a shift recover agreement?)
        shifted = grid.with_columns((pl.col("tr") + lag).alias("tr"))
        m_lag = cross_method_metrics(shifted, cbar)
        rows.append(
            {
                "subject": subj,
                "valid": round(cleaned.valid_fraction, 2),
                "flicker": round(cleaned.flicker_fraction, 2),
                "r_x": round(m["r_x"], 2),
                "r_y": round(m["r_y"], 2),
                "med_err_dva": round(m["median_euclidean_error_dva"], 2),
                "lag_tr": lag,
                "r_x@lag": round(m_lag["r_x"], 2),
                "r_y@lag": round(m_lag["r_y"], 2),
            }
        )
        print(
            f"  {subj}: valid={cleaned.valid_fraction:.2f} flicker={cleaned.flicker_fraction:.2f} "
            f"r_x={m['r_x']:.2f} r_y={m['r_y']:.2f} med_err={m['median_euclidean_error_dva']:.2f}dva "
            f"lag={lag} r_x@lag={m_lag['r_x']:.2f} r_y@lag={m_lag['r_y']:.2f}"
        )
    print("\n== summary ==")
    print(pl.DataFrame(rows) if rows else "(no HCP runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
