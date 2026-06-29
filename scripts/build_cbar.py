"""Build and cache the offline normative trace C̄ for every movie.

Parses the offline runs for each movie, resamples to the 1 Hz movie grid, and writes the
per-movie group-median trace + inter-subject dispersion to
``data/generated/cbar/<movie>.parquet`` (the Stage-A ``corr_to_normative`` target and a
Stage-D prior). Run once (a ~15-20 min batch over the 21x4 offline runs):

    uv run python scripts/build_cbar.py

See docs/PLAN.md Stage C and src/hcpet/offline.py.
"""

from pathlib import Path

from hcpet import offline
from hcpet.config import load_project_config

OFFLINE_ROOT = Path("/tank/shared/2025/K3/data/bids")
OUT_DIR = Path("data/generated/cbar")
# offline movie tag (events.tsv) -> (project.yaml movie key, n_tr)
MOVIES = {
    "7T_MOVIE1_CC1": ("MOVIE1", 921),
    "7T_MOVIE2_HO1": ("MOVIE2", 918),
    "7T_MOVIE3_CC2": ("MOVIE3", 915),
    "7T_MOVIE4_HO2": ("MOVIE4", 901),
}


def main() -> int:
    _ = load_project_config()  # validate config early
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for tag, (movie, n_tr) in MOVIES.items():
        grids = []
        for sub in sorted(OFFLINE_ROOT.glob("sub-*")):
            for run in range(4):
                ev = sub / "func" / f"{sub.name}_run-{run}_task-movie_events.tsv"
                if offline.movie_for_run(ev) != tag:
                    continue
                asc = sub / "func" / f"{sub.name}_run-{run}_task-movie.asc"
                if not asc.is_file():
                    continue
                try:
                    r = offline.parse_offline(asc, eye="left", movie_duration_s=float(n_tr))
                except Exception as exc:
                    print(f"  skip {sub.name} run-{run}: {exc}")
                    break
                grids.append(offline.to_second_grid(r.trace, n_seconds=n_tr))
                break
        cbar = offline.build_normative(grids, tag)
        out = OUT_DIR / f"{movie}.parquet"
        cbar.write_parquet(out)
        print(f"{movie}: C̄ from {len(grids)} subjects -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
