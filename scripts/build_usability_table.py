"""Stage A — build the per-subject x run usability table (the deepMReye LSO contract).

For each HCP movie run: parse + align + clean (Stage A), then score QA on movie-content TRs
and assign the 3-tier GOOD / USABLE-WITH-CARE / UNUSABLE label vs the cached offline C̄.
Writes ``data/generated/usability_table.tsv``.

Prereqs: cut lists in ``configs/movie_segments/`` and the cached C̄ in
``data/generated/cbar/`` (run ``scripts/build_cbar.py`` first). The full run is a long
batch (~588 runs); use ``--limit``/``--movies`` for a subset, or wire into a SLURM job.

    uv run python scripts/build_usability_table.py --limit 20
"""

import argparse
from pathlib import Path

import polars as pl

from hcpet import segments
from hcpet.config import load_project_config, load_qa_config
from hcpet.eyelink import clean, compute_qa, parse_and_align

CBAR_DIR = Path("data/generated/cbar")
OUT = Path("data/generated/usability_table.tsv")
# project.yaml movie key -> (run dir suffix, MOV tag, n_tr)
MOVIES = {
    "MOVIE1": ("tfMRI_MOVIE1_AP", "MOV1", 921),
    "MOVIE2": ("tfMRI_MOVIE2_PA", "MOV2", 918),
    "MOVIE3": ("tfMRI_MOVIE3_PA", "MOV3", 915),
    "MOVIE4": ("tfMRI_MOVIE4_AP", "MOV4", 901),
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movies", nargs="+", default=list(MOVIES), choices=list(MOVIES))
    p.add_argument("--limit", type=int, default=0, help="max subjects per movie (0 = all)")
    args = p.parse_args()

    hcp_root = load_project_config().paths.hcp_raw_root
    qa = load_qa_config()
    rows: list[dict] = []
    for movie in args.movies:
        run_dir, mov_tag, n_tr = MOVIES[movie]
        cbar_path = CBAR_DIR / f"{movie}.parquet"
        if not cbar_path.is_file():
            print(f"{movie}: no C̄ at {cbar_path} (run build_cbar.py) — skipping")
            continue
        cbar = pl.read_parquet(cbar_path)
        seg = segments.build_segment_table(movie, n_tr)
        subjects = sorted(d.name for d in hcp_root.iterdir() if d.is_dir() and d.name.isdigit())
        if args.limit:
            subjects = subjects[: args.limit]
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
                continue
            try:
                aligned = parse_and_align(asc, n_tr_expected=n_tr)
                cleaned = clean(aligned)
            except Exception as exc:
                rows.append(
                    {"subject": subj, "movie": movie, "tier": "unusable", "error": str(exc)[:80]}
                )
                continue
            m = compute_qa(
                cleaned.trace,
                segments=seg,
                normative=cbar,
                thresholds=qa,
                clock_ok=aligned.clock_ok,
            )
            rows.append({"subject": subj, "movie": movie, **m})
            print(
                f"{subj} {movie}: tier={m['tier']} valid={m['valid_fraction']:.2f} "
                f"corr_x={m['corr_to_normative_x']:.2f} corr_y={m['corr_to_normative_y']:.2f}"
            )

    table = pl.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(OUT, separator="\t")
    if "tier" in table.columns:
        print("\ntier counts:")
        print(table.group_by("tier").len().sort("len", descending=True))
        good = table.filter(pl.col("tier") == "good")
        print(
            f"GOOD runs: {good.height}; GOOD subjects: {good['subject'].n_unique() if good.height else 0}"
        )
    print(f"-> {OUT} ({table.height} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
