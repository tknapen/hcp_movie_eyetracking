"""Stage A — build the per-subject x run usability table (the deepMReye LSO contract).

For each HCP movie run: parse + align + clean (Stage A), then score QA on movie-content TRs
and assign the 3-tier GOOD / USABLE-WITH-CARE / UNUSABLE label vs the cached offline C̄.
Writes ``data/generated/usability_table.tsv``.

``--recover`` grades only the runs that table could not: those that failed to parse (the
68 remote-mode ``HTARGET`` files, 500 Hz, now parsed by ``hcpet.io.strip_htarget``) and
those with too few content TRs (incomplete ``TRIALID`` markers, now on a fitted TR grid,
``hcpet.conservative.tr_grid``). It writes ``data/generated/usability_table_recovered.tsv``
and leaves the original table, and so the Stage-B pools built from it, untouched. The
group-median scripts add its GOOD runs when ``include_recovered`` (configs/qa.yaml).

Prereqs: cut lists in ``configs/movie_segments/`` and the cached C̄ in
``data/generated/cbar/`` (run ``scripts/build_cbar.py`` first). The full run is a long
batch (~650 runs); use ``--limit``/``--movies`` for a subset, ``--jobs`` to parallelise.

    uv run python scripts/build_usability_table.py --limit 20
    uv run python scripts/build_usability_table.py --recover --jobs 24
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import polars as pl

from hcpet import segments
from hcpet.config import load_conservative_config, load_project_config, load_qa_config
from hcpet.eyelink import clean, compute_qa, parse_and_align

CBAR_DIR = Path("data/generated/cbar")
OUT = Path("data/generated/usability_table.tsv")
OUT_RECOVERED = Path("data/generated/usability_table_recovered.tsv")
# project.yaml movie key -> (run dir suffix, MOV tag, n_tr)
MOVIES = {
    "MOVIE1": ("tfMRI_MOVIE1_AP", "MOV1", 921),
    "MOVIE2": ("tfMRI_MOVIE2_PA", "MOV2", 918),
    "MOVIE3": ("tfMRI_MOVIE3_PA", "MOV3", 915),
    "MOVIE4": ("tfMRI_MOVIE4_AP", "MOV4", 901),
}


def asc_for(hcp_root: Path, subj: str, movie: str) -> Path:
    run_dir, mov_tag, _ = MOVIES[movie]
    return (
        hcp_root
        / subj
        / "unprocessed"
        / "7T"
        / run_dir
        / "LINKED_DATA"
        / "EYETRACKER"
        / f"{subj}_7T_{mov_tag}_eyetrack.asc"
    )


def grade_one(subj: str, movie: str, asc: Path, *, fit_grid: bool) -> dict:
    """Stage-A QA + tier of one run (``tier = unusable`` with ``error`` on failure)."""
    n_tr = MOVIES[movie][2]
    try:
        cp = load_conservative_config()
        aligned = parse_and_align(
            asc,
            n_tr_expected=n_tr,
            fit_grid=fit_grid,
            tr_clock_ms=cp.tr_clock_ms,
            grid_resid_max_ms=cp.grid_resid_max_ms,
        )
        cleaned = clean(aligned)
    except Exception as exc:
        return {"subject": subj, "movie": movie, "tier": "unusable", "error": str(exc)[:80]}
    m = compute_qa(
        cleaned.trace,
        segments=segments.build_segment_table(movie, n_tr),
        normative=pl.read_parquet(CBAR_DIR / f"{movie}.parquet"),
        thresholds=load_qa_config(),
        clock_ok=aligned.clock_ok,
    )
    return {
        "subject": subj,
        "movie": movie,
        **m,
        "srate": aligned.sampling_rate_hz,
        "n_markers": aligned.n_trials,
        "tr_grid": aligned.tr_grid,
    }


def recover_targets(table: Path) -> list[tuple[str, str]]:
    """Runs the original table could not grade: a parse error or too few content TRs."""
    t = pl.read_csv(table, separator="\t", schema_overrides={"subject": pl.String})
    full = t.group_by("movie").agg(pl.col("n_content_tr").max().alias("full"))
    t = t.join(full, on="movie")
    bad = pl.col("error").is_not_null() | (pl.col("n_content_tr") < pl.col("full"))
    return list(t.filter(bad).select("subject", "movie").sort("movie", "subject").rows())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movies", nargs="+", default=list(MOVIES), choices=list(MOVIES))
    p.add_argument("--limit", type=int, default=0, help="max subjects per movie (0 = all)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--recover",
        action="store_true",
        help=f"grade only the runs {OUT} could not, on a fitted TR grid -> {OUT_RECOVERED}",
    )
    args = p.parse_args()

    hcp_root = load_project_config().paths.hcp_raw_root
    for movie in args.movies:
        if not (CBAR_DIR / f"{movie}.parquet").is_file():
            raise SystemExit(f"{movie}: no C̄ in {CBAR_DIR} (run build_cbar.py)")
    if args.recover:
        todo = [(s, m) for s, m in recover_targets(OUT) if m in args.movies]
        out = OUT_RECOVERED
    else:
        subjects = sorted(d.name for d in hcp_root.iterdir() if d.is_dir() and d.name.isdigit())
        if args.limit:
            subjects = subjects[: args.limit]
        todo = [(s, m) for m in args.movies for s in subjects if asc_for(hcp_root, s, m).is_file()]
        out = OUT
    print(f"{len(todo)} runs to grade -> {out}", flush=True)

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(args.jobs, 1)) as ex:
        futs = [
            ex.submit(grade_one, s, m, asc_for(hcp_root, s, m), fit_grid=args.recover)
            for s, m in todo
        ]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            if r.get("error"):
                print(f"{r['subject']} {r['movie']}: unusable ({r['error']})", flush=True)
            else:
                print(
                    f"{r['subject']} {r['movie']}: tier={r['tier']} grid={r['tr_grid']} "
                    f"valid={r['valid_fraction']:.2f} corr_x={r['corr_to_normative_x']:.2f} "
                    f"corr_y={r['corr_to_normative_y']:.2f}",
                    flush=True,
                )

    table = pl.from_dicts(rows, infer_schema_length=None).sort("movie", "subject")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(out, separator="\t")
    if "tier" in table.columns:
        print("\ntier counts:")
        print(table.group_by("tier").len().sort("len", descending=True))
        good = table.filter(pl.col("tier") == "good")
        n_subj = good["subject"].n_unique() if good.height else 0
        print(f"GOOD runs: {good.height}; GOOD subjects: {n_subj}")
    print(f"-> {out} ({table.height} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
