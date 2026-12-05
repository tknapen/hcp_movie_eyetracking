"""Conservatively cleaned per-TR gaze for every HCP run with an .asc (analysis env).

For every (subject, movie) row of results/dashboard/run_table.csv (the 650 runs with an
in-scanner .asc): hcpet.eyelink.clean_conservative_run on the raw file ->
<out>/conservative/<MOVIE>/<subject>.parquet (one row per TR) and
<out>/conservative/<MOVIE>/<subject>.qa.json (run-level QA, also written on failure).
Then every qa.json is gathered into <out>/conservative_qa.tsv.

Parameters come from configs/qa.yaml `conservative:`; `--set key=value` overrides any of
them (validated against the PI's floors). The parameters used are written to
<out>/conservative/params.json; a rerun with different parameters into the same --out
is refused unless --force (one directory never mixes settings). Resumable: a run with a
qa.json is skipped unless --force. Reads data/raw only; never writes there.

`--dataset offline` runs the same cleaner on the offline replication (21 subjects x 4
movies, desktop EyeLink, left eye; hcpet.offline.load_offline_samples puts each run on the
HCP TR grid from its movie onset) into data/generated/gm_offline by default, so the two
putative training traces are built by one pipeline under one parameter set.

    uv run python scripts/build_conservative_traces.py --jobs 16
    uv run python scripts/build_conservative_traces.py --set dmz_ms=250 --out data/generated/gm_dmz250
    uv run python scripts/build_conservative_traces.py --limit 3 --out /tmp/gm_smoke
    uv run python scripts/build_conservative_traces.py --dataset offline --jobs 16
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import polars as pl

from hcpet.config import (
    ConservativeParams,
    conservative_variant,
    load_conservative_config,
    load_project_config,
    parse_overrides,
)
from hcpet.eyelink import clean_conservative_run, clean_run_samples
from hcpet.offline import load_offline_samples, movie_for_run

OUT = Path("data/generated/gm")
OUT_OFFLINE = Path("data/generated/gm_offline")
# offline events.tsv movie tag -> HCP movie key
OFFLINE_MOVIES = {
    "7T_MOVIE1_CC1": "MOVIE1",
    "7T_MOVIE2_HO1": "MOVIE2",
    "7T_MOVIE3_CC2": "MOVIE3",
    "7T_MOVIE4_HO2": "MOVIE4",
}
RUN_TABLE = Path("results/dashboard/run_table.csv")
META = {
    "MOVIE1": ("AP", "MOV1", 921),
    "MOVIE2": ("PA", "MOV2", 918),
    "MOVIE3": ("PA", "MOV3", 915),
    "MOVIE4": ("AP", "MOV4", 901),
}


RECOVERED_TABLE = Path("data/generated/usability_table_recovered.tsv")


def good_runs() -> tuple[set[str], set[str]]:
    """``(good, recovered_good)``: ``"<subject>_<MOVIE>"`` of the Stage-A GOOD runs, and of
    the runs graded GOOD only by ``build_usability_table.py --recover`` (empty if absent)."""

    def tier_good(path: Path, sep: str) -> set[str]:
        if not path.is_file():
            return set()
        t = pl.read_csv(path, separator=sep, schema_overrides={"subject": pl.String})
        return set(
            t.filter(pl.col("tier") == "good")
            .select(pl.concat_str("subject", "movie", separator="_"))
            .to_series()
        )

    good = tier_good(RUN_TABLE, ",")
    return good, tier_good(RECOVERED_TABLE, "\t") - good


def asc_path(root: Path, subject: str, movie: str) -> Path:
    """The HCP in-scanner EyeLink file of one run."""
    enc, tag, _ = META[movie]
    return (
        root
        / subject
        / "unprocessed"
        / "7T"
        / f"tfMRI_{movie}_{enc}"
        / "LINKED_DATA"
        / "EYETRACKER"
        / f"{subject}_7T_{tag}_eyetrack.asc"
    )


def offline_runs(root: Path) -> list[tuple[str, str, Path]]:
    """``(subject, movie, asc)`` for every offline run whose events name an HCP movie."""
    runs = []
    for sub in sorted(root.glob("sub-*")):
        for run in range(4):
            stem = sub / "func" / f"{sub.name}_run-{run}_task-movie"
            tag = movie_for_run(Path(f"{stem}_events.tsv"))
            if tag in OFFLINE_MOVIES:
                runs.append((sub.name, OFFLINE_MOVIES[tag], Path(f"{stem}.asc")))
    return runs


def clean_one(
    subject: str,
    movie: str,
    asc: Path,
    out: Path,
    params: ConservativeParams,
    dataset: str = "hcp",
) -> str:
    """Clean one run; always leaves a qa.json (with ``error`` set on failure)."""
    d = out / "conservative" / movie
    d.mkdir(parents=True, exist_ok=True)
    enc = META[movie][0] if dataset == "hcp" else "offline"
    qa: dict[str, object] = {"subject": subject, "movie": movie, "encoding": enc}
    n_tr = META[movie][2]
    try:
        if dataset == "hcp":
            run = clean_conservative_run(asc, n_tr=n_tr, params=params)
        else:
            run = clean_run_samples(load_offline_samples(asc, n_tr=n_tr), n_tr=n_tr, params=params)
        run.per_tr.write_parquet(d / f"{subject}.parquet")
        qa |= run.qa | {"error": ""}
    except Exception as exc:  # recorded per run; one bad file must not stop 650
        qa["error"] = f"{type(exc).__name__}: {exc}"
    (d / f"{subject}.qa.json").write_text(json.dumps(qa))
    return f"{movie} {subject} {'FAIL ' + str(qa['error']) if qa['error'] else 'ok'}"


def check_params(out: Path, params: ConservativeParams, *, force: bool) -> None:
    """Refuse to mix settings in one output directory (unless ``force``)."""
    pj = out / "conservative" / "params.json"
    if pj.is_file() and not force:
        old = json.loads(pj.read_text())
        if old != params.model_dump():
            changed = sorted(k for k in old if old.get(k) != params.model_dump().get(k))
            raise SystemExit(
                f"{pj} was written with different parameters ({changed}); "
                "use another --out or --force to re-clean every run"
            )
    pj.parent.mkdir(parents=True, exist_ok=True)
    pj.write_text(json.dumps(params.model_dump(), indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N runs only (smoke)")
    ap.add_argument("--dataset", choices=("hcp", "offline"), default="hcp")
    ap.add_argument("--out", type=Path, default=None, help=f"default {OUT} | {OUT_OFFLINE}")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    args.out = args.out or (OUT if args.dataset == "hcp" else OUT_OFFLINE)
    params = conservative_variant(load_conservative_config(), **parse_overrides(args.overrides))
    check_params(args.out, params, force=args.force)
    if args.dataset == "hcp":
        root = load_project_config().paths.hcp_raw_root
        all_runs = [
            (s, m, asc_path(root, s, m))
            for s, m in pl.read_csv(RUN_TABLE, schema_overrides={"subject": pl.String})
            .select("subject", "movie")
            .filter(pl.col("movie").is_in(list(META)))
            .sort("movie", "subject")
            .iter_rows()
        ]
        source = str(RUN_TABLE)
    else:
        root = load_project_config().paths.offline_raw_root
        all_runs = offline_runs(root)
        source = str(root)
    todo = [
        (s, m, a)
        for s, m, a in all_runs
        if args.force or not (args.out / "conservative" / m / f"{s}.qa.json").is_file()
    ][: args.limit]
    print(f"{len(todo)} runs to clean ({len(all_runs)} in {source}); params {params}", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(clean_one, s, m, a, args.out, params, args.dataset) for s, m, a in todo]
        for f in as_completed(futs):
            print("  " + f.result(), flush=True)

    rows = [
        json.loads(p.read_text()) for p in sorted((args.out / "conservative").glob("*/*.qa.json"))
    ]
    qa = pl.from_dicts(rows, infer_schema_length=None).sort("movie", "subject")
    qa.write_csv(args.out / "conservative_qa.tsv", separator="\t")
    ok = qa.filter(pl.col("error") == "")
    print(
        f"\n{qa.height} runs: {ok.height} cleaned, {qa.height - ok.height} failed; "
        f"usable (clock+markers) {ok['usable'].sum()}; "
        f"median frac_tr_valid {ok['frac_tr_valid'].median():.3f} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
