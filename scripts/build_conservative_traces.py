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

    uv run python scripts/build_conservative_traces.py --jobs 16
    uv run python scripts/build_conservative_traces.py --set dmz_ms=250 --out data/generated/gm_dmz250
    uv run python scripts/build_conservative_traces.py --limit 3 --out /tmp/gm_smoke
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
from hcpet.eyelink import clean_conservative_run

OUT = Path("data/generated/gm")
RUN_TABLE = Path("results/dashboard/run_table.csv")
META = {
    "MOVIE1": ("AP", "MOV1", 921),
    "MOVIE2": ("PA", "MOV2", 918),
    "MOVIE3": ("PA", "MOV3", 915),
    "MOVIE4": ("AP", "MOV4", 901),
}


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


def clean_one(subject: str, movie: str, asc: Path, out: Path, params: ConservativeParams) -> str:
    """Clean one run; always leaves a qa.json (with ``error`` set on failure)."""
    d = out / "conservative" / movie
    d.mkdir(parents=True, exist_ok=True)
    qa: dict[str, object] = {"subject": subject, "movie": movie, "encoding": META[movie][0]}
    try:
        run = clean_conservative_run(asc, n_tr=META[movie][2], params=params)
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
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    params = conservative_variant(load_conservative_config(), **parse_overrides(args.overrides))
    check_params(args.out, params, force=args.force)
    root = load_project_config().paths.hcp_raw_root
    runs = (
        pl.read_csv(RUN_TABLE, schema_overrides={"subject": pl.String})
        .select("subject", "movie")
        .filter(pl.col("movie").is_in(list(META)))
        .sort("movie", "subject")
    )
    todo = [
        (s, m)
        for s, m in runs.iter_rows()
        if args.force or not (args.out / "conservative" / m / f"{s}.qa.json").is_file()
    ][: args.limit]
    print(f"{len(todo)} runs to clean ({runs.height} in {RUN_TABLE}); params {params}", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(clean_one, s, m, asc_path(root, s, m), args.out, params) for s, m in todo]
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
