"""Clean every HCP run under every clean-level setting of the sweep (analysis env, CPU).

The PI (2026-12-04) asked for the cleaning and pooling parameters to be variable and for
the best settings to be tested. configs/gm_sweep.yaml lists the values; this script
expands them around the configs/qa.yaml baseline (hcpet.gmsweep.expand_sweep), parses
each run's .asc ONCE (~12 s) and cleans it once per distinct clean-level setting
(~0.8 s each), and writes

  <out>/settings.json                 the baseline, the sweep spec, the clean settings
  <out>/runs/<MOVIE>/<subject>.npz    paths [n_setting, n_TR, 2] float32 (centred),
                                      flicker [n_TR] (per-TR flicker fraction), qa (JSON)
  <out>/qa.tsv                        one row per run and clean setting

Reference-level settings (truth_pool, min_contrib, ...) need no re-clean: the report
(scripts/report_sweep.py) applies them. Resumable (a run with an .npz is skipped); a
changed sweep into the same --out is refused unless --force. Reads data/raw only.

    uv run python scripts/sweep_conservative.py --jobs 16
    uv run python scripts/sweep_conservative.py --limit 4 --out /tmp/sweep_smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.config import (
    ConservativeParams,
    conservative_variant,
    load_conservative_config,
    load_project_config,
)
from hcpet.eyelink import clean_run_samples, load_run_samples
from hcpet.gmsweep import clean_settings, expand_sweep, load_sweep_config

sys.path.insert(0, str(Path(__file__).parent))
from build_conservative_traces import META, RUN_TABLE, asc_path

OUT = Path("data/generated/gm/sweep")
QA_KEYS = ("usable", "frac_tr_valid", "removed_fraction_in_tr", "n_tr_flicker_dropped")


def sweep_one(
    subject: str, movie: str, asc: Path, out: Path, settings: list[ConservativeParams]
) -> str:
    """Parse once, clean once per setting; always leaves an .npz (qa carries any error)."""
    d = out / "runs" / movie
    d.mkdir(parents=True, exist_ok=True)
    n_tr = META[movie][2]
    paths = np.full((len(settings), n_tr, 2), np.nan, dtype=np.float32)
    flicker = np.full(n_tr, np.nan, dtype=np.float32)
    qa: list[dict[str, object]] = []
    try:
        samples = load_run_samples(asc)
        for i, p in enumerate(settings):
            run = clean_run_samples(samples, n_tr=n_tr, params=p)
            t = run.per_tr.fill_null(np.nan)
            paths[i] = t.select("gaze_x_dva_c", "gaze_y_dva_c").to_numpy()
            if i == 0:
                flicker[:] = t["flicker_fraction"].to_numpy()
            qa.append({k: run.qa[k] for k in QA_KEYS} | {"error": ""})
        status = "ok"
    except Exception as exc:  # recorded per run; one bad file must not stop the sweep
        err = f"{type(exc).__name__}: {exc}"
        qa = [{"error": err} for _ in settings]
        status = "FAIL " + err
    np.savez_compressed(d / f"{subject}.npz", paths=paths, flicker=flicker, qa=json.dumps(qa))
    return f"{movie} {subject} {status}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N runs only (smoke)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--config", type=Path, default=None, help="sweep yaml (default: configs/)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    base = load_conservative_config()
    spec = load_sweep_config(args.config)
    combos = expand_sweep(spec, base)
    cleans = clean_settings(combos)
    settings = [conservative_variant(base, **c) for c in cleans]
    meta = {"base": base.model_dump(), "spec": spec.model_dump(), "clean": cleans}

    sj = args.out / "settings.json"
    if (
        sj.is_file()
        and not args.force
        and json.loads(sj.read_text()) != json.loads(json.dumps(meta))
    ):
        raise SystemExit(f"{sj} holds a different sweep: use another --out or --force")
    args.out.mkdir(parents=True, exist_ok=True)
    sj.write_text(json.dumps(meta, indent=1))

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
        if args.force or not (args.out / "runs" / m / f"{s}.npz").is_file()
    ][: args.limit]
    print(
        f"{len(combos)} settings ({len(cleans)} clean-level) x {len(todo)} runs to do "
        f"({runs.height} in {RUN_TABLE})",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [
            ex.submit(sweep_one, s, m, asc_path(root, s, m), args.out, settings) for s, m in todo
        ]
        for f in as_completed(futs):
            print("  " + f.result(), flush=True)

    rows = []
    for npz in sorted((args.out / "runs").glob("*/*.npz")):
        movie, subject = npz.parent.name, npz.stem
        with np.load(npz) as z:
            qa = json.loads(str(z["qa"]))
        rows += [{"subject": subject, "movie": movie, "setting": i} | q for i, q in enumerate(qa)]
    qa_df = pl.from_dicts(rows, infer_schema_length=None).sort("movie", "subject", "setting")
    qa_df.write_csv(args.out / "qa.tsv", separator="\t")
    ok = qa_df.filter((pl.col("error") == "") & (pl.col("setting") == 0))
    print(f"\n{ok.height} runs cleaned under {len(cleans)} settings -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
