"""Run table for the HCP 7T preprocessing workflow (analysis env).

Enumerates every raw movie run, hashes its spin-echo fieldmap pair to group runs into sessions
(one topup per session), flags the runs the group-median CV draws on (gm_cv/runs.tsv), and
writes data/generated/preproc7t/runs.tsv, which workflow/preproc7t/Snakefile reads.

    uv run python scripts/preproc7t_runs.py [--jobs 16]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import yaml

from hcpet.preproc7t import file_md5, find_runs, session_key

CONFIG = Path("configs/preproc7t.yaml")
CV_RUNS = Path("data/generated/gm_cv/runs.tsv")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text())
    out = Path(cfg["out_dir"])
    runs, skipped = find_runs(Path(cfg["raw_root"]))
    files = sorted({p for r in runs for p in (r.se_ap, r.se_pa)})
    with ThreadPoolExecutor(args.jobs) as pool:
        md5 = dict(zip(files, pool.map(file_md5, files), strict=True))
    cv = set()
    if CV_RUNS.is_file():
        c = pl.read_csv(CV_RUNS, separator="\t", schema_overrides={"subject": pl.String})
        cv = {(s, m) for s, m in c.select("subject", "movie").iter_rows()}
    rows = [
        {
            "run": r.base,
            "subject": r.subject,
            "movie": r.movie,
            "encoding": r.encoding,
            "session": session_key(r.subject, md5[r.se_ap], md5[r.se_pa]),
            "in_cv": (r.subject, r.movie) in cv,
            "bold": str(r.bold),
            "sbref": str(r.sbref),
            "se_ap": str(r.se_ap),
            "se_pa": str(r.se_pa),
        }
        for r in runs
    ]
    tab = pl.DataFrame(rows).sort("run")
    out.mkdir(parents=True, exist_ok=True)
    tab.write_csv(out / "runs.tsv", separator="\t")
    per = tab.group_by("session").agg(pl.len().alias("n"), pl.col("encoding").sort().str.join("+"))
    print(
        f"{tab.height} runs, {tab['subject'].n_unique()} subjects, {per.height} sessions "
        f"({per.filter(pl.col('n') == 2).height} with an AP+PA pair); in the CV: {tab['in_cv'].sum()}; "
        f"skipped {len(skipped)}"
    )
    print(per.group_by("encoding").len().sort("encoding"))
    for s in skipped:
        print("  skip:", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
