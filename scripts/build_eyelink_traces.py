"""Cache per-TR in-scanner EyeLink gaze for every GOOD run of every movie (analysis env).

Reads results/dashboard/run_table.csv, and for each tier==good run parses Stage A
(parse_and_align -> clean -> label tensor -> per-TR median) and caches the (n_TR, 2) dva
trace to data/generated/eyelink_traces/<MOVIE>/<subject>.npy. Resumable (skips cached).
Reused by scripts/dash_traces.py so all four movies get the EyeLink-GOOD layer, not just
MOVIE2. ~10 s/run over ~145 GOOD runs.

    uv run python scripts/build_eyelink_traces.py
"""

from pathlib import Path

import numpy as np
import polars as pl

from hcpet.config import load_project_config
from hcpet.deepmreye import gaze_to_label_tensor
from hcpet.eyelink import clean, parse_and_align

OUT = Path("data/generated/eyelink_traces")
# movie -> (run direction, eyetrack short tag, n_TR)
META = {
    "MOVIE1": ("AP", "MOV1", 921),
    "MOVIE2": ("PA", "MOV2", 918),
    "MOVIE3": ("PA", "MOV3", 915),
    "MOVIE4": ("AP", "MOV4", 901),
}


def main() -> int:
    root = load_project_config().paths.hcp_raw_root
    df = pl.read_csv("results/dashboard/run_table.csv").filter(pl.col("tier") == "good")
    done = fail = 0
    for movie, sub_df in df.group_by("movie"):
        movie = movie[0] if isinstance(movie, tuple) else movie
        if movie not in META:
            continue
        direction, tag, n_tr = META[movie]
        (OUT / movie).mkdir(parents=True, exist_ok=True)
        for subj in sub_df["subject"].to_list():
            subj = str(subj)
            dst = OUT / movie / f"{subj}.npy"
            if dst.exists():
                done += 1
                continue
            run_dir = f"tfMRI_{movie}_{direction}"
            asc = (
                root
                / subj
                / "unprocessed"
                / "7T"
                / run_dir
                / "LINKED_DATA"
                / "EYETRACKER"
                / f"{subj}_7T_{tag}_eyetrack.asc"
            )
            try:
                cleaned = clean(parse_and_align(asc, n_tr_expected=n_tr))
                per_tr = np.nanmedian(gaze_to_label_tensor(cleaned.trace, n_tr), axis=1)  # (n_TR,2)
                np.save(dst, per_tr)
                done += 1
                print(f"  {movie} {subj} -> ok", flush=True)
            except Exception as exc:
                fail += 1
                print(f"  {movie} {subj} -> FAIL {type(exc).__name__}: {exc}", flush=True)
    print(f"\ndone: {done} cached, {fail} failed  -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
