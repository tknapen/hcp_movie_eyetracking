"""Build deepMReye [n_TR,10,2] EyeLink label tensors for every GOOD run, all movies (analysis env).

The deepmreye env (numpy<2) can't import hcpet, so labels are pre-built here and handed off as
.npy files. For each tier==good run: Stage A parse_and_align -> clean -> gaze_to_label_tensor.
Writes data/generated/labels_all/<MOVIE>_<subject>.npy. Resumable. Feeds the multi-movie retrain.

    uv run python scripts/build_labels_allmovies.py
"""

from pathlib import Path

import numpy as np
import polars as pl

from hcpet.config import load_project_config
from hcpet.deepmreye import gaze_to_label_tensor
from hcpet.eyelink import clean, parse_and_align

OUT = Path("data/generated/labels_all")
META = {
    "MOVIE1": ("AP", "MOV1", 921),
    "MOVIE2": ("PA", "MOV2", 918),
    "MOVIE3": ("PA", "MOV3", 915),
    "MOVIE4": ("AP", "MOV4", 901),
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    root = load_project_config().paths.hcp_raw_root
    df = pl.read_csv("results/dashboard/run_table.csv").filter(pl.col("tier") == "good")
    done = fail = skip = 0
    for row in df.iter_rows(named=True):
        subj, mv = str(row["subject"]), row["movie"]
        if mv not in META:
            continue
        direction, tag, n_tr = META[mv]
        dst = OUT / f"{mv}_{subj}.npy"
        if dst.exists():
            skip += 1
            continue
        asc = (
            root
            / subj
            / "unprocessed"
            / "7T"
            / f"tfMRI_{mv}_{direction}"
            / "LINKED_DATA"
            / "EYETRACKER"
            / f"{subj}_7T_{tag}_eyetrack.asc"
        )
        try:
            cleaned = clean(parse_and_align(asc, n_tr_expected=n_tr))
            np.save(dst, gaze_to_label_tensor(cleaned.trace, n_tr))  # (n_TR,10,2)
            done += 1
            print(f"  {mv} {subj} -> ok", flush=True)
        except Exception as exc:
            fail += 1
            print(f"  {mv} {subj} -> FAIL {type(exc).__name__}: {exc}", flush=True)
    print(f"\ndone: {done} built, {skip} cached, {fail} failed -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
