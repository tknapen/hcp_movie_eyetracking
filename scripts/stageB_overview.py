"""One-figure overview of a deepMReye registration sweep — eye-on-eyeball at a glance.

For every ``mask_*.p`` under the QC dir, renders the **temporal-std max-intensity projection**
(over z) of the eyeball box: a good registration shows two symmetric blobs (the eyes locked in
and moving); a partial shows one/edge-clipped; a failure is empty. The labelled "eye-motion
energy" (p99 temporal std) is a *coarse* flag only — it is confounded by how much the subject
actually moved their eyes, so the picture, not the number, is the verdict (see
docs/stageB_gonogo1.md).

    uv run python scripts/stageB_overview.py [qc_dir]   # default data/generated/stageB_qc
"""

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")
OUT = Path("results/figures/stageB_qc/eyeball_overview.png")


def main(argv: list[str]) -> int:
    qc_dir = Path(argv[1]) if len(argv) > 1 else Path("data/generated/stageB_qc")
    paths = sorted(qc_dir.glob("mask_*.p"))
    if not paths:
        print(f"no mask_*.p under {qc_dir}")
        return 2
    cols = 4
    rows = int(np.ceil(len(paths) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.4), squeeze=False)
    for i, p in enumerate(paths):
        box = pickle.load(p.open("rb"))  # our deepMReye output
        tstd = box.std(-1)
        energy = float(np.percentile(tstd, 99))
        name = p.stem.replace("mask_", "").replace("_7T_tfMRI", "")
        a = ax.flat[i]
        a.imshow(tstd.max(2).T, cmap="magma", origin="lower")
        a.set_xticks([]), a.set_yticks([])
        a.set_title(f"{name}\nmotion p99={energy:.2f}", fontsize=7)
    for i in range(len(paths), rows * cols):
        ax.flat[i].axis("off")
    fig.suptitle("deepMReye eyeball-box temporal-std MIP (two blobs = eyes locked + moving)")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110)
    print(f"-> {OUT} ({len(paths)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
