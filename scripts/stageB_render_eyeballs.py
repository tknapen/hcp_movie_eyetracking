"""Render the deepMReye-extracted eyeball box for visual eye-on-eyeball QC.

Reads the ``mask_*.p`` pickles written by ``scripts/stageB_preprocess.py`` (each a
``(X, Y, Z, t)`` float array — the orbit box in template space over the run) and renders,
per run, the **temporal mean** (the eyeballs as two spheres) and **temporal std** (eye
*motion* lights up the eyeball edges) across z. A good registration shows two clean,
centred eyeballs; a failure shows an empty / off-centre box → use the SBRef-moving-image
fallback for that run. Runs in the analysis env (pickle is a plain ndarray).

    uv run python scripts/stageB_render_eyeballs.py data/generated/stageB_qc/mask_*.p
"""

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend("Agg")
OUT = Path("results/figures/stageB_qc/eyeball_extracted.png")


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv[1:]]
    if not paths:
        print(__doc__)
        return 2
    fig, axes = plt.subplots(len(paths) * 2, 8, figsize=(16, 4 * len(paths)), squeeze=False)
    for ri, p in enumerate(paths):
        box = pickle.load(p.open("rb"))  # our own deepMReye output
        tmean, tstd = box.mean(-1), box.std(-1)
        zs = np.linspace(2, box.shape[2] - 3, 8).astype(int)
        name = p.stem.replace("mask_", "")
        for j, z in enumerate(zs):
            a = axes[ri * 2, j]
            a.imshow(tmean[:, :, z].T, cmap="gray", origin="lower")
            a.set_xticks([]), a.set_yticks([]), a.set_title(f"z={z}", fontsize=7)
            if j == 0:
                a.set_ylabel(f"{name}\nmean(t)", fontsize=7)
            b = axes[ri * 2 + 1, j]
            b.imshow(tstd[:, :, z].T, cmap="magma", origin="lower")
            b.set_xticks([]), b.set_yticks([])
            if j == 0:
                b.set_ylabel("std(t)", fontsize=7)
    fig.suptitle(
        "deepMReye-extracted eyeball box — temporal mean & std (two orbits = good registration)"
    )
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100)
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
