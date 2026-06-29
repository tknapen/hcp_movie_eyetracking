"""Stage B GO/NO-GO #1 — eyeball-FOV visual QC montage from the HCP SBRefs.

Renders, for a representative set of runs (subjects x all 4 movies, AP/PA), three
orthogonal slices centred on the brightest anterior-inferior voxel (≈ an eyeball) of the
single-band reference image — a fast, dependency-light look that the eyeballs are in the
acquired FOV. This is the cheap visual screen; the *authoritative* check is the deepMReye
``run_participant`` + ``plot_subject_report`` registration QC (Stage B2, GPU/pixi env).

    uv run python scripts/stageB_qc.py            # -> results/figures/stageB_eyeball_qc.png

See docs/stageB_plan.md and src/hcpet/deepmreye.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine

from hcpet.config import load_project_config

plt.switch_backend("Agg")

# (subject, movie number, AP/PA). MOVIE1/4 = AP, MOVIE2/3 = PA. Span subjects + dirs.
RUNS = [
    ("100610", 1, "AP"),
    ("100610", 2, "PA"),
    ("102816", 2, "PA"),  # the PLAN's deepMReye-feasibility example subject
    ("102816", 4, "AP"),
    ("105923", 3, "PA"),
    ("105923", 1, "AP"),
]
OUT = Path("results/figures/stageB_eyeball_qc.png")


def _sbref(root: Path, subj: str, n: int, d: str) -> Path:
    return (
        root
        / subj
        / "unprocessed"
        / "7T"
        / f"tfMRI_MOVIE{n}_{d}"
        / f"{subj}_7T_tfMRI_MOVIE{n}_{d}_SBRef.nii.gz"
    )


def _eyeball_voxel(data: np.ndarray) -> tuple[int, int, int]:
    """Brightest voxel in the anterior-inferior octant (≈ an eyeball) of a canonical vol."""
    _nx, ny, nz = data.shape
    region = np.zeros_like(data)
    region[:, int(0.60 * ny) :, : int(0.45 * nz)] = data[:, int(0.60 * ny) :, : int(0.45 * nz)]
    return np.unravel_index(int(np.argmax(region)), data.shape)  # type: ignore[return-value]


def main() -> int:
    root = load_project_config().paths.hcp_raw_root
    fig, axes = plt.subplots(len(RUNS), 3, figsize=(9, 3 * len(RUNS)), constrained_layout=True)
    for r, (subj, n, d) in enumerate(RUNS):
        path = _sbref(root, subj, n, d)
        if not path.is_file():
            for c in range(3):
                axes[r, c].text(0.5, 0.5, f"missing\n{path.name}", ha="center", va="center")
                axes[r, c].axis("off")
            continue
        img = nib.as_closest_canonical(nib.load(str(path)))
        data = img.get_fdata()
        xi, yi, zi = _eyeball_voxel(data)
        ras = apply_affine(img.affine, [xi, yi, zi])
        vmax = float(np.percentile(data, 99.5))
        panels = [
            ("sagittal", data[xi, :, :].T, (yi, zi)),
            ("coronal", data[:, yi, :].T, (xi, zi)),
            ("axial", data[:, :, zi].T, (xi, yi)),
        ]
        for c, (name, sl, (px, py)) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(sl, cmap="gray", origin="lower", vmin=0, vmax=vmax, aspect="equal")
            ax.plot(px, py, "+", color="red", markersize=10, markeredgewidth=1.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(name)
            if c == 0:
                ax.set_ylabel(f"{subj}\nMOVIE{n}_{d}", fontsize=9)
        axes[r, 0].text(
            0.02,
            0.02,
            f"eye≈RAS({ras[0]:.0f},{ras[1]:.0f},{ras[2]:.0f})",
            transform=axes[r, 0].transAxes,
            color="yellow",
            fontsize=7,
            va="bottom",
        )
    fig.suptitle("Stage B GO/NO-GO #1 — SBRef eyeball-FOV check (red + = brightest orbit voxel)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110)
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
