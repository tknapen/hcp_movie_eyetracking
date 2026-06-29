"""Stage B GO/NO-GO #1 — eyeball-FOV visual QC from the HCP SBRefs.

The eyeballs sit in the **lowest (most inferior) z-slices**, anterior, *below* the much
brighter mid-brain — so we locate them by the brightest voxel in the lowest ~22% of z and
the anterior ~40% of y, then montage the low-z axial slices cropped to the anterior half
(zoomed on the orbits) across a set of runs spanning subjects x movies x AP/PA. This is the
cheap visual screen; the authoritative check is the deepMReye ``run_participant`` /
``report_*.html`` registration QC (Stage B2), gathered into the same output folder.

    uv run python scripts/stageB_qc.py   # -> results/figures/stageB_qc/sbref_eyeballs.png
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
    ("100610", 3, "PA"),
    ("102816", 2, "PA"),
    ("102816", 4, "AP"),
    ("105923", 1, "AP"),
    ("105923", 3, "PA"),
    ("104416", 4, "AP"),
    ("102311", 2, "PA"),
]
OUT_DIR = Path("results/figures/stageB_qc")
# the orbits live in the lowest z and the anterior y of the acquired slab
Z_FRAC = 0.22
Y_FRAC = 0.55


def _sbref(root: Path, subj: str, n: int, d: str) -> Path:
    return (
        root
        / subj
        / "unprocessed"
        / "7T"
        / f"tfMRI_MOVIE{n}_{d}"
        / f"{subj}_7T_tfMRI_MOVIE{n}_{d}_SBRef.nii.gz"
    )


def eyeball_voxel(data: np.ndarray) -> tuple[int, int, int]:
    """Brightest voxel in the lowest-z, anterior region (≈ an orbit) of a canonical volume."""
    _nx, ny, nz = data.shape
    region = np.zeros_like(data)
    yc, zc = int(Y_FRAC * ny), int(Z_FRAC * nz)
    region[:, yc:, :zc] = data[:, yc:, :zc]
    return np.unravel_index(int(np.argmax(region)), data.shape)  # type: ignore[return-value]


def main() -> int:
    root = load_project_config().paths.hcp_raw_root
    ncol = 6
    fig, axes = plt.subplots(len(RUNS), ncol, figsize=(2.0 * ncol, 2.0 * len(RUNS)), squeeze=False)
    for r, (subj, n, d) in enumerate(RUNS):
        path = _sbref(root, subj, n, d)
        if not path.is_file():
            for c in range(ncol):
                axes[r, c].axis("off")
            axes[r, 0].text(0.5, 0.5, f"missing\n{path.name}", ha="center", va="center", fontsize=6)
            continue
        img = nib.as_closest_canonical(nib.load(str(path)))
        data = img.get_fdata()
        ny = data.shape[1]
        xi, yi, zi = eyeball_voxel(data)
        ras = apply_affine(img.affine, [xi, yi, zi])
        vmax = float(np.percentile(data, 99.5))
        yc = int(Y_FRAC * ny)  # crop to the anterior half so the orbits are large
        # low-z axial slices bracketing the orbit z
        zs = [max(0, zi - 4) + 2 * c for c in range(ncol)]
        for c, z in enumerate(zs):
            ax = axes[r, c]
            ax.imshow(
                data[:, yc:, z].T, cmap="gray", origin="lower", vmin=0, vmax=vmax, aspect="equal"
            )
            if z == zi:
                ax.plot(xi, yi - yc, "+", color="red", markersize=9, markeredgewidth=1.3)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"z={z}", fontsize=7)
            if c == 0:
                ax.set_ylabel(f"{subj}\nMOVIE{n}_{d}", fontsize=8)
        axes[r, 0].text(
            0.02,
            0.02,
            f"orbit≈RAS({ras[0]:.0f},{ras[1]:.0f},{ras[2]:.0f})",
            transform=axes[r, 0].transAxes,
            color="yellow",
            fontsize=6,
            va="bottom",
        )
    fig.suptitle(
        "Stage B GO/NO-GO #1 — SBRef orbits (lowest z, anterior-cropped; red + = brightest orbit voxel)"
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "sbref_eyeballs.png"
    fig.savefig(out, dpi=110)
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
