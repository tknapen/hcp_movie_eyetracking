"""Stage B — deepMReye gaze recovery.

deepMReye predicts gaze from eyeball fMRI voxels. The heavy steps (ANTs coreg,
training, inference) run in the pixi ``deepmreye`` environment and lazily import the
``deepmreye`` package, so this module is importable in the analysis env for the cheap
``nibabel``-only FOV pre-filter (Gate-0 GO/NO-GO #1).

Run heavy steps as: ``pixi run -e deepmreye python -m hcpet.deepmreye ...``.
See docs/PLAN.md Stage B for the full design (labels ``[n_TR, 10, 2]`` in dva,
leave-subjects-out CV, predicted-error confidence, evaluation targets).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import nibabel as nib
import numpy as np
import structlog
from nibabel.affines import voxel_sizes
from nibabel.filebasedimages import ImageFileError

from hcpet.errors import CoverageError

if TYPE_CHECKING:
    from nibabel.spatialimages import SpatialImage

log = structlog.get_logger()


@dataclass(frozen=True, slots=True)
class FovBox:
    """World-coordinate (RAS, mm) bounding box of an image FOV."""

    x_mm: tuple[float, float]
    y_mm: tuple[float, float]
    z_mm: tuple[float, float]
    shape: tuple[int, ...]
    voxel_mm: tuple[float, float, float]

    @property
    def likely_covers_orbits(self) -> bool:
        """Coarse pre-filter: does the FOV plausibly reach the (anterior-inferior) orbits?

        Calibrated to the local example (102816: Y +158, Z -104). This is only a fast
        automated screen — the authoritative check is the deepMReye registration QC
        report (see :func:`preprocess_run`).
        """
        return self.y_mm[1] >= 120.0 and self.z_mm[0] <= -60.0


def fov_bounding_box(nifti_path: Path) -> FovBox:
    """Compute the RAS-mm bounding box of a NIfTI's acquired slab.

    Parameters
    ----------
    nifti_path : Path
        A 3D or 4D NIfTI (the unprocessed VOLUME EPI or its SBRef).

    Returns
    -------
    FovBox

    Notes
    -----
    Network-free; needs only ``nibabel``. Used as the cheap eyeball-FOV pre-filter
    before spending any deepMReye compute.
    """
    img = cast("SpatialImage", nib.load(str(nifti_path)))
    affine = img.affine
    dims = img.shape[:3]
    # 8 corners of the voxel grid in voxel coords -> world coords.
    corners = np.array(
        [
            [i * (dims[0] - 1), j * (dims[1] - 1), k * (dims[2] - 1), 1]
            for i in (0, 1)
            for j in (0, 1)
            for k in (0, 1)
        ],
        dtype=np.float64,
    )
    world = corners @ affine.T
    vs = voxel_sizes(affine)
    voxel_mm = (float(vs[0]), float(vs[1]), float(vs[2]))
    return FovBox(
        x_mm=(float(world[:, 0].min()), float(world[:, 0].max())),
        y_mm=(float(world[:, 1].min()), float(world[:, 1].max())),
        z_mm=(float(world[:, 2].min()), float(world[:, 2].max())),
        shape=tuple(int(d) for d in img.shape),
        voxel_mm=voxel_mm,
    )


def check_eyeball_fov(nifti_paths: list[Path]) -> list[tuple[Path, FovBox, bool]]:
    """Run the FOV pre-filter over several EPIs (Gate-0 GO/NO-GO #1).

    Returns
    -------
    list of (path, FovBox, likely_covered)

    Raises
    ------
    CoverageError
        If none of the inputs can be read.
    """
    results: list[tuple[Path, FovBox, bool]] = []
    for path in nifti_paths:
        try:
            box = fov_bounding_box(path)
        except (OSError, ImageFileError) as exc:
            log.warning("fov_read_failed", path=str(path), error=str(exc))
            continue
        results.append((path, box, box.likely_covers_orbits))
        log.info(
            "fov_check",
            path=path.name,
            covered=box.likely_covers_orbits,
            y_mm=box.y_mm,
            z_mm=box.z_mm,
        )
    if not results:
        raise CoverageError(f"could not read any EPI from {len(nifti_paths)} inputs")
    return results


# --- heavy steps (deepmreye env) -------------------------------------------------


def preprocess_run(epi_path: Path, out_dir: Path, *, use_sbref: bool = True) -> Path:
    """ANTs-coregister to the eye template, extract + pickle eyeball voxels.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): ``deepmreye.preprocess.get_masks()`` +
    ``run_participant(..., as_pickle=True)``; write the ``plot_subject_report`` QC HTML
    (inspect every run). Prefer the SBRef as the ANTs moving image at 7T oblique.
    """
    raise NotImplementedError("deepMReye preprocessing — see docs/PLAN.md Stage B.")


def make_labels(gaze_parquet: Path, n_tr: int, *, subtr_samples: int = 10) -> Path:
    """Convert a Stage-A GOOD trace (dva) into deepMReye ``[n_TR, 10, 2]`` labels.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): 10 evenly-spaced sub-TR samples/TR; blink/loss -> NaN;
    ``preprocess.save_data(..., center_labels=True)``.
    """
    raise NotImplementedError("deepMReye label construction — see docs/PLAN.md Stage B.")


def train(dataset_dir: Path, out_dir: Path, *, strategy: str = "leave_subjects_out") -> Path:
    """Train/fine-tune deepMReye (leave-subjects-out by default).

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): ``data_generator.create_leaveoneout_generators`` +
    ``train.train_model`` with ``model_opts.get_opts()``; pretrained weights as baseline/init.
    """
    raise NotImplementedError("deepMReye training — see docs/PLAN.md Stage B.")


def predict(model_dir: Path, dataset_dir: Path, out_dir: Path) -> Path:
    """Predict per-TR gaze + predicted-error confidence for all subjects.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): held-out fold for GOOD subjects, fold-ensemble for
    no-EyeLink subjects; emit ``_recording-deepmreye_physio`` at 1 Hz with the PE channel.
    """
    raise NotImplementedError("deepMReye prediction — see docs/PLAN.md Stage B.")
