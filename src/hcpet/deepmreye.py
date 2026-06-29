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
    import polars as pl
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


def preprocess_run(
    epi_path: Path,
    out_dir: Path,
    *,
    transforms: list[str] | None = None,
) -> Path:
    """ANTs-coregister to the deepMReye eye template and extract the eyeball voxels.

    Runs ``deepmreye.preprocess.get_masks()`` then ``run_participant(...)`` on the
    unprocessed VOLUME EPI: ANTs registers the run to the eye template over the eye masks
    and cuts the eyeball box, writing ``mask_<base>.p`` (the pickled ``(X,Y,Z,t)`` eyeball
    data that training consumes) and ``report_<base>.html`` (the registration QC — inspect
    every run for "eye on eyeball"; this is GO/NO-GO #1). Heavy: imports ``deepmreye``/
    ``ants`` lazily, so it must run in the ``deepmreye`` pixi env (CPU is fine here).

    Parameters
    ----------
    epi_path : Path
        Unprocessed VOLUME EPI (``..._tfMRI_MOVIE{N}_{dir}.nii.gz``); NOT CIFTI.
    out_dir : Path
        Where ``mask_*.p`` + ``report_*.html`` are written.
    transforms : list of str, optional
        ANTs transform sequence passed to ``run_participant`` (default ``None`` uses
        deepMReye's default ``["Affine", "Affine", "SyNAggro"]``). The **fallback for
        fragile 7T-oblique registrations**: re-run a failed run with a different sequence
        (e.g. ``["Rigid", "Affine", "SyNAggro"]``).

    Returns
    -------
    Path
        The written ``mask_<base>.p`` pickle.

    Raises
    ------
    CoverageError
        If deepMReye produces no eyeball pickle (registration failed / no coverage).
    """
    from deepmreye import preprocess  # ty: ignore[unresolved-import]  # deepmreye env only

    epi_path = Path(epi_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (eyemask_small, eyemask_big, dme_template, _mask, x_edges, y_edges, z_edges) = (
        preprocess.get_masks()
    )
    # run_participant writes mask_*.p / report_*.html next to its input; HCP EPIs live on
    # read-only /tank, so stage a symlink in the writable out_dir and run there.
    link = out_dir / epi_path.name
    if not link.exists():
        link.symlink_to(epi_path.resolve())
    kw = {"transforms": transforms} if transforms is not None else {}
    preprocess.run_participant(
        str(link),
        dme_template,
        eyemask_big,
        eyemask_small,
        x_edges,
        y_edges,
        z_edges,
        **kw,
    )
    base = epi_path.name.split(".nii")[0]
    pickle = out_dir / f"mask_{base}.p"
    if not pickle.is_file():
        raise CoverageError(f"deepMReye wrote no eyeball pickle for {epi_path.name}")
    log.info("preprocess_run", epi=epi_path.name, pickle=str(pickle))
    return pickle


def gaze_to_label_tensor(
    trace: "pl.DataFrame",
    n_tr: int,
    *,
    subtr_samples: int = 10,
    label_sign_y: float = 1.0,
) -> np.ndarray:
    """Resample a cleaned 1 kHz dva trace into deepMReye's ``[n_TR, subtr_samples, 2]``.

    For each TR ``t`` (1 s), takes ``subtr_samples`` evenly-spaced sub-TR samples at
    ``t + (k + 0.5)/subtr_samples`` s (nearest 1 kHz sample); invalid/blink/loss samples
    and out-of-range TRs become ``NaN`` (deepMReye's generators drop any TR with a NaN).
    Last axis is ``[x, y]`` in dva.

    ``label_sign_y`` multiplies the vertical channel: our convention is +y up, but the
    distributed pretrained models' y sign is **undocumented** (docs/stageB_plan.md NEW-1),
    so this must be calibrated empirically against A+ before fine-tuning and then locked in.

    Pure (no I/O), so it is unit-tested; :func:`make_labels` is the file wrapper.
    """
    time_s = trace["time_s"].to_numpy()
    x = trace["gaze_x_dva"].to_numpy().astype(np.float64)
    y = trace["gaze_y_dva"].to_numpy().astype(np.float64)
    if "valid" in trace.columns:
        valid = trace["valid"].to_numpy()
        x = np.where(valid, x, np.nan)
        y = np.where(valid, y, np.nan)
    order = np.argsort(time_s, kind="stable")
    ts, xs, ys = time_s[order], x[order], y[order]

    labels = np.full((n_tr, subtr_samples, 2), np.nan, dtype=np.float64)
    offsets = (np.arange(subtr_samples) + 0.5) / subtr_samples
    if ts.size:
        for t in range(n_tr):
            sample_times = t + offsets
            idx = np.searchsorted(ts, sample_times)
            in_range = idx < ts.size  # sample_times beyond the trace -> NaN (no data)
            ix = np.clip(idx, 0, ts.size - 1)
            labels[t, :, 0] = np.where(in_range, xs[ix], np.nan)
            labels[t, :, 1] = np.where(in_range, ys[ix] * label_sign_y, np.nan)
    return labels


def make_labels(
    gaze_parquet: Path,
    n_tr: int,
    *,
    subtr_samples: int = 10,
    label_sign_y: float = 1.0,
    out_path: Path | None = None,
) -> Path:
    """Convert a Stage-A GOOD trace (Parquet, dva) into a deepMReye ``[n_TR, 10, 2]`` label.

    Reads the cleaned 1 kHz trace, builds the label tensor via
    :func:`gaze_to_label_tensor`, and saves it as ``.npy`` next to the trace (or at
    ``out_path``). deepMReye's ``preprocess.save_data(..., center_labels=True)`` does the
    final per-participant centering when the dataset is assembled (Stage B5).
    """
    import polars as pl

    gaze_parquet = Path(gaze_parquet)
    trace = pl.read_parquet(gaze_parquet)
    labels = gaze_to_label_tensor(
        trace, n_tr, subtr_samples=subtr_samples, label_sign_y=label_sign_y
    )
    out = out_path or gaze_parquet.with_suffix(".labels.npy")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, labels)
    return out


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
