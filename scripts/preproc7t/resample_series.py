"""One-step resampling of a 4D run: per-volume mcflirt matrix + one static FSL warp (analysis env).

    resample_series.py BOLD REF WARP MATDIR JACOBIAN OUT4D MEAN_OUT

Does what this loop does, in memory and about twice as fast (cubic B-spline in scipy instead
of one applywarp process per volume):

    for t: applywarp --rel --interp=spline -i vol_t -r REF --premat=MATDIR/MAT_t -w WARP
    then x JACOBIAN, merge to OUT4D (float32, TR 1 s)

FSL conventions: matrices act on "FSL coordinates" (voxel index x voxel size, x mirrored when
the image's sform has a positive determinant); WARP is relative (convertwarp --relout), in mm,
on REF's grid, and maps REF to the premat's reference space (the SBRef). So for a REF voxel y:
p = y + w(y) in SBRef space, x_t = MAT_t^-1 p in volume t's space, sampled with a cubic
B-spline; points outside the input field of view are 0. Validated against applywarp on the
pilot session (docs/preproc7t.md).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


def fsl_vox2mm(img: nib.Nifti1Image) -> np.ndarray:
    """4x4: voxel index -> FSL coordinates (scaled mm, x flipped for neurological storage)."""
    zooms = np.array(img.header.get_zooms()[:3], dtype=np.float64)
    m = np.diag([*zooms, 1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        flip = np.eye(4)
        flip[0, 0], flip[0, 3] = -1.0, img.shape[0] - 1
        m = m @ flip
    return m


def sbref_points(ref: nib.Nifti1Image, warp: nib.Nifti1Image) -> np.ndarray:
    """(3, N) FSL-mm positions in premat-reference space for every REF voxel: y + w(y)."""
    shape = ref.shape[:3]
    w = np.asanyarray(warp.dataobj, dtype=np.float64)
    if w.shape != (*shape, 3):
        raise SystemExit(f"warp {w.shape} does not match ref {shape}")
    ijk = np.indices(shape, dtype=np.float64).reshape(3, -1)
    y = fsl_vox2mm(ref)[:3, :3] @ ijk + fsl_vox2mm(ref)[:3, 3:4]
    return y + w.reshape(-1, 3).T


def main(argv: list[str]) -> int:
    bold_p, ref_p, warp_p, matdir, jac_p, out4d, mean_out = argv[1:8]
    t0 = time.time()
    bold = nib.load(bold_p)
    ref = nib.load(ref_p)
    shape = ref.shape[:3]
    pts = sbref_points(ref, nib.load(warp_p))
    jac = np.asanyarray(nib.load(jac_p).dataobj, dtype=np.float32)
    if jac.size != int(np.prod(shape)):
        raise SystemExit(f"Jacobian {jac.shape} vs ref {shape}")
    jac = jac.reshape(shape)
    data = np.asarray(bold.dataobj)  # whole series in memory (uint16, ~2.6 GB)
    n = data.shape[3]
    mats = sorted(Path(matdir).glob("MAT_*"))
    if len(mats) != n:
        raise SystemExit(f"{len(mats)} matrices for {n} volumes")
    mm2vox_in = np.linalg.inv(fsl_vox2mm(bold))
    out = np.empty((*shape, n), dtype=np.float32)
    for t in range(n):
        m = mm2vox_in @ np.linalg.inv(np.loadtxt(mats[t]))  # SBRef mm -> volume-t voxel
        coords = (m[:3, :3] @ pts + m[:3, 3:4]).astype(np.float32)
        vol = ndimage.spline_filter(data[..., t].astype(np.float32), order=3, output=np.float32)
        out[..., t] = (
            ndimage.map_coordinates(
                vol, coords, order=3, prefilter=False, mode="constant", cval=0.0, output=np.float32
            ).reshape(shape)
            * jac
        )
    if not np.isfinite(out).all():
        raise SystemExit("non-finite values after resampling")
    hdr = ref.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr.set_data_shape(out.shape)
    hdr.set_zooms((*ref.header.get_zooms()[:3], 1.0))
    hdr.set_xyzt_units("mm", "sec")
    nib.Nifti1Image(out, ref.affine, hdr).to_filename(out4d)
    nib.Nifti1Image(out.mean(axis=-1), ref.affine).to_filename(mean_out)
    print(f"{n} volumes in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
