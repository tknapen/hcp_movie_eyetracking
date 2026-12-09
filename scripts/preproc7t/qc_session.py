"""QC for one session of the HCP 7T preprocessing (analysis env).

    qc_session.py SESSION OUT_DIR

Writes OUT_DIR/qc/<SESSION>.json with:

* per run: head motion from mcflirt (FD, maximum excursion), timing, and the **eye signal**:
  mean intensity inside the eyes relative to the superior brain (z >= half the slices, far
  from the orbits), in the corrected SBRef and in the corrected run mean. Distortion moves
  signal but cannot destroy it in a spin-echo image; in gradient echo, the region the field
  compresses also dephases, so this ratio is where an encoding loses eye signal.
* per session with both encodings, Pearson r between AP and PA
  - of topup's corrected spin-echo volumes (topup's own consistency): head, eye surround;
  - of the two SBRefs, rigidly aligned only (still distorted) and after correction: head,
    eye surround.
  The eye surround is the eye mask dilated by 4 voxels (edges carry the position; the
  vitreous itself is uniform, so r inside it measures noise, not alignment). In gradient
  echo the PA eye loses signal, so the SBRef r values mix alignment with that loss;
* the clean alignment number: the mean displacement over the head of a 6-dof flirt of the
  PA SBRef onto the AP SBRef, before (rigid only) and after correction.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import polars as pl
import yaml
from scipy import ndimage

from hcpet.preproc7t import eye_mask, motion_summary, overlap


def load(p: Path) -> np.ndarray:
    return np.asanyarray(nib.load(p).dataobj, dtype=np.float32).squeeze()


def rigid_residual_mm(moving: Path, ref: Path, mask: np.ndarray) -> float:
    """Mean displacement (mm) over ``mask`` of a 6-dof flirt of ``moving`` onto ``ref``.

    Both images share one grid with radiological storage, so FSL coordinates are voxel
    index x voxel size. Near 0 when the two encodings sit in the same undistorted space.
    """
    # the login environment's FSLDIR may name an install this node does not mount (/tank)
    fsl = yaml.safe_load(Path("configs/preproc7t.yaml").read_text())["fsl_dir"]
    with tempfile.TemporaryDirectory() as tmp:
        mat = Path(tmp) / "m.mat"
        subprocess.run(
            [
                f"{fsl}/bin/flirt",
                "-in",
                str(moving),
                "-ref",
                str(ref),
                "-dof",
                "6",
                "-omat",
                str(mat),
            ],
            check=True,
            capture_output=True,
            env={**os.environ, "FSLDIR": fsl, "FSLOUTPUTTYPE": "NIFTI_GZ"},
        )
        m = np.loadtxt(mat)
    zooms = np.array(nib.load(ref).header.get_zooms()[:3])
    x = np.argwhere(mask).T * zooms[:, None]
    d = m[:3, :3] @ x + m[:3, 3:4] - x
    return float(np.sqrt((d**2).sum(axis=0)).mean())


def main(argv: list[str]) -> int:
    session, out = argv[1], Path(argv[2])
    runs = pl.read_csv(out / "runs.tsv", separator="\t", schema_overrides={"subject": pl.String})
    rows = runs.filter(pl.col("session") == session).to_dicts()
    top = out / "topup" / session
    se = load(top / "se_undistorted_mean.nii.gz")
    eyes = eye_mask(se)
    head = se > 0.2 * np.percentile(se, 99)
    ring = ndimage.binary_dilation(eyes, iterations=4) & head if eyes.any() else eyes
    sup = head.copy()
    sup[:, :, : se.shape[2] // 2] = False

    def ratio(img: np.ndarray) -> float:
        return float(img[eyes].mean() / img[sup].mean()) if eyes.any() else float("nan")

    res: dict = {
        "session": session,
        "eye_vox": int(eyes.sum()),
        "se_eye_ratio": ratio(se),
        "runs": {},
    }
    if (top / "se_AP_dc.nii.gz").is_file():
        sa, sp = load(top / "se_AP_dc.nii.gz"), load(top / "se_PA_dc.nii.gz")
        res |= {"se_head_r": overlap(sa, sp, head), "se_ring_r": overlap(sa, sp, ring)}
    imgs = {}
    for r in rows:
        keep = out / "runs" / r["run"]
        m = motion_summary(np.loadtxt(keep / "motion.par"))
        t = (
            json.loads((keep / "timing.json").read_text())
            if (keep / "timing.json").is_file()
            else {}
        )
        dc = load(keep / "sbref_dc.nii.gz")
        mean = load(keep / "mean.nii.gz")
        res["runs"][r["run"]] = {
            "encoding": r["encoding"],
            "movie": r["movie"],
            **m,
            **t,
            "eye_ratio_sbref": ratio(dc),
            "eye_ratio_mean": ratio(mean),
        }
        imgs[r["encoding"]] = (load(keep / "sbref_rigid.nii.gz"), dc)
    if {"AP", "PA"} <= imgs.keys():
        (ra, da), (rp, dp) = imgs["AP"], imgs["PA"]
        kp = {r["encoding"]: out / "runs" / r["run"] for r in rows}
        res |= {
            "resid_mm_before": rigid_residual_mm(
                kp["PA"] / "sbref_rigid.nii.gz", kp["AP"] / "sbref_rigid.nii.gz", head
            ),
            "resid_mm_after": rigid_residual_mm(
                kp["PA"] / "sbref_dc.nii.gz", kp["AP"] / "sbref_dc.nii.gz", head
            ),
            "head_r_before": overlap(ra, rp, head),
            "head_r_after": overlap(da, dp, head),
            "ring_r_before": overlap(ra, rp, ring),
            "ring_r_after": overlap(da, dp, ring),
        }
    (out / "qc").mkdir(exist_ok=True)
    (out / "qc" / f"{session}.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
