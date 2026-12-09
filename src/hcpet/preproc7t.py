"""HCP 7T movie EPI preprocessing before deepMReye: run table, motion summary, QC metrics.

The heavy lifting is FSL (scripts/preproc7t/*.sh) driven by workflow/preproc7t/Snakefile;
this module holds the pure-python pieces so they can be tested:

* :func:`run_table` enumerates the raw movie runs and groups them into **sessions** by the
  content of their spin-echo fieldmap pair. In HCP 7T each session's SE pair is copied into
  both movie-run folders (MOVIE1_AP + MOVIE2_PA, MOVIE3_PA + MOVIE4_AP), so topup runs once per
  session. Grouping by content, not by movie name, keeps a re-acquired pair separate.
* :func:`framewise_displacement` and :func:`motion_summary` read mcflirt's ``.par``.
* :func:`eye_mask` and :func:`overlap` give the topup check: after correction the AP and PA
  runs of a session sit in the same undistorted space, so their eyes should coincide.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

MOVIES = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}


@dataclass(frozen=True)
class Run:
    subject: str
    movie: str
    encoding: str
    bold: Path
    sbref: Path
    se_ap: Path
    se_pa: Path

    @property
    def base(self) -> str:
        """The raw EPI's stem, which deepMReye uses to name the box (mask_<base>.p)."""
        return f"{self.subject}_7T_tfMRI_{self.movie}_{self.encoding}"


def run_dir(raw_root: Path, subject: str, movie: str) -> Path:
    enc = MOVIES[movie]
    return raw_root / subject / "unprocessed" / "7T" / f"tfMRI_{movie}_{enc}"


def find_runs(raw_root: Path) -> tuple[list[Run], list[str]]:
    """Every movie run with BOLD, SBRef and both SE fieldmaps; plus why others were skipped."""
    runs, skipped = [], []
    for bold in sorted(raw_root.glob("*/unprocessed/7T/tfMRI_MOVIE*/*_7T_tfMRI_MOVIE*.nii.gz")):
        if bold.name.endswith("_SBRef.nii.gz"):
            continue
        subject = bold.name.split("_")[0]
        movie = next(p for p in bold.name.split("_") if p.startswith("MOVIE"))
        enc = MOVIES[movie]
        d = bold.parent
        sbref = d / f"{subject}_7T_tfMRI_{movie}_{enc}_SBRef.nii.gz"
        se_ap = d / f"{subject}_7T_SpinEchoFieldMap_AP.nii.gz"
        se_pa = d / f"{subject}_7T_SpinEchoFieldMap_PA.nii.gz"
        missing = [p.name for p in (sbref, se_ap, se_pa) if not p.is_file()]
        if missing:
            skipped.append(f"{bold.name}: missing {', '.join(missing)}")
            continue
        runs.append(Run(subject, movie, enc, bold, sbref, se_ap, se_pa))
    return runs, skipped


def file_md5(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def session_key(subject: str, se_ap_md5: str, se_pa_md5: str) -> str:
    """Session id: subject plus a short hash of the SE pair's content."""
    return f"{subject}_se{hashlib.md5((se_ap_md5 + se_pa_md5).encode()).hexdigest()[:8]}"


def framewise_displacement(par: np.ndarray, radius_mm: float = 50.0) -> np.ndarray:
    """Power et al. (2012) FD from mcflirt parameters (rx ry rz in rad, tx ty tz in mm).

    Returns n-1 values: sum of |d translation| + radius x sum of |d rotation|.
    """
    par = np.asarray(par, dtype=float)
    if par.ndim != 2 or par.shape[1] != 6:
        raise ValueError(f"expected (n, 6) mcflirt parameters, got {par.shape}")
    d = np.abs(np.diff(par, axis=0))
    return d[:, 3:].sum(axis=1) + radius_mm * d[:, :3].sum(axis=1)


def motion_summary(par: np.ndarray) -> dict[str, float]:
    par = np.asarray(par, dtype=float)
    fd = framewise_displacement(par)
    rel = par - par[0]
    return {
        "n_vols": float(len(par)),
        "fd_mean": float(fd.mean()),
        "fd_median": float(np.median(fd)),
        "fd_p95": float(np.percentile(fd, 95)),
        "frac_fd_gt_0p5": float((fd > 0.5).mean()),
        "max_trans_mm": float(np.abs(rel[:, 3:]).max()),
        "max_rot_deg": float(np.degrees(np.abs(rel[:, :3]).max())),
    }


def eye_mask(ref: np.ndarray, z_cut: int = 20, pct: float = 99.0) -> np.ndarray:
    """The two largest bright blobs in the anterior-inferior slab of a native EPI-space image.

    HCP 7T native grids store anterior at high j and inferior at low k (as box-options/native.py
    found); the vitreous is the brightest tissue there.
    """
    from scipy import ndimage

    ny = ref.shape[1]
    slab = np.zeros(ref.shape, bool)
    slab[:, int(0.6 * ny) :, :z_cut] = True
    thr = np.percentile(ref[slab], pct)
    lab, n = ndimage.label((ref >= thr) & slab)
    if n == 0:
        return np.zeros(ref.shape, bool)
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.argsort(sizes)[::-1][:2] + 1
    return np.isin(lab, keep)


def overlap(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Pearson r between two images inside a mask (NaN if the mask is too small)."""
    m = mask & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 50:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])
