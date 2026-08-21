"""Spatial QA of the deepMReye eyeball box — is the box actually ON the eyeballs?

deepMReye's only spatial step is a linear (``Similarity``) ANTs registration of the EPI to
its template, from which a fixed bounding box around the orbits is cut. Nothing downstream
checks that the cut landed on the orbits, and the only gate in the training scripts
(``nonzero_frac >= 0.05``) catches *empty* boxes, not *mis-placed* ones. A box that is
offset still contains bright tissue, trains happily, and produces confident nonsense.

The metrics here are computed from the box itself (temporal mean = anatomy, temporal std =
motion). Validated against held-out recovery on the runs where the subject's own EyeLink is
available: ``edge_frac`` — the share of eyeball-bright voxels sitting on the box boundary,
i.e. a clipped orbit — is the strongest single predictor (corr about -0.8 with recovery).

    from hcpet import regqa
    table = regqa.scan(regqa.find_masks("stageB_all"))
"""

from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy import ndimage

if TYPE_CHECKING:
    from collections.abc import Iterable

GEN = Path("data/generated")
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
MASK_DIRS = ("stageB_all", "stageB_prod", "stageB_qc", "stageB_pa", "stageB_ap", "stageB_smoke")

#: Registration is called PLACED when the eyeball mass is clear of the box boundary.
#: Calibrated on labelled runs: every run with recovery r > 0.8 sits at <= 0.04, every run
#: with r < 0.15 sits at >= 0.09.
EDGE_FRAC_GATE = 0.05
#: Brightness percentile (within the non-empty box) taken as "eyeball tissue".
BRIGHT_PCTILE = 90


def find_masks(dirname: str) -> list[Path]:
    """All mask pickles in one generated dir, sorted."""
    return sorted((GEN / dirname).glob("mask_*.p"))


def parse_base(path: Path) -> dict[str, str]:
    """``mask_100610_7T_tfMRI_MOVIE1_AP.p`` -> subject / movie / direction."""
    base = path.name[len("mask_") : -len(".p")]
    parts = base.split("_")
    subject = parts[0]
    movie = next((p for p in parts if p.startswith("MOVIE")), "?")
    direction = "AP" if base.endswith("_AP") else "PA" if base.endswith("_PA") else "?"
    return {"subject": subject, "movie": movie, "direction": direction, "base": base}


def box_metrics(box: np.ndarray) -> dict[str, float]:
    """Spatial-quality metrics for one extracted eyeball box (x, y, z, t).

    ``degenerate`` marks an empty/constant box (the existing training gate). The other
    metrics are only meaningful when it is False.
    """
    mean = box.mean(-1)
    std = box.std(-1)
    nz = mean > 0
    nonzero_frac = float(nz.mean())
    empty = {
        "nonzero_frac": nonzero_frac,
        "degenerate": True,
        "edge_frac": float("nan"),
        "balance": float("nan"),
        "top2_frac": float("nan"),
        "n_blobs": float("nan"),
        "motion_in_bright": float("nan"),
        "bright_frac": float("nan"),
        "centroid_x": float("nan"),
        "centroid_y": float("nan"),
        "centroid_z": float("nan"),
        "eyeball_tsnr": float("nan"),
    }
    if nonzero_frac < 0.02 or float(np.nanstd(box)) == 0.0:
        return empty

    bright = (mean >= np.percentile(mean[nz], BRIGHT_PCTILE)) & nz
    if not bright.any():
        return empty

    # --- clipping: eyeball tissue sitting on the box face means the orbit is cut off ---
    edge = np.zeros_like(bright)
    edge[0] = edge[-1] = True
    edge[:, 0] = edge[:, -1] = True
    edge[:, :, 0] = edge[:, :, -1] = True
    edge_frac = float((bright & edge).sum() / bright.sum())

    # --- bilaterality: two orbits of comparable mass either side of the midline ---
    midx = bright.shape[0] // 2
    mass_l, mass_r = float(bright[:midx].sum()), float(bright[midx:].sum())
    balance = float(min(mass_l, mass_r) / max(mass_l, mass_r, 1.0))

    # --- blob structure: bright tissue should form ~2 compact components ---
    labels, n_blobs = ndimage.label(bright)
    sizes = np.bincount(labels.ravel())[1:]
    top2_frac = float(np.sort(sizes)[::-1][:2].sum() / max(sizes.sum(), 1))

    # --- motion should live where the anatomy is (real eye movement, not drift/edge) ---
    motion_in_bright = float(std[bright].sum() / max(std[nz].sum(), 1e-9))

    idx = np.asarray(np.nonzero(bright), dtype=float)
    centroid = idx.mean(1) / np.asarray(bright.shape, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        tsnr = mean[bright] / std[bright]
    tsnr = tsnr[np.isfinite(tsnr)]

    return {
        "nonzero_frac": nonzero_frac,
        "degenerate": False,
        "edge_frac": edge_frac,
        "balance": balance,
        "top2_frac": top2_frac,
        "n_blobs": float(n_blobs),
        "motion_in_bright": motion_in_bright,
        "bright_frac": float(bright.sum() / nz.sum()),
        "centroid_x": float(centroid[0]),
        "centroid_y": float(centroid[1]),
        "centroid_z": float(centroid[2]),
        "eyeball_tsnr": float(np.median(tsnr)) if tsnr.size else float("nan"),
    }


def _one(path: Path) -> dict[str, object]:
    try:
        with path.open("rb") as fh:
            box = pickle.load(fh)
        met = box_metrics(np.asarray(box))
        err = ""
    except Exception as exc:  # a corrupt pickle must not kill a 700-file scan
        met = box_metrics(np.zeros((2, 2, 2, 2), dtype=np.float32))
        err = f"{type(exc).__name__}: {exc}"
    return {**parse_base(path), **met, "error": err, "path": str(path)}


def scan(paths: Iterable[Path], jobs: int = 12) -> pl.DataFrame:
    """Metrics for many masks, in parallel. Returns one row per mask.

    Falls back to a serial pass when a process pool cannot be started — importing
    ``__main__`` fails for callers run from stdin (``python - <<EOF``, notebooks), and a
    slow scan beats a crash.
    """
    paths = list(paths)
    if not paths:
        return pl.DataFrame()
    if jobs <= 1:
        rows = [_one(p) for p in paths]
    else:
        try:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                rows = list(pool.map(_one, paths, chunksize=4))
        except (OSError, EOFError, RuntimeError):
            rows = [_one(p) for p in paths]
    table = pl.DataFrame(rows)
    return table.with_columns(
        pl.col("movie").replace_strict(ENC, default="?").alias("encoding"),
        (pl.col("edge_frac") <= EDGE_FRAC_GATE).fill_null(False).alias("placed"),
    )


def gate_summary(table: pl.DataFrame, by: str | None = None) -> pl.DataFrame:
    """How many boxes are well-placed, optionally split by a column (e.g. ``encoding``)."""
    usable = table.filter(~pl.col("degenerate"))
    group = [by] if by else []
    agg = usable.group_by(group) if group else usable.group_by(pl.lit(1).alias("_all"))
    out = agg.agg(
        pl.len().alias("n"),
        pl.col("placed").sum().alias("n_placed"),
        pl.col("edge_frac").median().alias("median_edge_frac"),
    ).with_columns((pl.col("n_placed") / pl.col("n")).alias("frac_placed"))
    return out.sort(by) if by else out
