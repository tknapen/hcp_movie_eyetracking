"""Stage A — in-scanner HCP EyeLink pipeline.

Parse the HCP ``*_eyetrack.asc`` (the usable ~50%), align to fMRI via ``TRIALID``,
clean (blink/drift/dva), and classify usability — the usability table defines the
deepMReye leave-subjects-out training set. Standardizes on ``pymovements`` + ``hedfpy``
(``cili`` dropped). See docs/PLAN.md Stage A for the full design and QA thresholds.
"""

from pathlib import Path

import polars as pl


def ingest(hcp_raw_root: Path, out_dir: Path) -> pl.DataFrame:
    """Discover HCP ``*_eyetrack.asc`` and build a per-run symlink intake.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): glob
    ``{sj}/unprocessed/7T/tfMRI*/LINKED_DATA/EYETRACKER/*_eyetrack.asc``; write a
    symlink intake + ``*_intake.json`` (detected geometry/eye/rate/TR count via
    :func:`hcpet.io.detect_asc_header`); record ``*_eyetrack_summary.csv`` as QA priors.
    """
    raise NotImplementedError("Stage A ingest — see docs/PLAN.md Stage A.")


def parse_and_align(asc_path: Path, *, n_tr_expected: int):
    """Parse one ``.asc`` and map EyeLink samples onto the TR grid via ``TRIALID``.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): ``pymovements.gaze.from_asc`` with a ``TRIALID``
    pattern; Theil-Sen/RANSAC fit ``eltime ~ a + 1000ms*tr`` to survive dropped/duplicate
    markers; clip to ``[TRIALID_1, TRIALID_N)``; annotate segments via
    :mod:`hcpet.segments`. Raises :class:`hcpet.errors.AlignmentError` on bad sync.
    """
    raise NotImplementedError("Stage A parse/align — see docs/PLAN.md Stage A.")


def clean(samples, events):
    """Blink removal/interpolation, drift/decalibration handling, px->dva.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): union(EyeLink EBLINK, hedfpy blink) -> pad
    (+100/+150 ms) -> linear interp (<250 ms) -> per-clip median recenter + low-freq
    detrend -> :meth:`hcpet.geometry.ScreenGeometry.pix2dva` (HCP geometry).
    """
    raise NotImplementedError("Stage A cleaning — see docs/PLAN.md Stage A.")


def compute_qa(trace, *, normative=None) -> dict[str, float]:
    """Compute per-run QA metrics and the 3-tier usability label.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): thresholds from ``configs/qa.yaml``; ``corr_to_normative``
    (vs Stage-C C̄) is the discriminating metric. Output rows of ``usability_table.tsv``.
    """
    raise NotImplementedError("Stage A QA — see docs/PLAN.md Stage A.")
