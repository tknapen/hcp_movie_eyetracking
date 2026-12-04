"""Shared test fixtures (synthetic; no data outside the repo — lab-conventions/04)."""

import numpy as np
import polars as pl
import pytest

from hcpet.gaze import CANONICAL_DTYPES
from hcpet.geometry import ScreenGeometry


@pytest.fixture
def offline_geometry() -> ScreenGeometry:
    """Offline rig geometry (matches configs/geometry/offline.yaml)."""
    return ScreenGeometry(
        name="offline",
        width_px=1920,
        height_px=1080,
        width_cm=69.0,
        height_cm=38.8,
        distance_cm=165.0,
        sampling_rate_hz=1000,
        binocular=True,
    )


@pytest.fixture
def hcp_geometry_filled() -> ScreenGeometry:
    """A *hypothetical* fully-specified HCP geometry, for round-trip tests only.

    The real configs/geometry/hcp.yaml leaves the physical size unknown on purpose.
    """
    return ScreenGeometry(
        name="hcp_test",
        width_px=1024,
        height_px=768,
        width_cm=42.0,
        height_cm=31.5,
        distance_cm=100.0,
        sampling_rate_hz=1000,
        binocular=False,
    )


@pytest.fixture
def valid_gaze_frame() -> pl.DataFrame:
    """A minimal frame conforming to the canonical GazeTrace schema."""
    n = 8
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "tr": list(range(n)),
            "time_s": [float(i) for i in range(n)],
            "gaze_x_dva": rng.normal(size=n),
            "gaze_y_dva": rng.normal(size=n),
            "confidence": rng.uniform(size=n),
            "source": ["eyelink_inscanner"] * n,
            "eye": ["mono"] * n,
            "segment": ["clip_0"] * n,
            "version": ["pre"] * n,
        },
        schema_overrides=CANONICAL_DTYPES,
    )


_ASC_HEADER = [
    "** CONVERTED FROM synth.edf",
    "** DATE: Wed Jun 12 10:00:00 2013",
    "** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED",
    "** VERSION: EYELINK II 1",
    "** SOURCE: EYELINK CL",
    "** EYELINK II CL v4.594 Jul  6 2012",
    "**",
    "MSG\t1000 DISPLAY_COORDS 0 0 1024 768",
    "MSG\t1000 RECCFG CR 1000 2 1 L",
    "MSG\t1000 ELCLCFG TOWER",
    "MSG\t1000 GAZE_COORDS 0.00 0.00 1023.00 767.00",
    "START\t1000\tLEFT\tSAMPLES\tEVENTS",
    "PRESCALER\t1",
    "VPRESCALER\t1",
    "PUPIL\tAREA",
    "EVENTS\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2",
    "SAMPLES\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2",
]


@pytest.fixture
def synthetic_hcp_asc(tmp_path):
    """A 3.5-s HCP-style monocular 1 kHz ``.asc`` (layout copied from a real HCP header).

    Recording 1000..4499 ms; ``TRIALID k`` at 1100 + 1000(k-1) ms, k = 1..4. Fixation at
    (560, 336) px = (+1, +1) dva. Loss written as ``.`` with pupil 0.0 at 1050..1059
    (before TRIALID 1) and in a blink 2500..2599 (with SBLINK/EBLINK); one ``0.0 0.0``
    sample at 3600. Messages are interleaved in time order, as in real files.
    """
    lines = list(_ASC_HEADER)
    for t in range(1000, 4500):
        if t >= 1100 and (t - 1100) % 1000 == 0:
            lines.append(f"MSG\t{t} TRIALID {(t - 1100) // 1000 + 1}")
        if t == 2500:
            lines.append("SBLINK L 2500")
        if 1050 <= t < 1060 or 2500 <= t < 2600:
            lines.append(f"{t}\t   .\t   .\t    0.0\t...")
        elif t == 3600:
            lines.append(f"{t}\t   0.0\t   0.0\t 5000.0\t...")
        else:
            lines.append(f"{t}\t  560.0\t  336.0\t 5000.0\t...")
        if t == 2599:
            lines.append("EBLINK L 2500\t2599\t100")
    lines.append("END\t4500 \tSAMPLES\tEVENTS\tRES\t 38.0\t 38.0")
    path = tmp_path / "synth_7T_MOV1_eyetrack.asc"
    path.write_text("\n".join(lines) + "\n")
    return path
