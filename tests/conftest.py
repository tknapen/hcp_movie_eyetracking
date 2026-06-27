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
