"""Stage A pure helpers — synthetic only (src/hcpet/eyelink.py)."""

import polars as pl

from hcpet.eyelink import _blink_intervals, hcp_geometry, to_tr_grid


def test_hcp_geometry_default_is_angular_48_px_per_deg():
    geom = hcp_geometry()
    assert abs(geom.px_per_deg_at_center() - 48.0) < 1e-9


def test_hcp_geometry_resolution_override_rescales():
    """A per-file DISPLAY_COORDS override keeps the 16 deg height (deg/px rescales)."""
    geom = hcp_geometry(header_width_px=1280, header_height_px=1024)
    assert geom.height_px == 1024
    assert abs(geom.px_per_deg_at_center() - 1024 / 16.0) < 1e-9


def test_blink_intervals_extracts_pairs():
    events = pl.DataFrame(
        {
            "name": ["fixation_eyelink", "blink_eyelink", "saccade_eyelink", "blink_eyelink"],
            "onset": [10, 100, 200, 500],
            "offset": [90, 150, 230, 560],
        }
    )
    assert _blink_intervals(events) == [(100, 150), (500, 560)]
    assert _blink_intervals(pl.DataFrame()) == []


def test_to_tr_grid_aggregates_per_tr_over_valid_samples():
    # 3 TRs x 1000 samples; tr 1 fully invalid, others valid with known medians
    rows = []
    for tr in range(3):
        for _ in range(1000):
            valid = tr != 1
            rows.append(
                {
                    "tr": tr,
                    "gaze_x_dva": float(tr),
                    "gaze_y_dva": -float(tr),
                    "valid": valid,
                    "is_blink": not valid,
                    "is_flicker": False,
                }
            )
    trace = pl.DataFrame(rows)
    grid = to_tr_grid(trace, n_tr=4)
    assert grid.height == 4
    assert grid["gaze_x_dva"][0] == 0.0
    assert grid["gaze_x_dva"][2] == 2.0
    assert grid["valid_fraction"][1] == 0.0  # all-invalid TR
    assert grid["valid_fraction"][3] == 0.0  # TR with no samples at all
    assert grid["gaze_x_dva"][1] is None  # no valid samples -> null gaze
    assert grid["gaze_x_dva"][3] is None  # no samples at all -> null gaze
