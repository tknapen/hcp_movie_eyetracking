"""ASC header auto-detection (eye config + DISPLAY_COORDS must never be assumed)."""

import numpy as np

from hcpet.io import detect_asc_header, read_asc

_HCP_MONOCULAR = """\
** CONVERTED FROM something.edf
MSG\t5548388 DISPLAY_COORDS 0 0 1024 768
MSG\t5708646 RECCFG CR 1000 1 1 L
SAMPLES\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2
5708669\t  977.4\t  566.9\t 5054.0\t.....
"""

_OFFLINE_BINOCULAR = """\
** CONVERTED FROM offline.edf
MSG\t5548388 DISPLAY_COORDS 0 0 1920 1080
SAMPLES\tGAZE\tLEFT\tRIGHT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2
5708669\t  977.4\t  566.9\t 5054.0\t  952.0\t  549.3\t 4680.0\t.....
"""


def test_detect_hcp_monocular(tmp_path):
    p = tmp_path / "hcp.asc"
    p.write_text(_HCP_MONOCULAR)
    h = detect_asc_header(p)
    assert (h.display_width_px, h.display_height_px) == (1024, 768)
    assert h.eyes == ("left",)
    assert h.binocular is False
    assert h.sampling_rate_hz == 1000.0


def test_detect_offline_binocular(tmp_path):
    p = tmp_path / "offline.asc"
    p.write_text(_OFFLINE_BINOCULAR)
    h = detect_asc_header(p)
    assert (h.display_width_px, h.display_height_px) == (1920, 1080)
    assert set(h.eyes) == {"left", "right"}
    assert h.binocular is True


def test_read_asc_lost_samples_are_nan_with_pupil_zero(synthetic_hcp_asc):
    """EyeLink writes lost gaze as '.', pupil 0.0: x/y must arrive as missing, not 0."""
    rec = read_asc(synthetic_hcp_asc, trialid=True)
    s = rec.samples
    lost = s.filter(s["time_ms"].is_between(2500, 2599))
    assert lost.height == 100
    assert np.isnan(lost["x_px"].to_numpy()).all()
    assert np.isnan(lost["y_px"].to_numpy()).all()
    assert (lost["pupil"].to_numpy() == 0.0).all()
    zero = s.filter(s["time_ms"] == 3600)
    assert (zero["x_px"].item(), zero["y_px"].item()) == (0.0, 0.0)
    assert s.filter(s["time_ms"] == 1099)["tr"].item() is None
    assert s.filter(s["time_ms"] == 1100)["tr"].item() == "1"
    blinks = rec.events.filter(rec.events["name"] == "blink_eyelink")
    assert blinks.select("onset", "offset").rows() == [(2500, 2599)]
