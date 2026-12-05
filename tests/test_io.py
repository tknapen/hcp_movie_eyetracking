"""ASC header auto-detection (eye config + DISPLAY_COORDS must never be assumed)."""

import numpy as np

from hcpet.io import calibration_info, detect_asc_header, read_asc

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


def _htarget_asc(tmp_path):
    """A 500 Hz remote-mode (HTARGET) file in the layout of the 68 HCP runs that use it."""
    lines = [
        "** CONVERTED using edf2asc -c",
        "** DATE: Wed Jun 12 10:00:00 2013",
        "** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED",
        "** VERSION: EYELINK II 1",
        "** SOURCE: EYELINK CL",
        "** EYELINK II CL v4.594 Jul  6 2012",
        "**",
        "MSG\t1000 DISPLAY_COORDS 0 0 1024 768",
        "MSG\t1000 RECCFG CR 500 2 1 L",
        "MSG\t1000 ELCLCFG TOWER",
        "MSG\t1000 GAZE_COORDS 0.00 0.00 1023.00 767.00",
        "START\t1000 \tLEFT\tSAMPLES\tEVENTS",
        "PRESCALER\t1",
        "VPRESCALER\t1",
        "PUPIL\tAREA",
        "EVENTS\tGAZE\tLEFT\tRATE\t 500.00\tTRACKING\tCR\tFILTER\t2",
        "SAMPLES\tGAZE\tLEFT\tHTARGET\tRATE\t 500.00\tTRACKING\tCR\tFILTER\t2",
    ]
    for t in range(1000, 1400, 2):
        if t == 1100:
            lines.append(f"MSG\t{t} TRIALID 1")
        if t == 1200:
            lines.append("SBLINK L 1200")
        if 1200 <= t < 1250:
            lines.append(f"{t}\t   .\t   .\t    0.0\t... \t   .\t   .\t   . .............")
        else:
            lines.append(
                f"{t}\t  577.2\t  250.2\t 1228.0\t... \t  136.0\t  483.0\t  180.6 ..N..TBL.TB.R"
            )
        if t == 1248:
            lines.append("EBLINK L 1200\t1248\t50")
    lines.append("END\t1400 \tSAMPLES\tEVENTS\tRES\t 38.0\t 38.0")
    p = tmp_path / "ht_7T_MOV1_eyetrack.asc"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_detect_htarget(tmp_path):
    h = detect_asc_header(_htarget_asc(tmp_path))
    assert h.htarget is True
    assert h.sampling_rate_hz == 500.0
    assert h.eyes == ("left",)


def test_read_asc_htarget_drops_head_target_columns(tmp_path):
    """The HTARGET columns must not leak into gaze/pupil; markers and blinks survive."""
    rec = read_asc(_htarget_asc(tmp_path), trialid=True)
    s = rec.samples
    assert s.height == 200
    ok = s.filter(s["time_ms"] == 1000)
    assert (ok["x_px"].item(), ok["y_px"].item(), ok["pupil"].item()) == (577.2, 250.2, 1228.0)
    lost = s.filter(s["time_ms"].is_between(1200, 1248))
    assert lost.height == 25
    assert np.isnan(lost["x_px"].cast(float).fill_null(np.nan).to_numpy()).all()
    assert s.filter(s["time_ms"] == 1100)["tr"].item() == "1"
    blinks = rec.events.filter(rec.events["name"] == "blink_eyelink")
    assert blinks.select("onset", "offset").rows() == [(1200, 1248)]


_CAL_BLOCK = """\
MSG\t11867561 !CAL Calibration points:
MSG\t11867562 !CAL Resolution (upd) at screen center: X=1.9, Y=0.9
MSG\t11867562 !CAL Gain Change Proportion: X: 0.452 Y: 0.114
MSG\t11867562 !CAL Gain Ratio (Gy/Gx) = 2.061
MSG\t11867562 !CAL Cross-Gain Ratios: X=0.380, Y=0.197
MSG\t11867565 !CAL CALIBRATION HV5 L LEFT    GOOD
MSG\t11867600 !CAL Resolution (upd) at screen center: X=2.0, Y=1.0
MSG\t11868565 !CAL CALIBRATION HV5 L LEFT    FAIR
START\t11869645 \tLEFT\tSAMPLES\tEVENTS
MSG\t11963565 TRIALID 1
MSG\t11999999 !CAL CALIBRATION HV9 L LEFT    POOR
"""


def test_calibration_info_reads_the_last_calibration_before_trialid_1(tmp_path):
    p = tmp_path / "cal.asc"
    p.write_text(_CAL_BLOCK)
    c = calibration_info(p)
    assert c["n_calibrations"] == 2
    assert (c["cal_type"], c["cal_result"]) == ("HV5", "FAIR")
    assert (c["resolution_x"], c["resolution_y"]) == (2.0, 1.0)
    assert (c["gain_change_x"], c["gain_change_y"]) == (0.452, 0.114)
    assert (c["cross_gain_x"], c["cross_gain_y"]) == (0.38, 0.197)
    assert c["gain_ratio_yx"] == 2.061
    assert c["cal_to_trial1_s"] == 95.0


def test_calibration_info_without_a_calibration(tmp_path):
    p = tmp_path / "none.asc"
    p.write_text("MSG\t1 DISPLAY_COORDS 0 0 1024 768\nMSG\t5 TRIALID 1\n")
    c = calibration_info(p)
    assert c["n_calibrations"] == 0
    assert c["cal_result"] is None
    assert c["cal_to_trial1_s"] is None
