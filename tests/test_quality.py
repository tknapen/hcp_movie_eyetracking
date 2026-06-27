"""Biomechanical-plausibility flicker detection (src/hcpet/quality.py).

Synthetic fixtures only (lab-conventions/04): a clean fixation and a realistic saccade
must survive untouched; high-frequency flicker must be caught; and the vertical axis must
be treated more aggressively than the horizontal one.
"""

import numpy as np

from hcpet.quality import (
    FlickerParams,
    clean_dva_trace,
    flag_axis,
    flag_biomech_implausible,
    interpolate_short_gaps,
)

SR = 1000.0


def _t(n: int) -> np.ndarray:
    return np.arange(n) / SR


def _smooth_saccade(n: int, amp_deg: float, onset_s: float, dur_s: float) -> np.ndarray:
    """A realistic, smooth (raised-cosine) saccade of given amplitude/duration."""
    t = _t(n)
    pos = np.zeros(n)
    ramp = (t - onset_s) / dur_s
    in_sacc = (ramp >= 0) & (ramp <= 1)
    pos[in_sacc] = amp_deg * 0.5 * (1 - np.cos(np.pi * ramp[in_sacc]))
    pos[t > onset_s + dur_s] = amp_deg
    return pos


def test_clean_fixation_not_flagged():
    """A near-still fixation with tiny sensor noise is essentially never flagged."""
    rng = np.random.default_rng(0)
    n = 5000
    x = 2.0 + rng.normal(scale=0.005, size=n)
    y = -1.0 + rng.normal(scale=0.005, size=n)
    mask = flag_biomech_implausible(x, y, sampling_rate_hz=SR)
    assert mask.mean() < 0.01


def test_realistic_saccade_not_flagged():
    """A normal 10 deg saccade (smooth, monotonic) is not flagged as flicker."""
    n = 3000
    x = _smooth_saccade(n, amp_deg=10.0, onset_s=1.0, dur_s=0.045)
    y = np.zeros(n)
    mask = flag_biomech_implausible(x, y, sampling_rate_hz=SR)
    assert mask.mean() < 0.02


def test_high_frequency_flicker_is_flagged():
    """An 80 Hz, ~1.5 deg oscillation (impossible) is flagged on both axes."""
    n = 4000
    t = _t(n)
    osc = 1.5 * np.sin(2 * np.pi * 80.0 * t)
    mask_x = flag_axis(osc, SR, FlickerParams(), vertical=False)
    mask_y = flag_axis(osc, SR, FlickerParams(), vertical=True)
    assert mask_x.mean() > 0.8
    assert mask_y.mean() > 0.8


def test_vertical_is_stricter_than_horizontal():
    """A moderate 30 Hz, 0.3 deg oscillation is caught on y but not on x.

    Its windowed RMS velocity (~40 deg/s) clears the vertical floor (50 * 0.6 = 30) but
    not the horizontal one (50); it is tortuous (oscillatory) on both axes, so only the
    axis-scaled velocity floor distinguishes them. The same waveform is therefore flagged
    vertically and passes horizontally — vertical is treated more aggressively.
    """
    n = 4000
    t = _t(n)
    osc = 0.3 * np.sin(2 * np.pi * 30.0 * t)
    mask_x = flag_axis(osc, SR, FlickerParams(), vertical=False)
    mask_y = flag_axis(osc, SR, FlickerParams(), vertical=True)
    assert mask_y.mean() > 0.5
    assert mask_x.mean() < 0.05


def test_velocity_spike_is_flagged():
    """A single impossible jump (dropout spike) exceeds the velocity ceiling."""
    n = 1000
    x = np.full(n, 3.0)
    x[500] = 3.0 + 5.0  # 5 deg jump in 1 ms => 5000 deg/s, way over ceiling
    y = np.zeros(n)
    mask = flag_biomech_implausible(x, y, sampling_rate_hz=SR)
    assert mask[500]


def test_nans_do_not_crash_and_are_not_flagged():
    """NaN (already-missing) samples are handled by blink masking, not flagged here."""
    n = 2000
    rng = np.random.default_rng(1)
    x = 1.0 + rng.normal(scale=0.005, size=n)
    y = rng.normal(scale=0.005, size=n)
    x[800:850] = np.nan
    mask = flag_biomech_implausible(x, y, sampling_rate_hz=SR)
    assert not mask[800:850].any()
    assert np.isfinite(mask).all()  # mask is boolean, no propagation


def test_padding_dilates_flag_region():
    """Flagged regions are dilated by pad_ms to cover corrupted neighbours."""
    n = 2000
    t = _t(n)
    x = np.zeros(n)
    # a short burst of flicker in the middle
    burst = (t > 1.0) & (t < 1.05)
    x[burst] = 1.5 * np.sin(2 * np.pi * 80.0 * t[burst])
    y = np.zeros(n)
    params = FlickerParams(pad_ms=30.0)
    mask = flag_biomech_implausible(x, y, sampling_rate_hz=SR, params=params)
    no_pad = flag_biomech_implausible(x, y, sampling_rate_hz=SR, params=FlickerParams(pad_ms=0.0))
    assert mask.sum() > no_pad.sum()


def test_interpolate_short_gaps_fills_short_not_long():
    values = np.arange(100, dtype=float)
    bad = np.zeros(100, dtype=bool)
    bad[20:25] = True  # 5-sample gap -> filled
    bad[50:90] = True  # 40-sample gap -> left NaN
    filled, interp = interpolate_short_gaps(values, bad, max_gap=10)
    assert np.isfinite(filled[20:25]).all()
    assert interp[20:25].all()
    assert np.allclose(filled[20:25], values[20:25])  # linear ramp recovered exactly
    assert not np.isfinite(filled[50:90]).any()
    assert not interp[50:90].any()


def test_clean_dva_trace_unions_loss_blink_flicker():
    n = 4000
    t = _t(n)
    x = np.zeros(n)
    y = np.zeros(n)
    x[100:150] = np.nan  # short loss (50 ms) -> interpolated -> valid
    x[2500:3000] = np.nan  # long loss (500 ms > 250) -> stays NaN -> not valid
    burst = (t > 1.0) & (t < 1.06)
    y[burst] = 1.5 * np.sin(2 * np.pi * 80.0 * t[burst])  # flicker
    time_ms = np.arange(n, dtype=float)
    res = clean_dva_trace(
        x,
        y,
        time_ms=time_ms,
        sampling_rate_hz=SR,
        blink_intervals=[(1500.0, 1600.0)],
    )
    # short loss gap is interpolated back to valid
    assert res.is_interpolated[100:150].all()
    assert res.valid[100:150].all()
    # long loss gap stays NaN -> not valid, not interpolated
    assert not res.valid[2500:3000].any()
    assert not res.is_interpolated[2500:3000].any()
    assert res.is_blink[1500:1600].any()  # blink masked
    assert res.is_flicker[burst].any()  # flicker caught
