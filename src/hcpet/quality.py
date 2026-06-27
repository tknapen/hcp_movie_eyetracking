"""Biomechanical-plausibility cleaning of gaze traces.

fMRI EyeLink recordings have a failure mode that the tracker does **not** flag as data
loss: the pupil/CR estimate intermittently breaks down at high temporal frequency, so
the reported gaze stays "valid" but *flickers* with dynamics no eye can produce —
impossible velocities/accelerations and rapid back-and-forth excursions. It is worse on
the **vertical** axis (eyelid occlusion + pupil-size artefacts couple into y).

Standard blink/loss masking misses this (the samples are "valid"), so we detect it from
physiology. Two signatures are used:

1. **impossible kinematics** — a sample whose velocity or acceleration exceeds a
   physiological ceiling (a dropout spike);
2. **oscillatory flicker** — a window where the gaze moves fast (high windowed RMS
   velocity) yet barely gets anywhere (low *straightness* = net displacement / path
   length). A saccade is fast but **straight** (net ~ path), so it is not flagged;
   fixational drift is **slow**, so the velocity floor excludes it; only a fast,
   self-cancelling, back-and-forth excursion — flicker — satisfies both. Straightness is
   used instead of a naive velocity-reversal count because at 1 kHz sensor noise makes
   the velocity sign flip almost every sample, so a reversal counter cannot tell a real
   saccade from flicker, whereas straightness can.

The detector is axis-aware: the kinematic ceilings and the velocity floor are tightened
on the vertical axis by ``vertical_factor`` (< 1), because vertical flicker is both more
common and more damaging. Everything is pure ``numpy``/``scipy`` (no ``hedfpy``),
operating on the **dva** trace so thresholds are in physical eye-movement units.

See docs/PLAN.md Stage A ("Clean") and ``configs/qa.yaml`` (``flicker``).
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float
from numpy import ndarray as Array
from scipy.ndimage import binary_dilation, uniform_filter1d


@dataclass(frozen=True, slots=True)
class FlickerParams:
    """Thresholds for biomechanical-plausibility flagging (mirrors ``configs/qa.yaml``).

    Attributes
    ----------
    max_velocity_deg_s : float
        Horizontal eye velocity ceiling. Large human saccades peak well under this; a
        sustained excess is artefactual.
    max_acceleration_deg_s2 : float
        Horizontal acceleration ceiling (saccadic peak acceleration is bounded).
    window_ms : float
        Sliding-window length over which RMS velocity, path length and net displacement
        are measured.
    min_oscillation_velocity_deg_s : float
        A window must sustain at least this windowed RMS velocity to be flicker. Fixational
        drift / microsaccades are slow and so are rejected.
    max_oscillation_straightness : float
        A window counts as oscillatory only if its straightness (net displacement / path
        length, in ``[0, 1]``) is **below** this. Saccades are near-straight (~1) and
        pass; flicker doubles back on itself (~0) and is caught.
    vertical_factor : float
        Scales thresholds for the **vertical** axis (< 1 => stricter: lower velocity /
        acceleration ceilings and a lower velocity floor), because vertical flicker is
        worse. The straightness threshold is shared across axes (raising it would flag
        legitimate vertical saccades).
    pad_ms : float
        Symmetric dilation applied to the flagged mask (flicker corrupts the samples
        immediately around it, as with blink padding).
    """

    max_velocity_deg_s: float = 1000.0
    max_acceleration_deg_s2: float = 100_000.0
    window_ms: float = 50.0
    min_oscillation_velocity_deg_s: float = 50.0
    max_oscillation_straightness: float = 0.5
    vertical_factor: float = 0.6
    pad_ms: float = 20.0


def velocity(pos_deg: Float[Array, " n"], sampling_rate_hz: float) -> Float[Array, " n"]:
    """Central-difference velocity (deg/s) of a position trace (deg)."""
    dt = 1.0 / sampling_rate_hz
    return np.gradient(np.asarray(pos_deg, dtype=np.float64), dt)


def acceleration(pos_deg: Float[Array, " n"], sampling_rate_hz: float) -> Float[Array, " n"]:
    """Central-difference acceleration (deg/s^2) of a position trace (deg)."""
    return velocity(velocity(pos_deg, sampling_rate_hz), sampling_rate_hz)


def _windowed_rms(vel: Float[Array, " n"], window_samples: int) -> Float[Array, " n"]:
    """Windowed RMS of a velocity trace (deg/s); NaNs are treated as zero motion."""
    v = np.nan_to_num(np.asarray(vel, dtype=np.float64), nan=0.0)
    mean_sq = uniform_filter1d(v * v, size=window_samples, mode="nearest")
    return np.sqrt(np.clip(mean_sq, 0.0, None))  # clip guards float-rounding negatives


def _straightness(
    pos: Float[Array, " n"],
    vel: Float[Array, " n"],
    window_samples: int,
    sampling_rate_hz: float,
) -> Float[Array, " n"]:
    """Per-sample windowed straightness = |net displacement| / path length, in [0, 1].

    ~1 for a monotonic excursion (a saccade), ~0 for back-and-forth oscillation (flicker).
    Windows containing NaN positions yield NaN (handled by blink/loss masking elsewhere).
    """
    pos = np.asarray(pos, dtype=np.float64)
    dt = 1.0 / sampling_rate_hz
    speed = np.nan_to_num(np.abs(np.asarray(vel, dtype=np.float64)), nan=0.0)
    path = uniform_filter1d(speed, size=window_samples, mode="nearest") * window_samples * dt
    h = window_samples // 2
    n = pos.size
    idx = np.arange(n)
    lo = np.clip(idx - h, 0, n - 1)
    hi = np.clip(idx + h, 0, n - 1)
    net = np.abs(pos[hi] - pos[lo])
    with np.errstate(invalid="ignore", divide="ignore"):
        return net / np.where(path > 1e-9, path, np.nan)


def flag_axis(
    pos_deg: Float[Array, " n"],
    sampling_rate_hz: float,
    params: FlickerParams,
    *,
    vertical: bool = False,
) -> Bool[Array, " n"]:
    """Flag biomechanically implausible samples on a single axis.

    A sample is flagged if its velocity or acceleration exceeds the (axis-scaled)
    physiological ceiling, or if it sits in a window that is simultaneously fast (RMS
    velocity above the floor) and tortuous (straightness below the threshold) — the
    oscillatory-flicker signature.

    Parameters
    ----------
    pos_deg : array
        Position on one axis, in degrees of visual angle. ``NaN`` (already-missing)
        samples are never flagged here (they are handled by blink/loss masking).
    sampling_rate_hz : float
        Sampling rate of the trace.
    params : FlickerParams
        Thresholds.
    vertical : bool
        If ``True``, tighten the kinematic ceilings and velocity floor by
        ``params.vertical_factor``.

    Returns
    -------
    mask : bool array
        ``True`` where the sample is biomechanically implausible.
    """
    pos = np.asarray(pos_deg, dtype=np.float64)
    f = params.vertical_factor if vertical else 1.0
    vmax = params.max_velocity_deg_s * f
    amax = params.max_acceleration_deg_s2 * f
    vfloor = params.min_oscillation_velocity_deg_s * f
    win = max(3, round(params.window_ms * 1e-3 * sampling_rate_hz))

    vel = velocity(pos, sampling_rate_hz)
    acc = velocity(vel, sampling_rate_hz)

    fast = np.abs(vel) > vmax
    jerky = np.abs(acc) > amax

    rms_v = _windowed_rms(vel, win)
    straight = _straightness(pos, vel, win, sampling_rate_hz)
    oscillation = (rms_v > vfloor) & (straight < params.max_oscillation_straightness)

    return (fast | jerky | oscillation) & np.isfinite(pos)


def flag_biomech_implausible(
    x_dva: Float[Array, " n"],
    y_dva: Float[Array, " n"],
    *,
    sampling_rate_hz: float,
    params: FlickerParams | None = None,
) -> Bool[Array, " n"]:
    """Flag samples whose gaze dynamics are biomechanically impossible (flicker artefact).

    Runs :func:`flag_axis` on each axis (vertical with tightened thresholds), unions the
    two, then dilates by ``params.pad_ms`` because flicker corrupts the immediate
    neighbourhood of each bad sample.

    Parameters
    ----------
    x_dva, y_dva : array
        Horizontal / vertical gaze in degrees of visual angle.
    sampling_rate_hz : float
        Sampling rate.
    params : FlickerParams, optional
        Thresholds (defaults to :class:`FlickerParams`).

    Returns
    -------
    mask : bool array
        ``True`` where the sample should be treated as missing (interpolate / NaN).
    """
    params = params or FlickerParams()
    mask_x = flag_axis(x_dva, sampling_rate_hz, params, vertical=False)
    mask_y = flag_axis(y_dva, sampling_rate_hz, params, vertical=True)
    mask = mask_x | mask_y
    pad = round(params.pad_ms * 1e-3 * sampling_rate_hz)
    if pad > 0 and mask.any():
        mask = binary_dilation(mask, structure=np.ones(2 * pad + 1, dtype=bool))
    return mask


# --- shared cleaning primitive (used by Stage A and Stage C) ----------------------


def blink_mask_from_intervals(
    time_ms: Float[Array, " n"],
    intervals: list[tuple[float, float]],
    pad_before_ms: float,
    pad_after_ms: float,
) -> Bool[Array, " n"]:
    """Boolean mask over ``time_ms`` for padded ``(onset_ms, offset_ms)`` blink intervals."""
    t = np.asarray(time_ms, dtype=np.float64)
    mask = np.zeros(t.size, dtype=bool)
    for onset, offset in intervals:
        mask |= (t >= onset - pad_before_ms) & (t <= offset + pad_after_ms)
    return mask


def interpolate_short_gaps(
    values: Float[Array, " n"],
    bad: Bool[Array, " n"],
    max_gap: int,
) -> tuple[Float[Array, " n"], Bool[Array, " n"]]:
    """Linearly interpolate bad runs no longer than ``max_gap`` samples; NaN beyond.

    Returns the filled array and the boolean mask of samples actually interpolated.
    """
    out = np.asarray(values, dtype=np.float64).copy()
    out[bad] = np.nan
    isnan = ~np.isfinite(out)
    interpolated = np.zeros_like(isnan)
    good = ~isnan
    if good.sum() < 2:
        return out, interpolated
    idx = np.arange(out.size)
    filled = np.interp(idx, idx[good], out[good])
    start: int | None = None
    for i in range(out.size):
        if isnan[i] and start is None:
            start = i
        elif not isnan[i] and start is not None:
            if (i - start) <= max_gap and start > 0:
                out[start:i] = filled[start:i]
                interpolated[start:i] = True
            start = None
    return out, interpolated


@dataclass(frozen=True, slots=True)
class CleanedTrace:
    """Cleaned per-sample dva arrays + the masks that produced them."""

    x_dva: np.ndarray
    y_dva: np.ndarray
    is_blink: np.ndarray
    is_flicker: np.ndarray
    is_interpolated: np.ndarray
    valid: np.ndarray

    @property
    def valid_fraction(self) -> float:
        return float(self.valid.mean()) if self.valid.size else 0.0

    @property
    def flicker_fraction(self) -> float:
        return float(self.is_flicker.mean()) if self.is_flicker.size else 0.0

    @property
    def blink_fraction(self) -> float:
        return float(self.is_blink.mean()) if self.is_blink.size else 0.0


def clean_dva_trace(
    x_dva: Float[Array, " n"],
    y_dva: Float[Array, " n"],
    *,
    time_ms: Float[Array, " n"],
    sampling_rate_hz: float,
    blink_intervals: list[tuple[float, float]] | None = None,
    flicker: FlickerParams | None = None,
    blink_pad_before_ms: float = 100.0,
    blink_pad_after_ms: float = 150.0,
    interp_max_gap_ms: float = 250.0,
    recenter: bool = True,
) -> CleanedTrace:
    """Blink/loss/flicker masking -> short-gap interpolation -> optional median recentre.

    The cohort-agnostic core shared by Stage A (HCP) and Stage C (offline): given a dva
    trace and the tracker's blink intervals, it unions tracker loss (NaN pixels), padded
    blinks, and biomechanical flicker (:func:`flag_biomech_implausible`), interpolates
    short gaps, NaNs long ones, and (optionally) removes the per-run median (drift).
    """
    x = np.asarray(x_dva, dtype=np.float64)
    y = np.asarray(y_dva, dtype=np.float64)
    loss = ~np.isfinite(x) | ~np.isfinite(y)
    blink = blink_mask_from_intervals(
        time_ms, blink_intervals or [], blink_pad_before_ms, blink_pad_after_ms
    )
    flick = flag_biomech_implausible(x, y, sampling_rate_hz=sampling_rate_hz, params=flicker)

    bad = loss | blink | flick
    max_gap = round(interp_max_gap_ms * 1e-3 * sampling_rate_hz)
    x_filled, interp_x = interpolate_short_gaps(x, bad, max_gap)
    y_filled, interp_y = interpolate_short_gaps(y, bad, max_gap)
    interpolated = interp_x | interp_y

    if recenter and np.isfinite(x_filled).any():
        x_filled = x_filled - np.nanmedian(x_filled)
        y_filled = y_filled - np.nanmedian(y_filled)

    valid = np.isfinite(x_filled) & np.isfinite(y_filled)
    return CleanedTrace(
        x_dva=x_filled,
        y_dva=y_filled,
        is_blink=blink,
        is_flicker=flick,
        is_interpolated=interpolated,
        valid=valid,
    )
