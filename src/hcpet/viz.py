"""All plotting (lab-style/05-plotting.md).

Plot functions take already-computed inputs and an optional ``ax``, return the ``Axes``,
and never call ``plt.show``/``savefig``/``close``. Final figures are composed by a script
or pipeline rule that writes to ``results/figures/``.
"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet.gaze import validate_gaze_frame


def plot_gaze_trace(gaze: pl.DataFrame, *, ax: plt.Axes | None = None) -> plt.Axes:
    """Plot horizontal and vertical gaze (dva) over time for one run.

    Parameters
    ----------
    gaze : polars.DataFrame
        A validated gaze frame (must contain ``time_s``, ``gaze_x_dva``, ``gaze_y_dva``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. A new Figure/Axes is created if ``None``.

    Returns
    -------
    matplotlib.axes.Axes
    """
    validate_gaze_frame(gaze)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
    t = gaze["time_s"].to_numpy()
    ax.plot(t, gaze["gaze_x_dva"].to_numpy(), lw=0.8, label="gaze x")
    ax.plot(t, gaze["gaze_y_dva"].to_numpy(), lw=0.8, label="gaze y")
    ax.axhline(0.0, color="0.6", lw=0.5)
    ax.set_xlabel("Movie time (s)")
    ax.set_ylabel("Gaze (dva)")
    ax.legend(loc="upper right", frameon=False)
    return ax


def plot_gaze_density(
    x_dva: np.ndarray,
    y_dva: np.ndarray,
    *,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot a 2D gaze-density ("where people look") map.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): smoothed 2D histogram (Gaussian ~1 dva), ``cividis``,
    equal aspect, dva axes centred at 0. Used for the C̄ / cross-method density comparison.
    """
    raise NotImplementedError("gaze-density map — see docs/PLAN.md Stage D aim 1.")
