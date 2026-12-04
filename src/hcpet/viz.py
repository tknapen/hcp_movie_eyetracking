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


def _unit(img: np.ndarray) -> np.ndarray:
    """Scale an image to [0, 1] between its 1st and 99.5th percentile."""
    lo, hi = np.percentile(img, [1.0, 99.5])
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros_like(img)


def box_pair_image(
    old: tuple[np.ndarray, np.ndarray],
    new: tuple[np.ndarray, np.ndarray],
    *,
    scale: int = 4,
    gap: int = 4,
    gutter: int = 14,
    background: float = 0.06,
) -> np.ndarray:
    """Compose old|new eyeball-box projections into one greyscale image.

    Each side is ``(axial, coronal)`` as returned by ``hcpet.status.box_projections``
    (arrays indexed ``(x, y)`` and ``(x, z)``). Each column stacks axial over coronal,
    z up, so an orbit cut by the top face reads as a flat edge at the top of the coronal
    view. Each projection is scaled to its own percentile range, so brightness is not
    comparable across runs — only shape and position are. Old box left, new box right.

    Returns
    -------
    numpy.ndarray
        2-D float array in [0, 1], upsampled ``scale`` times with nearest neighbour.
    """

    def column(pair: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        axial, coronal = (np.kron(_unit(a).T[::-1], np.ones((scale, scale))) for a in pair)
        spacer = np.full((gap, axial.shape[1]), background)
        return np.vstack([axial, spacer, coronal])

    left, right = column(old), column(new)
    height = max(left.shape[0], right.shape[0])

    def pad(a: np.ndarray) -> np.ndarray:
        return np.vstack([a, np.full((height - a.shape[0], a.shape[1]), background)])

    divider = np.full((height, gutter), background)
    divider[:, gutter // 2 - 1 : gutter // 2 + 1] = 0.45  # thin grey rule between old and new
    return np.hstack([pad(left), divider, pad(right)])


#: Grey used for gaps and padding in the box-review tiles (voxels outside the mask are 0).
BOX_BG = 0.16


def box_window(mean: np.ndarray) -> tuple[float, float]:
    """Display window for one box: 1st-99.8th percentile of its non-zero voxels.

    deepMReye zeroes every voxel outside its eye mask, so the zeros are excluded;
    one window per box keeps the ortho views and the slices of a run comparable.
    """
    nz = mean[mean != 0]
    if nz.size < 10:
        return 0.0, 1.0
    lo, hi = np.percentile(nz, [1.0, 99.8])
    return float(lo), float(hi) if hi > lo else float(lo) + 1.0


def _win(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0)


def box_ortho_tile(mean: np.ndarray, *, gap: int = 1, background: float = BOX_BG) -> np.ndarray:
    """Maximum-intensity projections of a box's temporal mean, in an L layout, scale 1.

    ``mean`` is indexed ``(x, y, z)``. Top left: axial (collapse z; x across, y up).
    Bottom left: coronal (collapse y; x across, z up), sharing x with the axial view.
    Bottom right: sagittal (collapse x; y across, z up), sharing z with the coronal view.
    An eyeball cut by a box face shows as a flat edge on that side. Upscale for display
    with nearest neighbour (the page uses ``image-rendering: pixelated``).

    Returns
    -------
    numpy.ndarray
        2-D float array in [0, 1] of shape ``(ny + gap + nz, nx + gap + ny)``.
    """
    lo, hi = box_window(mean)
    nx, ny, nz = mean.shape
    out = np.full((ny + gap + nz, nx + gap + ny), background)
    out[:ny, :nx] = _win(mean.max(2), lo, hi).T[::-1]
    out[ny + gap :, :nx] = _win(mean.max(1), lo, hi).T[::-1]
    out[ny + gap :, nx + gap :] = _win(mean.max(0), lo, hi).T[::-1]
    return out


def box_slice_strip(
    mean: np.ndarray, *, cols: int = 6, gap: int = 1, background: float = BOX_BG
) -> np.ndarray:
    """Every axial slice of a box's temporal mean, top of the box first, scale 1.

    Slices run left to right, then down, from the highest z to the lowest; each is
    shown x across, y up, in the same window as :func:`box_ortho_tile`.
    """
    lo, hi = box_window(mean)
    nx, ny, nz = mean.shape
    rows = -(-nz // cols)
    out = np.full((rows * ny + (rows - 1) * gap, cols * nx + (cols - 1) * gap), background)
    for k in range(nz):
        r, c = divmod(k, cols)
        y0, x0 = r * (ny + gap), c * (nx + gap)
        out[y0 : y0 + ny, x0 : x0 + nx] = _win(mean[:, :, nz - 1 - k], lo, hi).T[::-1]
    return out


def pack_atlas(
    tiles: list[np.ndarray], cols: int, *, pad: int = 1, background: float = BOX_BG
) -> np.ndarray:
    """Pack equal-sized tiles row-major into one sprite sheet.

    Tile ``i`` starts at row ``(i // cols) * (h + 2 * pad) + pad`` and column
    ``(i % cols) * (w + 2 * pad) + pad``; the padding keeps neighbours from bleeding
    in when the sheet is scaled by a non-integer factor.
    """
    h, w = tiles[0].shape
    rows = -(-len(tiles) // cols)
    sh, sw = h + 2 * pad, w + 2 * pad
    out = np.full((rows * sh, cols * sw), background)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * sh + pad : r * sh + pad + h, c * sw + pad : c * sw + pad + w] = t
    return out
