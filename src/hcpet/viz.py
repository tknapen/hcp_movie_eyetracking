"""All plotting (lab-style/05-plotting.md).

Plot functions take already-computed inputs and an optional ``ax``, return the ``Axes``,
and never call ``plt.show``/``savefig``/``close``. Final figures are composed by a script
or pipeline rule that writes to ``results/figures/``.
"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from jaxtyping import Float
from numpy import ndarray as Array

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


# --- group-median gaze reference (docs/stageB_groupmedian.md) ---------------------


def plot_median_path(
    median: np.ndarray,
    mad: np.ndarray,
    n_contrib: np.ndarray,
    cbar: np.ndarray,
    *,
    axes: tuple[plt.Axes, plt.Axes] | np.ndarray | None = None,
    title: str = "",
) -> tuple[plt.Axes, plt.Axes]:
    """Group-median gaze path (x on top, y below) with its MAD band, C̄ and support.

    Parameters
    ----------
    median, mad : array (n_TR, 2)
        Centred median path and per-axis MAD (dva).
    n_contrib : array (n_TR,)
        Subjects contributing at each TR (drawn on a twin axis of the y panel).
    cbar : array (n_TR, 2)
        Offline normative path, centred here on its own median for comparison.
    axes : pair of Axes, optional
        Two stacked axes; created if ``None``.
    title : str
        Panel title.

    Returns
    -------
    (Axes, Axes)
    """
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, constrained_layout=True)
    ax_x, ax_y = axes[0], axes[1]
    t = np.arange(median.shape[0])
    cb = cbar - np.nanmedian(cbar, axis=0)
    for ax, a, name in ((ax_x, 0, "x"), (ax_y, 1, "y")):
        ax.fill_between(
            t, median[:, a] - mad[:, a], median[:, a] + mad[:, a], color="C0", alpha=0.2, lw=0
        )
        ax.plot(t, median[:, a], color="C0", lw=0.8, label="HCP group median")
        ax.plot(t, cb[:, a], color="C1", lw=0.8, alpha=0.8, label="offline C̄")
        ax.set_ylabel(f"Gaze {name} (dva)")
    twin = ax_y.twinx()
    twin.plot(t, n_contrib, color="0.5", lw=0.6)
    twin.set_ylabel("Subjects (n)", color="0.5")
    ax_x.set_title(title)
    ax_x.legend(loc="upper right", frameon=False)
    ax_y.set_xlabel("TR (s)")
    return ax_x, ax_y


def plot_removal_breakdown(
    per_movie: dict[str, dict[str, float]], *, ax: plt.Axes | None = None
) -> plt.Axes:
    """Stacked bars: mean fraction of TR samples removed per reason, one bar per movie.

    ``per_movie[movie][reason]`` is a fraction in [0, 1]; reasons overlap, so the stack
    can exceed the removed total and is a breakdown, not a sum.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    movies = list(per_movie)
    reasons = list(next(iter(per_movie.values()))) if movies else []
    bottom = np.zeros(len(movies))
    for i, r in enumerate(reasons):
        v = np.array([per_movie[m][r] for m in movies])
        ax.bar(movies, v, bottom=bottom, color=f"C{i}", label=r.removesuffix("_fraction"))
        bottom += v
    ax.set_ylabel("Fraction of samples")
    ax.legend(loc="upper right", frameon=False, fontsize="small")
    return ax


def plot_run_validity(
    frac_good: np.ndarray,
    frac_other: np.ndarray,
    *,
    threshold: float | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Histogram of each run's fraction of valid TRs: GOOD-tier runs vs every other run.

    ``threshold`` (the contributor floor) is drawn as a dashed line.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    bins = np.linspace(0.0, 1.0, 21).tolist()  # matplotlib's stubs want a Sequence
    ax.hist(frac_other, bins=bins, color="0.6", alpha=0.7, label=f"other (n = {len(frac_other)})")
    ax.hist(frac_good, bins=bins, color="C0", alpha=0.7, label=f"GOOD (n = {len(frac_good)})")
    if threshold is not None:
        ax.axvline(threshold, color="C3", lw=1, ls="--")
    ax.set_xlabel("Valid TRs after the conservative clean (fraction)")
    ax.set_ylabel("Runs (n)")
    ax.legend(loc="upper left", frameon=False)
    return ax


def plot_loo_scores(
    scores: dict[str, float],
    *,
    threshold: float,
    ax: plt.Axes | None = None,
    title: str = "",
) -> plt.Axes:
    """Each contributor run's r with the median of all other contributors, sorted.

    Runs below ``threshold`` are drawn in red and labelled with their key, so an
    outlier that drags the median is easy to find.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    items = sorted((v, k) for k, v in scores.items() if np.isfinite(v))
    vals = np.array([v for v, _ in items], dtype=np.float64)
    x = np.arange(vals.size)
    low = vals < threshold
    ax.scatter(x[~low], vals[~low], s=10, color="C0")
    ax.scatter(x[low], vals[low], s=14, color="C3")
    for i in np.flatnonzero(low):
        ax.annotate(
            items[i][1], (x[i], vals[i]), fontsize=6, xytext=(2, 2), textcoords="offset points"
        )
    ax.axhline(threshold, color="C3", lw=0.8, ls="--")
    ax.set_xlabel("Contributor runs, sorted")
    ax.set_ylabel("r with leave-one-out median")
    ax.set_title(title)
    return ax


def plot_sweep_param(
    values: list,
    per_movie: dict[str, np.ndarray],
    *,
    baseline: object,
    ylabel: str,
    title: str = "",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """One sweep metric against the values of one parameter, a line per movie.

    ``values`` are drawn as evenly spaced categories (they may be strings); the
    ``baseline`` value (configs/qa.yaml) is marked with a dashed vertical line.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
    x = np.arange(len(values))
    for i, (movie, v) in enumerate(per_movie.items()):
        ax.plot(x, np.asarray(v, dtype=np.float64), marker="o", ms=3, color=f"C{i}", label=movie)
    if baseline in values:
        ax.axvline(values.index(baseline), color="0.5", lw=0.8, ls="--")
    ax.set_xticks(x, [str(v) for v in values])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", frameon=False, fontsize="x-small")
    return ax


def plot_flicker_timeline(
    mean_flicker: np.ndarray,
    sem_flicker: np.ndarray,
    *,
    title: str = "",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Across-run mean fraction of flicker-flagged samples at every TR (± SEM band)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 2.5), constrained_layout=True)
    t = np.arange(mean_flicker.size)
    ax.fill_between(
        t, mean_flicker - sem_flicker, mean_flicker + sem_flicker, color="C4", alpha=0.25, lw=0
    )
    ax.plot(t, mean_flicker, color="C4", lw=0.8)
    ax.set_xlabel("TR (s)")
    ax.set_ylabel("Flicker fraction")
    ax.set_title(title)
    return ax


def plot_deviation_by_flicker(
    bin_centres: np.ndarray,
    per_movie: dict[str, np.ndarray],
    *,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Median distance of a run's TR from the others' median, by the TR's flicker fraction.

    A rising line means flicker at a timepoint predicts a worse gaze estimate there.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
    for i, (movie, v) in enumerate(per_movie.items()):
        ax.plot(bin_centres, v, marker="o", ms=3, color=f"C{i}", label=movie)
    ax.set_xlabel("Flicker fraction of the TR")
    ax.set_ylabel("|run - others' median| (dva)")
    ax.legend(loc="upper left", frameon=False, fontsize="small")
    return ax


def plot_paired_scores(
    new: dict[str, float],
    old: dict[str, float],
    *,
    ax: plt.Axes | None = None,
    label_new: str = "new",
    label_old: str = "production",
    title: str = "",
) -> plt.Axes:
    """Per-subject scatter of two models' scores on shared subjects, with the identity line."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
    keys = sorted(k for k in set(new) & set(old) if np.isfinite(new[k]) and np.isfinite(old[k]))
    x = np.array([old[k] for k in keys], dtype=np.float64)
    y = np.array([new[k] for k in keys], dtype=np.float64)
    ax.plot([-1, 1], [-1, 1], color="0.6", lw=0.6)
    ax.scatter(x, y, s=14, color="C0")
    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(-0.2, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{label_old}: r vs own gaze")
    ax.set_ylabel(f"{label_new}: r vs own gaze")
    ax.set_title(f"{title} (n = {len(keys)})")
    return ax


def plot_score_strips(
    scores: dict[str, Float[Array, " n"]],
    *,
    ax: plt.Axes | None = None,
    ylabel: str = "r vs own gaze",
    title: str = "",
) -> plt.Axes:
    """One box-and-strip column per model (dict order), the median written above each."""
    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 + 1.2 * len(scores), 4), constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(scores.values()):
        v = np.asarray(vals, dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False)
        ax.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=8, alpha=0.6, color=f"C{i}")
        ax.annotate(
            f"{np.median(v):.2f}",
            (i, float(v.max())),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(range(len(scores)), list(scores), rotation=20)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return ax


def plot_decoded_path(
    own: Float[Array, "n 2"],
    pred: Float[Array, "n 2"],
    median: Float[Array, "n 2"],
    *,
    axes: tuple[plt.Axes, plt.Axes] | None = None,
    title: str = "",
) -> tuple[plt.Axes, plt.Axes]:
    """x and y over TRs: the subject's own gaze, the decoded path and the training median.

    Each series is centred on its own median, as the scores are.
    """
    if axes is None:
        _, (ax_x, ax_y) = plt.subplots(2, 1, figsize=(10, 4), sharex=True, constrained_layout=True)
    else:
        ax_x, ax_y = axes

    def c(a: Float[Array, "n 2"]) -> Float[Array, "n 2"]:
        a = np.asarray(a, dtype=np.float64)
        ok = np.all(np.isfinite(a), axis=1)
        return a - (np.median(a[ok], axis=0) if ok.any() else 0.0)

    t = np.arange(len(own))
    for ax, i, name in ((ax_x, 0, "x"), (ax_y, 1, "y")):
        ax.plot(t, c(median)[:, i], color="0.6", lw=0.8, label="training median")
        ax.plot(t, c(own)[:, i], color="C0", lw=0.8, label="own gaze")
        ax.plot(t, c(pred)[:, i], color="C3", lw=0.8, label="decoded")
        ax.set_ylabel(f"{name} (dva)")
    ax_x.set_title(title)
    ax_x.legend(loc="upper right", frameon=False, ncol=3, fontsize=8)
    ax_y.set_xlabel("TR")
    return ax_x, ax_y
