"""All plotting (lab-style/05-plotting.md).

Plot functions take already-computed inputs and an optional ``ax``, return the ``Axes``,
and never call ``plt.show``/``savefig``/``close``. Final figures are composed by a script
or pipeline rule that writes to ``results/figures/``.
"""

import html
import itertools
import json
import textwrap
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from jaxtyping import Float
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import ScaledTranslation
from numpy import ndarray as Array

from hcpet.gaze import validate_gaze_frame

# ------------------------------------------------------------------ project style
# One plotting style for the project (lab-style/05-plotting.md). The colours are validated
# steps of the dataviz reference palette, and each has one job in every figure:
INK = "#191919"  # the model under evaluation; text
INK2 = "#666666"  # axis labels, ticks, legends
MUTED = "#9c9c9c"  # other models and references (pretrained, production, raw boxes)
FAINT = "#c2c2c2"  # baselines and identity lines
GRID = "#e7e7e7"
NULL_C = "#00b894"  # the group-median null (categorical slot 3)
ENC = {"AP": "#257de0", "PA": "#f47230"}  # phase-encoding direction (slots 1 and 2)
# ENC and NULL_C pass the CVD and normal-vision separation checks for all pairs
# (validate_palette.py --pairs all), so they can share any plot. Orange and aqua are below
# 3:1 against white, so they always come with a legend or a direct label.
STYLE: dict[str, object] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.5,
    "text.color": INK,
    "axes.edgecolor": FAINT,
    "axes.labelcolor": INK2,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": FAINT,
    "ytick.color": FAINT,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "svg.fonttype": "path",
    "savefig.facecolor": "white",
}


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


def _pts_up(ax: plt.Axes, pts: float) -> "ScaledTranslation":
    """A transform offset ``pts`` points upwards (to stack a legend above the axes)."""
    return ScaledTranslation(0, pts / 72, ax.figure.dpi_scale_trans)


def _wrap(label: str, width: int = 12) -> str:
    """A tick label broken onto lines of at most ``width`` characters (not at hyphens)."""
    return "\n".join(textwrap.wrap(label, width, break_on_hyphens=False)) or label


def _square_lims(v: Float[Array, " n"], step: float = 0.05) -> tuple[float, float]:
    """Shared x/y limits for an equal-axes plot: the data range, padded, rounded to ``step``."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0
    pad = max(float(np.ptp(v)) * 0.05, step / 2)
    return (
        float(np.floor((v.min() - pad) / step) * step),
        float(np.ceil((v.max() + pad) / step) * step),
    )


def plot_paired_scores(
    new: dict[str, float],
    old: dict[str, float],
    *,
    ax: plt.Axes | None = None,
    label_new: str = "new",
    label_old: str = "production",
    title: str = "",
    lims: tuple[float, float] | None = None,
    color: str = INK,
) -> plt.Axes:
    """Per-subject scatter of two models' scores on shared subjects, with the identity line.

    Subjects above the line score higher with the new model; their count and the median
    difference are written in the lower-right corner. ``lims`` sets both axes (default: the
    data range), so panels drawn side by side can share them.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
    keys = sorted(k for k in set(new) & set(old) if np.isfinite(new[k]) and np.isfinite(old[k]))
    x = np.array([old[k] for k in keys], dtype=np.float64)
    y = np.array([new[k] for k in keys], dtype=np.float64)
    lo, hi = lims or _square_lims(np.concatenate([x, y]))
    ax.plot([lo, hi], [lo, hi], color=FAINT, lw=1, zorder=1)
    ax.annotate(
        "equal",
        (hi, hi),
        xytext=(-4, -4),
        textcoords="offset points",
        ha="right",
        va="top",
        rotation=45,
        rotation_mode="anchor",
        fontsize=8,
        color=INK2,
    )
    ax.scatter(x, y, s=24, color=color, edgecolors="white", linewidths=0.6, zorder=3)
    if keys:
        ax.text(
            0.97,
            0.04,
            f"{int((y > x).sum())} of {len(keys)} above the line\n"
            f"median difference {np.median(y - x):+.3f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
            zorder=4,
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{label_old}: r with own gaze")
    ax.set_ylabel(f"{label_new}: r with own gaze")
    ax.set_title(f"{title} (n = {len(keys)})")
    return ax


def plot_score_strips(
    scores: dict[str, Float[Array, " n"]],
    *,
    ax: plt.Axes | None = None,
    ylabel: str = "r vs own gaze",
    title: str = "",
    colors: dict[str, str] | None = None,
    ref: float | None = None,
    ref_label: str = "",
    show_n: bool = False,
) -> plt.Axes:
    """One box-and-strip column per model (dict order), the median written above each.

    ``colors`` maps a model to its point colour; models not in it are drawn in MUTED, so
    passing ``{model: INK}`` singles out the model under evaluation. ``ref`` draws a
    horizontal line in the null's colour, labelled ``ref_label``; ``show_n`` puts each
    column's n under its name.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 + 1.2 * len(scores), 4), constrained_layout=True)
    colors = colors or {}
    rng = np.random.default_rng(0)
    ticks = []
    for i, (name, vals) in enumerate(scores.items()):
        v = np.asarray(vals, dtype=np.float64)
        v = v[np.isfinite(v)]
        ticks.append(_wrap(name) + (f"\nn = {v.size}" if show_n else ""))
        if v.size == 0:
            continue
        col = colors.get(name, MUTED)
        ax.scatter(
            i + rng.uniform(-0.16, 0.16, v.size),
            v,
            s=16,
            color=col,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.4,
            zorder=2,
        )
        ax.boxplot(
            v,
            positions=[i],
            widths=0.46,
            showfliers=False,
            showcaps=False,
            boxprops={"color": INK2, "linewidth": 0.9},
            whiskerprops={"color": INK2, "linewidth": 0.9},
            medianprops={"color": INK, "linewidth": 2.2, "solid_capstyle": "butt"},
            zorder=3,
        )
        ax.annotate(
            f"{np.median(v):.2f}",
            (i, float(v.max())),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
            fontweight="bold" if col == INK else "normal",
        )
    if ref is not None and np.isfinite(ref):
        ax.axhline(ref, color=NULL_C, lw=1.2, zorder=1)
        if ref_label:
            ax.annotate(
                ref_label,
                (1, ref),
                xycoords=("axes fraction", "data"),
                xytext=(4, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.5,
                color=INK2,
                annotation_clip=False,
            )
    ax.set_xticks(range(len(scores)), ticks)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.6, len(scores) - 0.4)
    ax.margins(y=0.08)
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
    for ax, i, name in ((ax_x, 0, "horizontal"), (ax_y, 1, "vertical")):
        ax.plot(t, c(own)[:, i], color=MUTED, lw=1.6, label="own gaze (eye tracker)")
        ax.plot(t, c(median)[:, i], color=NULL_C, lw=1.0, label="training median (the null)")
        ax.plot(t, c(pred)[:, i], color=INK, lw=1.0, label="decoded from the eyes")
        ax.set_ylabel(f"{name} (dva)")
        ax.grid(axis="x", visible=False)
    ax_x.set_title(title, pad=22)
    ax_x.legend(
        loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.1, handlelength=1.8
    )
    ax_y.set_xlabel("time (TR = 1 s)")
    return ax_x, ax_y


def plot_dot_rows(
    values: dict[str, dict[str, float]],
    *,
    styles: dict[str, dict[str, Any]],
    ax: plt.Axes | None = None,
    xlabel: str = "",
    label: str | None = None,
) -> plt.Axes:
    """A dot plot: one row per key of ``values`` (top to bottom), one marker per series.

    ``styles`` maps each series to its scatter keywords (marker, colours, size) and sets the
    legend's order; the value of the series named ``label`` is written above its dot.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 0.8 + 0.45 * len(values)), constrained_layout=True)
    rows = list(values)
    for s, kw in styles.items():  # legend entries, whatever the first row holds
        ax.scatter([], [], label=s, **kw)
    for j, row in enumerate(rows):
        y = len(rows) - 1 - j
        ax.axhline(y, color=GRID, lw=0.8, zorder=0)
        for s, kw in styles.items():
            v = values[row].get(s)
            if v is None or not np.isfinite(v):
                continue
            ax.scatter([v], [y], zorder=3, **kw)
            if s == label:
                ax.annotate(
                    f"{v:.2f}",
                    (v, y),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=INK,
                )
    ax.set_yticks(range(len(rows)), rows[::-1])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(xlabel)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=len(styles),
        borderaxespad=0.3,
        handletextpad=0.3,
        columnspacing=1.4,
    )
    return ax


def plot_identity_scatter(
    groups: dict[str, tuple[Float[Array, " n"], Float[Array, " n"]]],
    *,
    colors: dict[str, str] | None = None,
    ax: plt.Axes | None = None,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    note: str = "",
    lims: tuple[float, float] | None = None,
) -> plt.Axes:
    """y against x on equal axes with the identity line, one colour per group.

    Two or more groups get a legend with each group's n; ``note`` is written in the
    upper-left corner.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    colors = colors or {}
    allv = np.concatenate(
        [np.r_[np.asarray(x, float), np.asarray(y, float)] for x, y in groups.values()]
    )
    lo, hi = lims or _square_lims(allv)
    ax.plot([lo, hi], [lo, hi], color=FAINT, lw=1, zorder=1)
    for name, (x, y) in groups.items():
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(
            x[ok],
            y[ok],
            s=20,
            color=colors.get(name, INK),
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
            label=f"{name} (n = {int(ok.sum())})",
        )
    if note:
        ax.text(0.04, 0.96, note, transform=ax.transAxes, ha="left", va="top", color=INK)
    if len(groups) > 1:  # upper left, under the note: the identity scatter's emptiest corner
        ax.legend(
            loc="upper left", bbox_to_anchor=(0.02, 0.84 if note else 0.98), handletextpad=0.2
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return ax


def plot_step_hists(
    values: dict[str, Float[Array, " n"]],
    *,
    colors: dict[str, str],
    bins: Float[Array, " b"] | int = 40,
    ax: plt.Axes | None = None,
    xlabel: str = "",
    ylabel: str = "runs",
    title: str = "",
    logx: bool = False,
    fmt: str = ".2f",
    dashed: frozenset[str] = frozenset(),
) -> plt.Axes:
    """Overlaid step histograms, one per group, each median marked by a triangle above the
    axes; the legend gives each group's n and median. Groups named in ``dashed`` are drawn
    dashed (a reference group, such as another rig)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
    for name, vals in values.items():
        v = np.asarray(vals, dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        m = float(np.median(v))
        col = colors.get(name, INK)
        ax.hist(
            v,
            bins=bins if isinstance(bins, int) else [float(b) for b in bins],
            histtype="step",
            color=col,
            lw=1.8,
            ls="--" if name in dashed else "-",
            label=f"{name}: n = {v.size}, median {m:{fmt}}",
        )
        ax.plot(
            [m],
            [1.0],
            marker="v",
            ms=8,
            color=col,
            markeredgecolor="white",
            markeredgewidth=0.8,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
            zorder=4,
        )
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0)
    leg.set_bbox_to_anchor((0, 1.0), transform=ax.transAxes + _pts_up(ax, 12))
    ax.set_title(title, pad=14 + 14 * len(values))  # above the legend
    return ax


def plot_contour_overlay(
    base: Float[Array, "h w"],
    contours: dict[str, Float[Array, "h w"]],
    *,
    colors: dict[str, str],
    level: float,
    ax: plt.Axes | None = None,
    title: str = "",
) -> plt.Axes:
    """A grey image with one iso-contour per labelled image drawn on top (e.g. the edges of
    the AP and PA images of one session). Images are scaled to about [0, 1]."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
    ax.imshow(base, cmap="gray", origin="lower", vmin=0, vmax=1)
    for name, img in contours.items():
        ax.contour(
            img, levels=[level], colors=colors.get(name, INK), linewidths=1.0, origin="lower"
        )
    ax.set_title(title)
    ax.set_axis_off()
    return ax


# ------------------------------------------------------------------ inline SVG (HTML pages)
# Line panels drawn as inline SVG for dashboards that switch between light and dark: colours
# are CSS variables (SVG_CSS), and SVG_HOVER_JS adds a crosshair and a tooltip listing every
# series at the step under the pointer (or the last step, on keyboard focus).
SVG_CSS = (
    ":root{--viz-ink:light-dark(#191919,#efefef);--viz-ink2:light-dark(#666666,#9c9c9c);"
    "--viz-muted:light-dark(#9c9c9c,#7d7d7d);--viz-faint:light-dark(#c2c2c2,#474747);"
    "--viz-grid:light-dark(#e7e7e7,#303030);--viz-null:light-dark(#00b894,#00a888);"
    "--viz-ap:light-dark(#257de0,#338ced);--viz-pa:light-dark(#f47230,#e76624);"
    "--viz-surface:light-dark(#ffffff,#191919)}"
    ".vz-fig{position:relative;margin:0}.vz-fig h4{font-size:14px;font-weight:600;margin:0 0 2px;"
    "color:var(--viz-ink)}.vz-fig .vz-sub{font-size:12.5px;color:var(--viz-ink2);margin:0 0 4px}"
    ".vz-fig svg.vz-panel{display:block;width:100%;height:auto;overflow:visible}"
    ".vz-fig svg.vz-panel:focus-visible{outline:2px solid var(--viz-ink);outline-offset:2px}"
    ".vz-legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;color:var(--viz-ink);"
    "margin:4px 0 10px}.vz-legend span{display:inline-flex;align-items:center;gap:6px}"
    ".vz-tip{position:absolute;pointer-events:none;background:var(--viz-surface);"
    "border:1px solid var(--viz-faint);box-shadow:0 2px 8px rgba(0,0,0,.12);padding:6px 9px;"
    "font-size:12.5px;line-height:1.45;color:var(--viz-ink);opacity:0;white-space:nowrap;z-index:5}"
    ".vz-tip b{font-variant-numeric:tabular-nums}.vz-tip .k{color:var(--viz-ink2)}"
    ".vz-fig details{font-size:12.5px;margin:4px 0 0}.vz-fig summary{cursor:pointer;"
    "color:var(--viz-ink2)}.vz-fig table{border-collapse:collapse;margin:4px 0;"
    "font-variant-numeric:tabular-nums}.vz-fig td,.vz-fig th{padding:2px 8px;text-align:right;"
    "border-bottom:1px solid var(--viz-grid)}.vz-fig th{color:var(--viz-ink2);font-weight:500}"
    "@media (prefers-reduced-motion:no-preference){.vz-tip{transition:opacity .1s}}"
    ".vz-scroll{overflow-x:auto;overflow-y:hidden}@media (max-width:600px){.vz-scroll "
    "svg.vz-panel{min-width:430px}}"
    ".vz-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));"
    "gap:10px 32px;margin:0 0 22px}.vz-four{grid-template-columns:repeat(auto-fit,"
    "minmax(min(100%,260px),1fr))}.vz-legends{display:flex;flex-wrap:wrap;gap:0 40px;"
    "margin:6px 0 12px}.vz-legends b{display:block;font-size:12.5px;font-weight:600;"
    "color:var(--viz-ink2);margin:0}"
)


def _line_key(color: str, width: float = 2, dash: bool = False, opacity: float = 1) -> str:
    d = ' stroke-dasharray="5 3"' if dash else ""
    return (
        f'<svg width="24" height="10" aria-hidden="true"><line x1="1" x2="23" y1="5" y2="5" '
        f'stroke="{color}" stroke-width="{width}" stroke-opacity="{opacity}" '
        f'stroke-linecap="round"{d}/></svg>'
    )


def html_legend(items: list[dict[str, Any]]) -> str:
    """A legend row for SVG line panels: each item's label after a line key drawn like the
    series (color, width, dash, opacity)."""
    spans = "".join(
        f"<span>{_line_key(str(i['color']), float(i.get('width', 2)), bool(i.get('dash')), float(i.get('opacity', 1)))}"
        f"{html.escape(str(i['label']))}</span>"
        for i in items
    )
    return f'<div class="vz-legend">{spans}</div>'


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo
    step = 10 ** np.floor(np.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    return [float(t) for t in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)]


def _dodge(
    labels: list[tuple[float, str]], *, gap: float, lo: float, hi: float
) -> list[tuple[float, str]]:
    """Move labels (y, text) apart vertically so neighbours are at least ``gap`` apart and
    all lie within [lo, hi]; a label with room to spare stays where it is."""
    if not labels:
        return []
    items = sorted(labels)
    ys = [y for y, _ in items]
    for _ in range(50):  # push overlapping neighbours apart, symmetrically
        moved = False
        for i in range(1, len(ys)):
            d = ys[i] - ys[i - 1]
            if d < gap - 1e-6:
                ys[i - 1] -= (gap - d) / 2
                ys[i] += (gap - d) / 2
                moved = True
        if not moved:
            break
    ys[0] = max(ys[0], lo)  # then into bounds, moving only the labels in the way
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    ys[-1] = min(ys[-1], hi)
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = min(ys[i], ys[i + 1] - gap)
    return [(y, t) for y, (_, t) in zip(ys, items, strict=True)]


def _clear_spot(
    paths: list[list[tuple[float, float]]], *, width: float, y_line: float, x0: float, x1: float
) -> tuple[float, float]:
    """Where to write a reference line's label (text x, baseline y, in pixels): left,
    middle or right, just above or below the line, whichever keeps the label furthest
    from the drawn series."""
    best, best_gap = (x0 + 4, y_line - 5), -1.0
    for frac in (0.0, 0.5, 1.0):
        xa = x0 + 4 + frac * (x1 - x0 - 8 - width)
        for ty in (y_line - 5, y_line + 14):  # baseline above, or below, the line
            yc = ty - 4  # the label's vertical centre
            gap = 1e9
            for pts in paths:
                for (ax_, ay), (bx, by) in itertools.pairwise(pts):
                    lo_x, hi_x = max(xa, min(ax_, bx)), min(xa + width, max(ax_, bx))
                    if lo_x > hi_x:
                        continue
                    for xq in (lo_x, (lo_x + hi_x) / 2, hi_x):  # the segment over the label
                        t = 0.0 if bx == ax_ else (xq - ax_) / (bx - ax_)
                        gap = min(gap, abs(ay + t * (by - ay) - yc))
            if gap > best_gap + 2:  # prefer the earlier spot unless clearly better
                best, best_gap = (xa, ty), gap
    return best


def svg_line_panel(
    series: list[dict[str, Any]],
    *,
    x_max: float,
    y_range: tuple[float, float],
    ylabel: str,
    xlabel: str = "training step",
    hlines: list[tuple[float, str, str]] | None = None,
    vlines: list[tuple[float, str, str]] | None = None,
    xticks: list[tuple[float, str]] | None = None,
    aria: str = "",
    w: int = 460,
    h: int = 230,
) -> str:
    """One line panel as inline SVG (colours from SVG_CSS; hover from SVG_HOVER_JS).

    Each series: ``x``, ``y``, ``color`` (a CSS colour), and optionally ``width``, ``dash``,
    ``opacity``, ``label`` (the tooltip name; unlabelled series are drawn, not listed) and
    ``end`` (a short direct label in the right margin at the line's last value; labels
    that would overlap are nudged apart). ``hlines``: (value, label, colour) reference
    lines across the panel, labelled at the left on a halo. ``vlines``: (x, label, colour)
    reference lines down the panel, labelled at the top; labels that would overlap go a row
    lower. ``xticks``: (x, label) pairs that replace the default "<n>k" step ticks.
    """
    longest = max((len(str(s["end"])) for s in series if s.get("end")), default=0)
    x0, x1, y0, y1 = 50, w - max(16, round(12 + 6.4 * longest)), 10, h - 34  # room for end labels
    lo, hi = y_range

    def X(v: float) -> float:
        return x0 + v / x_max * (x1 - x0)

    def Y(v: float) -> float:
        return y1 - (v - lo) / (hi - lo) * (y1 - y0)

    out = [
        f'<svg class="vz-panel" viewBox="0 0 {w} {h}" role="img" tabindex="0" '
        f'aria-label="{html.escape(aria)}" font-family="system-ui,-apple-system,Segoe UI,sans-serif" '
        f'font-size="11" data-geom="{x0},{x1},{y0},{y1},{x_max},{lo},{hi}" '
    ]
    data = [
        {
            "label": s["label"],
            "color": s["color"],
            "dash": bool(s.get("dash")),
            "x": [round(float(a), 1) for a in s["x"]],
            "y": [None if not np.isfinite(b) else round(float(b), 4) for b in s["y"]],
        }
        for s in series
        if s.get("label")
    ]
    out.append(f'data-series="{html.escape(json.dumps(data))}">')
    out.extend(
        f'<line x1="{x0}" x2="{x1}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--viz-grid)"/>'
        f'<text x="{x0 - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" fill="var(--viz-ink2)">{t:g}</text>'
        for t in _ticks(lo, hi, 4)
    )
    ticks = xticks if xticks is not None else [(t, f"{t / 1000:g}k") for t in _ticks(0, x_max, 4)]
    out.extend(
        f'<text x="{X(t):.1f}" y="{y1 + 16}" text-anchor="middle" fill="var(--viz-ink2)">{html.escape(lab)}</text>'
        for t, lab in ticks
    )
    out.append(
        f'<line x1="{x0}" x2="{x1}" y1="{y1}" y2="{y1}" stroke="var(--viz-faint)"/>'
        f'<text x="{(x0 + x1) / 2:.1f}" y="{h - 4}" text-anchor="middle" fill="var(--viz-ink2)">{html.escape(xlabel)}</text>'
        f'<text transform="translate(12 {(y0 + y1) / 2:.1f}) rotate(-90)" text-anchor="middle" '
        f'fill="var(--viz-ink2)">{html.escape(ylabel)}</text>'
    )
    out.extend(
        f'<line x1="{x0}" x2="{x1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{col}" stroke-width="1.2"/>'
        for v, _, col in hlines or []
    )
    vl = sorted(vlines or [], key=lambda t: t[0])
    out.extend(
        f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{y0}" y2="{y1}" stroke="{col}" stroke-width="1.2"/>'
        for v, _, col in vl
    )
    ends: list[tuple[float, str]] = []
    paths: list[list[tuple[float, float]]] = []
    for s in series:
        pts = [
            (X(float(a)), Y(float(b)))
            for a, b in zip(s["x"], s["y"], strict=True)
            if np.isfinite(b)
        ]
        if len(pts) < 2:
            continue
        paths.append(pts)
        d = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
        dash = ' stroke-dasharray="5 3"' if s.get("dash") else ""
        out.append(
            f'<polyline points="{d}" fill="none" stroke="{s["color"]}" stroke-width="{s.get("width", 2)}" '
            f'stroke-opacity="{s.get("opacity", 1)}" stroke-linejoin="round" stroke-linecap="round"{dash}/>'
        )
        if s.get("end"):
            ends.append((pts[-1][1], str(s["end"])))
    out.extend(
        f'<text x="{x1 + 6}" y="{yy + 4:.1f}" fill="var(--viz-ink)">{html.escape(lab)}</text>'
        for yy, lab in _dodge(ends, gap=12, lo=y0, hi=h - 6)
    )
    for v, lab, _ in hlines or []:  # each label where it is furthest from every line
        tx, ty = _clear_spot(paths, width=6.2 * len(lab), y_line=Y(v), x0=x0, x1=x1)
        out.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" fill="var(--viz-ink2)" paint-order="stroke" '
            f'stroke="var(--viz-surface)" stroke-width="3" stroke-linejoin="round">'
            f"{html.escape(lab)}</text>"
        )
    rows: list[list[tuple[float, float]]] = []  # label extents (left, right) per row
    for v, lab, _ in vl:
        wid = 6.2 * len(lab)
        tx = X(v) + 3 if X(v) + 3 + wid <= x1 else X(v) - 3 - wid
        row = next(
            (i for i, r in enumerate(rows) if all(tx > b + 4 or tx + wid < a - 4 for a, b in r)),
            len(rows),
        )
        if row == len(rows):
            rows.append([])
        rows[row].append((tx, tx + wid))
        out.append(
            f'<text x="{tx:.1f}" y="{y0 + 10 + 12 * row:.1f}" fill="var(--viz-ink2)" paint-order="stroke" '
            f'stroke="var(--viz-surface)" stroke-width="3" stroke-linejoin="round">'
            f"{html.escape(lab)}</text>"
        )
    out.append(
        f'<line class="vz-x" x1="0" x2="0" y1="{y0}" y2="{y1}" stroke="var(--viz-ink2)" opacity="0"/>'
        "</svg>"
    )
    return "".join(out)


SVG_HOVER_JS = """
(()=>{const f=v=>v==null?'\\u2013':v.toFixed(3);
for(const svg of document.querySelectorAll('svg.vz-panel')){
  const fig=svg.closest('.vz-fig');if(!fig)continue;
  let tip=fig.querySelector('.vz-tip');if(!tip){tip=document.createElement('div');tip.className='vz-tip';fig.appendChild(tip)}
  const [x0,x1,y0,y1,xm]=svg.dataset.geom.split(',').map(Number),S=JSON.parse(svg.dataset.series),xh=svg.querySelector('.vz-x');
  const xs=[...new Set(S.flatMap(s=>s.x))].sort((a,b)=>a-b);if(!xs.length)continue;
  function show(step,px,py){
    tip.replaceChildren();const h=document.createElement('div');h.className='k';h.textContent='step '+step.toLocaleString();tip.appendChild(h);
    for(const s of S){let i=-1,d=1e18;s.x.forEach((v,j)=>{const e=Math.abs(v-step);if(e<d&&s.y[j]!=null){d=e;i=j}});
      if(i<0||d>(xs[xs.length-1]-xs[0])/8)continue;
      const r=document.createElement('div'),k=document.createElementNS('http://www.w3.org/2000/svg','svg');k.setAttribute('width','18');k.setAttribute('height','8');
      const l=document.createElementNS('http://www.w3.org/2000/svg','line');for(const [a,b] of [['x1',1],['x2',17],['y1',4],['y2',4],['stroke',s.color],['stroke-width',2.5]])l.setAttribute(a,b);if(s.dash)l.setAttribute('stroke-dasharray','4 2.5');k.appendChild(l);
      const b=document.createElement('b');b.textContent=f(s.y[i]);const t=document.createElement('span');t.className='k';t.textContent=' '+s.label;
      r.append(k,' ',b,t);tip.appendChild(r)}
    const X=x0+step/xm*(x1-x0);xh.setAttribute('x1',X);xh.setAttribute('x2',X);xh.setAttribute('opacity',.5);
    tip.style.opacity=1;const W=fig.clientWidth,tw=tip.offsetWidth;tip.style.left=Math.max(0,Math.min(W-tw,px+14))+'px';tip.style.top=Math.max(0,py-10)+'px'}
  function hide(){tip.style.opacity=0;xh.setAttribute('opacity',0)}
  svg.addEventListener('pointermove',e=>{const r=svg.getBoundingClientRect(),fr=fig.getBoundingClientRect(),sc=r.width/svg.viewBox.baseVal.width;
    const vx=(e.clientX-r.left)/sc,step=(vx-x0)/(x1-x0)*xm;let best=xs[0];for(const v of xs)if(Math.abs(v-step)<Math.abs(best-step))best=v;
    show(best,e.clientX-fr.left,e.clientY-fr.top)});
  svg.addEventListener('pointerleave',hide);svg.addEventListener('blur',hide);
  svg.addEventListener('focus',()=>{const r=svg.getBoundingClientRect(),fr=fig.getBoundingClientRect();show(xs[xs.length-1],r.right-fr.left-160,r.top-fr.top+10)});
}})();
"""
