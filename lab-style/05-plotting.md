# 05 — Plotting

Figures matter. They are the lab's primary output. The conventions here are deliberately strict because figures are also the place where ad-hoc, untested, slowly-decaying code accumulates fastest.

## Hard rules

- **All plotting functions live in `src/<project>/viz.py`** (or a `viz/` subpackage for larger projects). Never in notebooks, never in `scripts/`.
- **Plot functions return the `Figure` (or `Axes`).** They never call `plt.show()`, `plt.savefig()`, or `plt.close()`.
- **Plot functions accept an optional `ax` argument** to allow composition. If `ax` is `None`, create a new Figure.

  ```python
  def plot_crf(
      result: FitResult,
      *,
      ax: plt.Axes | None = None,
  ) -> plt.Axes:
      if ax is None:
          _, ax = plt.subplots(figsize=(4, 3))
      ax.plot(result.x, result.y, "o")
      ax.plot(result.x, result.predicted, "-")
      ax.set_xlabel("Contrast")
      ax.set_ylabel("Response")
      return ax
  ```

- **Plot functions take already-computed inputs.** No data loading, no model fitting, no statistics inside a `plot_*` function. If you need a derived value, compute it outside and pass it in.

- **Final figures are produced by a script or pipeline rule, not interactively in a notebook.** The script imports from `viz.py`, composes panels, and writes to `results/figures/`. Notebooks are for development of the plotting code; reproducing a figure must not require running a notebook.

*Why:* this five-rule discipline turns "the figure 3 code" from a one-off mess into a testable, composable function. The figure becomes regenerable from `just figure-3`, and the function is reusable for other figures, presentations, and the next paper.

## Soft rules

- **One plotting style per project.** Define it once in `src/<project>/viz.py` as a function or `matplotlib.rcParams` dict. Do not set rcParams inside individual plot functions; do not use `seaborn.set_theme` ad hoc.
- **Use the colormap conventions of the field.** `cividis` or `viridis` for sequential, `RdBu_r` or `coolwarm` for diverging. Never `jet` (perceptually nonuniform and red-green colorblind-hostile).
- **Label axes with units.** "Contrast (%)" not "Contrast"; "Response (PSC)" not "Response".
- **Prefer subplots over multiple figures.** A panel of 4 axes is one Figure; in journal layouts this is what you want anyway.
- **Annotate, don't legend, when possible.** Direct labels next to lines beat a legend that the reader has to look up.

## Figure functions, panel functions, page functions

A three-layer split that scales:

1. **Plot function** — draws one thing on one Axes. Returns the Axes. Lives in `src/<project>/viz.py`.
2. **Panel function** — composes a few related plots into a multi-panel Figure. Returns the Figure. Lives in `src/<project>/viz.py` or `src/<project>/figures.py`.
3. **Page function** — produces a publication-ready Figure for a paper. Lives in `scripts/figure_<N>.py` (PEP 723) or `notebooks/figures/figure_<N>.py`. Takes no arguments; loads the data, calls the panel function, saves to `results/figures/`.

*Why:* each layer is independently testable and reusable. The plot function shows up in a talk; the panel function in a poster; the page function in the paper.

## Saving

- **Vector format for paper figures**: PDF or SVG. Never PNG for line art.
- **300 DPI minimum for any raster**.
- **`bbox_inches="tight"` and explicit `dpi`** on every `savefig` call.
- **Filename matches the figure number in the paper**: `figure_3a.pdf`, not `bold_response_v7_final_FINAL.pdf`.

## Statistical visualization

- **No bar plots of means without showing the distribution.** Strip + box, swarm + box, or violin. Bar-of-means hides the data.
- **Confidence intervals shown by default**, not standard errors. Document the kind in the caption.
- **Sample sizes annotated on the figure**, in the legend or as `n = 32` next to the relevant axis.

## Gotchas

- `plt.style.use` is global state; setting it in a plot function silently affects every subsequent figure in the session. Set once, at module load, or use a context manager: `with plt.style.context("project_style"): ...`.
- `tight_layout()` does the right thing 80% of the time; `constrained_layout=True` on `subplots` is more robust and the modern default.
- Matplotlib's default font is OK for screens, ugly in print. Pick a font (`"Source Sans Pro"`, `"Helvetica"`, `"Computer Modern"`) and configure once.
- `seaborn` is fine for quick exploratory plotting; for final figures, write matplotlib directly. Seaborn's helpfulness becomes opacity when you need to tweak.
