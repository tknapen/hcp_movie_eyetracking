# 06 — Comments

## Hard rules

- **Every public function in `src/` has a docstring.** Numpydoc style. One-line summary mandatory; Parameters, Returns, Raises, Notes as needed.
- **Module-level docstring on every `src/` module.** One paragraph: what's in it and what depends on it.
- **No comments that restate the code.** `# increment x` next to `x += 1` is noise.
- **Comments explain *why*, not *what*.** The code says what; the comment explains the reason a reader couldn't infer from the code.

*Why:* docstrings are the only documentation that survives the code being moved, copied, or refactored. Everything else rots.

## Docstring template

```python
def fit_naka_rushton(
    contrast: Float[A, "n"],
    response: Float[A, "n"],
    *,
    p0: dict[str, float] | None = None,
) -> FitResult:
    """Fit a Naka-Rushton contrast response function.

    Parameters
    ----------
    contrast : array of shape (n,)
        Stimulus contrast, in fraction (0 to 1).
    response : array of shape (n,)
        Measured response, arbitrary units.
    p0 : dict, optional
        Initial parameter guess. Keys: ``"semi_saturation"``,
        ``"exponent"``, ``"rmax"``. If None, a heuristic guess is used.

    Returns
    -------
    FitResult
        With attributes ``params`` (dict), ``loss`` (float),
        ``success`` (bool), ``diagnostics`` (dict).

    Raises
    ------
    InsufficientDataError
        If fewer than 3 contrast points are provided.
    FitConvergenceError
        If the optimizer fails to converge.

    Notes
    -----
    Uses scipy.optimize.least_squares with the 'trf' algorithm and
    soft_l1 loss for robustness against outliers.

    References
    ----------
    .. [1] Naka, K. I., & Rushton, W. A. H. (1966). S-potentials from
       luminosity units in the retina of fish. J. Physiol., 185, 587-599.
    """
```

The Notes section is the place for *why*: which algorithm, why this parameterization, what edge cases are handled. References go in Notes or References — both numpydoc-standard.

## Inline comments — when they earn their keep

Good inline comments:

```python
# scipy.optimize requires p0 as a flat array; we store it as a dict for clarity
p0_array = np.array([p0["semi_saturation"], p0["exponent"], p0["rmax"]])

# fMRIPrep > 23 changed the confound column names; handle both
fd = confounds["framewise_displacement"] if "framewise_displacement" in confounds \
     else confounds["FramewiseDisplacement"]

# 0.3 mm FD threshold from Power et al. 2014; do not change without re-validating
fd_threshold = 0.3
```

Bad inline comments:

```python
x = x + 1  # increment x
for i in range(n):  # loop over n
result = compute(data)  # compute the result
```

## When to use a comment vs. a name

A common pattern: code needs a comment because a name is bad. Fix the name first.

```python
# BAD — comment compensates for a bad name
x = compute(data)  # this is the percent signal change per voxel

# GOOD — the name removes the need for the comment
psc_per_voxel = compute_psc(data)
```

## TODO and FIXME

Allowed, but with a name and a reason:

```python
# TODO(tomas, 2026-06): switch to scipy.optimize.minimize once
#                       scipy >= 1.15 lands in the lockfile.
# FIXME(tomas, 2026-06): this loses precision for n_voxels > 1e6;
#                        chunk into batches.
```

Naked `# TODO` without an owner and date is forbidden. They never get done.

*Why:* dated, owned TODOs survive code review and show up in audits. Naked ones become permanent furniture.

## Module docstrings

```python
"""Subject-level GLM fitting.

This module contains the design-matrix construction and beta estimation
for first-level analyses. Outputs are written to data/processed/glm/
by the corresponding Snakemake rule (workflow/rules/glm.smk).

Depends on:
- src.<project>.io for loading BIDS data
- src.<project>.confounds for nuisance regressor construction
"""
```

## Gotchas

- Type annotations replace many traditional doc claims about argument types. Don't redundantly write `x : np.ndarray` in the docstring when the signature says `x: Float[A, "n"]`. Document the *meaning*, not the type.
- Sphinx/numpydoc parses certain sections; misspelling "Parameters" as "Params" silently disables the parse. Stick to the canonical section names.
- Markdown in docstrings does not render with the standard tools; use reStructuredText (which numpydoc uses).
- Don't put copyright headers, license blocks, or contributor lists in module docstrings. License goes in `LICENSE`; contributors in `CITATION.cff`.
