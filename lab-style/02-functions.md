# 02 — Functions

## Hard rules

- **Public functions in `src/` have type annotations on their signature.** Arrays use `jaxtyping` shape annotations (`lab-conventions/03-code-quality.md`), not bare `np.ndarray`.
- **One thing per function.** If you find yourself writing "and" or "then" in the docstring summary, it's two functions.
- **No mutable default arguments.** `def f(x, history=[])` is the classic Python footgun. Use `None` and assign inside.
- **No side effects in functions named like queries.** A function called `compute_betas`, `load_subject`, or `score` does not write files, mutate globals, or print. Functions that *do* those things are named imperatively: `write_report`, `save_figure`, `log_progress`.

*Why:* the signature is the contract. Annotations + a clear name + the absence-or-presence of side effects let a reader know what a function does without reading the body.

## Function shape — soft rules

- **A function fits on a screen.** ~50 lines max. Larger means it's doing too much; extract.
- **At most 5 positional arguments.** Beyond that, the call site becomes unreadable. Switch to keyword-only (`def f(a, b, *, c, d, e, f, g):`) or accept a config object.
- **Keyword-only arguments for booleans.** `process(x, normalize=True)` is fine; `process(x, True)` is a code smell.
- **Return one type.** A function that sometimes returns a `DataFrame` and sometimes returns `None` becomes a debugging nightmare. Raise instead of returning `None` from a function that should always succeed; return `Optional[T]` only when "not found" is a genuine, expected result.

## Signature patterns specific to scientific code

### Pure model functions

Statistical and computational models are *pure functions* of (data, parameters) → response. No file IO, no state, no plotting.

```python
@jaxtyped(typechecker=beartype)
def divisive_normalization(
    contrast: Float[A, "n"],
    *,
    semi_saturation: float,
    exponent: float,
    rmax: float = 1.0,
) -> Float[A, "n"]:
    """Naka-Rushton contrast response."""
    return rmax * contrast**exponent / (semi_saturation**exponent + contrast**exponent)
```

*Why:* a pure model function is independently testable (parameter recovery, gradient checks), composable with optimizers, and reusable across notebooks. A function that loads data and fits and plots is none of those.

### Fitting wrappers around pure models

Fitting code is *separate* from the model. It accepts the model as a callable, data, and an initial guess; returns a `FitResult` object (a dataclass or pydantic model) with `params`, `loss`, `success`, `diagnostics`.

```python
def fit(
    model: Callable[..., Float[A, "n"]],
    *,
    x: Float[A, "n"],
    y: Float[A, "n"],
    p0: dict[str, float],
    bounds: dict[str, tuple[float, float]] | None = None,
) -> FitResult:
    ...
```

### IO functions

Loaders return raw data, no preprocessing. Preprocessing functions take raw data and return processed data. Composing them is the caller's job.

```python
def load_subject(subject_id: str, *, root: Path) -> SubjectData: ...
def preprocess(data: SubjectData, *, smoothing_fwhm: float = 0) -> SubjectData: ...
```

### Plotting functions

Plotting functions accept already-computed inputs and an optional `ax`; they return a `Figure` or `Axes`; they do not call `plt.show()` and do not save files. See `05-plotting.md`.

## Gotchas

- `def f(*, **kwargs)` (keyword-only `**kwargs`) is fine but lazy. Spell out the keywords; the type checker will help.
- `@functools.cache` on a method without `__hash__` silently fails. Decorate module-level functions, not methods, unless you know what you're doing.
- Don't return tuples of unrelated things (`return betas, r_squared, n_voxels`). Return a dataclass; the type checker and the call site both benefit.
- Recursive functions in scientific code are almost always a worse expression of an iteration. Use a loop unless the recursion is genuine (tree traversal, etc.).
