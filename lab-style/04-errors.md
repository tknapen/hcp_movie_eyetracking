# 04 — Errors

## Hard rules

- **No bare `except:`.** Catches `KeyboardInterrupt`, `SystemExit`, everything. Always specify the exception class.
- **No `except Exception:` without re-raising or logging the traceback.** Silent swallowing of exceptions is the single most common source of "the pipeline ran but the result is wrong".
- **Raise on invalid input, don't return `None`.** A function asked to fit a model to two data points should raise `ValueError("need ≥ 3 points to fit, got 2")`, not return `None` and let the caller crash on `result.params`.
- **Validate at the boundary, trust internally.** Functions in `src/` that are entry points (called from notebooks, pipelines, CLIs) validate their inputs. Internal helpers do not.
- **Use specific exception classes.** `ValueError` for bad values, `TypeError` for wrong types, `FileNotFoundError` for missing files, project-specific `<Project>Error` subclasses for domain errors.

*Why:* exceptions are the lab's distributed bug-detection system. A `ValueError` with a clear message at the entry point catches a wrong call site instantly; the same input slipping into a downstream function fails three layers deep with a baffling message.

## Domain exceptions

Each project defines a small exception hierarchy in `src/<project>/errors.py`:

```python
class VisneuroError(Exception):
    """Base for all project exceptions."""

class BIDSValidationError(VisneuroError):
    """Raised when a BIDS dataset fails validation."""

class FitConvergenceError(VisneuroError):
    """Raised when a model fit doesn't converge within tolerance."""

class InsufficientDataError(VisneuroError):
    """Raised when there's not enough data to compute a result."""
```

*Why:* domain exceptions let callers catch *what went wrong* without catching everything. `except FitConvergenceError: retry_with_other_init()` is meaningful; `except Exception:` is panic.

## Validation patterns

- **Use `pydantic` for structured config and data crossing process boundaries.** Files, CLI args, API requests, etc. `pydantic-settings` for env vars.
- **For function arguments, validate inline with clear messages.**

  ```python
  def fit(x: Float[A, "n"], y: Float[A, "n"], *, n_iter: int = 100) -> FitResult:
      if x.shape != y.shape:
          raise ValueError(f"x and y must have same shape, got {x.shape} vs {y.shape}")
      if n_iter < 1:
          raise ValueError(f"n_iter must be ≥ 1, got {n_iter}")
      ...
  ```

  Include the bad value in the message. "x and y must have same shape" alone doesn't help.

- **Don't validate with `assert` outside tests.** `assert` is stripped by `python -O`. Use `if` + `raise`.

## Logging

- **Use `structlog`** for library code; **`loguru`** is fine for quick scripts. Avoid raw `logging` for new code.
- **Log structured, not formatted.** `log.info("subject_loaded", subject_id=sub, n_runs=n_runs)`, not `log.info(f"Loaded {sub} with {n_runs} runs")`. Structured logs are queryable; f-strings are not.
- **Never use `print` in library code.** Use `log.info`. `print` in `src/` is a CI failure.
- **`log.debug` is fine and free.** Don't pre-emptively delete debug logs after a bug is fixed; future-you will want them again.
- **Configure logging once, at the entry point.** Library code calls `log.info`; the script or CLI that invokes the library calls `structlog.configure`.

## Warnings vs errors vs logs

| Severity | Mechanism | When |
|---|---|---|
| Recoverable, unusual | `warnings.warn(msg, category=UserWarning)` | "smoothing FWHM is suspiciously large but I'll proceed" |
| Recoverable, expected | `log.info(...)` | "loaded 32 subjects" |
| Unrecoverable, user error | `raise ValueError(...)` | "TR must be positive" |
| Unrecoverable, internal | `raise RuntimeError(...)` | "fit converged to NaN — this shouldn't happen" |

`warnings.warn` is for "I'm continuing but you might want to know"; raise for "I'm not continuing".

## Gotchas

- Logging an exception: use `log.exception("fit_failed", subject=sub)` inside an `except` block — it captures the traceback. `log.error("fit_failed")` does not.
- Pydantic validation errors are great messages by default. Don't wrap them in your own `ValueError` and lose the detail.
- Filtering warnings in tests is fine (`filterwarnings = error` per `lab-conventions/04-testing.md`); silencing them in library code is not. Library code should rarely call `warnings.filterwarnings`.
- `try: ... except: pass` is never the right answer. If you genuinely want to swallow an exception, do it with `contextlib.suppress(SpecificError)` so future-you sees the deliberate choice.
