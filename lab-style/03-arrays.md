# 03 — Arrays

NumPy/array idioms specific to neuroimaging work. Many of these prevent bugs that have actually shipped in this lab; treat them seriously.

## Hard rules

- **Random numbers use `np.random.Generator`, never the legacy `np.random.*` interface.** Pass an explicit `rng` argument to anything stochastic.

  ```python
  def shuffle_trials(trials: list, *, rng: np.random.Generator) -> list:
      return rng.permutation(trials).tolist()
  ```

  *Why:* the legacy module-level functions (`np.random.choice`, `np.random.seed`) share global state, making seeded reproducibility fragile. Ruff NPY002 catches the legacy calls.

- **Axis arguments are always passed by keyword.** `arr.mean(axis=0)` not `arr.mean(0)`. The reader doesn't have to remember which dimension is which.

- **No `axis=None` (flatten) unless you mean it.** `arr.mean()` with no axis flattens; if you wanted a column mean, you have a bug. Always be explicit: `arr.mean(axis=0)` or `arr.mean(axis=None)`.

- **No in-place reshapes on arrays you don't own.** `arr.shape = (10, 20)` mutates; the caller might still have a reference. Use `arr.reshape((10, 20))`, which returns a view.

- **Boolean indexing requires the boolean array to be obvious at the call site.**

  ```python
  # Good
  good_voxels = bold.std(axis=1) > 0
  bold_clean = bold[good_voxels]

  # Bad — what is this boolean asking?
  bold_clean = bold[bold.std(axis=1) > 0]
  ```

- **Float comparisons use `np.isclose` or `np.testing.assert_allclose`,** never `==`. The lab has had at least one paper-blocking bug from `arr == 0.5` on a derived float column.

## Soft rules

- **Prefer the array API standard names** (`mean`, `sum`, `concatenate`, `stack`) over deprecated aliases. `np.alltrue` is gone; `np.bool8` is gone. Ruff NPY catches these.
- **Use `np.testing.assert_allclose(a, b, rtol=1e-6)` with explicit tolerance,** not the default. Defaults change across NumPy versions.
- **Don't broadcast implicitly across axes you didn't plan to.** Add `np.newaxis` / `[:, None]` explicitly so the reader sees the broadcast.
- **Polars over pandas for new tabular code** (event files, behavioral CSVs, BIDS sidecars). `pl.read_csv` is faster, the expression API doesn't have `inplace=True`, and the missing-data semantics are sane.

## Memory and allocation

- **Compute in float32 unless float64 precision is genuinely required.** fMRI volumes in float64 quadruple memory pressure for no scientific benefit. Cast at load time: `nibabel`'s default float64 → `.astype(np.float32)`.
- **Allocate output arrays before loops over subjects/voxels.** Don't grow with `np.append` or `list.append + np.stack`. Pre-allocate `out = np.empty((n_subjects, n_voxels))` and write into rows.

  *Why:* `np.append` reallocates every call. For 32 subjects × 100k voxels it's measurable; for 200k subjects × 1M voxels it's the difference between an hour and a day.

- **Beware NIfTI affine drift.** Reading the same image twice yields the same `affine` array; *constructing* an image from a slice does not always preserve it. Pass the affine explicitly when saving derivatives.

## BIDS-specific idioms

- **Never glob filenames to find data.** Use `pybids.BIDSLayout`:

  ```python
  layout = BIDSLayout(root)
  bolds = layout.get(subject=sub, task="rest", suffix="bold", extension="nii.gz")
  ```

  *Why:* globbing breaks the day a colleague adds `_rec-` or `_acq-` entities. `BIDSLayout` is the only sustainable interface.

- **One `BIDSLayout` per dataset, built once.** It's expensive; cache it as a session-scoped fixture in tests, or build once per script.

- **Validate before processing.** Run `bids-validator` (or `pybids` validation) at the start of any pipeline. Failing fast on a malformed dataset saves hours.

## Gotchas

- `nibabel` returns volumes with axes `(x, y, z, t)`; many analysis libraries assume `(t, voxels)`. Reshape consciously and annotate the shape: `bold_2d: Float[A, "time voxels"]`.
- `pd.DataFrame.values` returns a NumPy array but loses dtype info; use `.to_numpy(dtype=np.float32)` and be explicit.
- `np.float_`, `np.int_`, `np.bool_` aliases were removed in NumPy 2.0. Use `np.float64`, `np.int64`, `bool`. Ruff NPY catches the old names.
- Polars' `null` is not pandas' `NaN`; converting between them needs care. If a function accepts either, use `narwhals`.
