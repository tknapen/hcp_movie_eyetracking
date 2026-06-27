# 01 — Naming

## Hard rules

- **Variables, functions, modules, files: `snake_case`.** Classes: `PascalCase`. Constants: `UPPER_SNAKE`. Type aliases: `PascalCase`.
- **Package name (`pyproject.toml`): `kebab-case`. Import name (`src/<name>/`): `snake_case`.** They differ by one character (`my-package` vs `my_package`); that's fine.
- **No single-letter names except loop indices, math expressions, and well-established conventions.** `for i in range(n_subjects)` is fine; `x = load_data()` is not.
- **No abbreviations except the ones below.** `subject` not `subj`, `response` not `resp`, `contrast` not `cntr`, `coefficient` not `coef`.

Permitted abbreviations (the lab's standard list):

```
np, pd, pl, plt, sns, mpl   # canonical aliases (enforced by ruff ICN)
df                          # a generic DataFrame
fig, ax                     # matplotlib Figure, Axes
TR                          # repetition time
ROI, ROIs                   # region(s) of interest
GLM                         # general linear model
BOLD                        # blood-oxygen-level-dependent
HRF                         # haemodynamic response function
PSC                         # percent signal change
QC                          # quality control
n_<thing>                   # count of: n_subjects, n_voxels, n_runs
```

Anything not on this list is spelled out.

*Why:* `subj_resp_per_tr` is six abbreviations in five words. The reader-in-three-years has to decode each one. `subject_response_per_tr` adds five characters and decodes itself.

## Soft preferences

- **Prefer descriptive over short** when the name will appear more than three times. `voxel_timeseries` over `vts` after the variable's first use.
- **Suffix arrays with their primary dimension** when ambiguity is possible. `bold_voxels_by_time`, `design_time_by_regressors`. The shape annotation (see `lab-conventions/03-code-quality.md`) is the authoritative spec; the name is a hint.
- **Boolean variables are claims**: `has_field_map`, `is_valid`, `should_smooth`, not `field_map_check`.
- **Stage variables, don't reassign.** Instead of `df = df.dropna(); df = df.merge(...)`, use `df_clean`, `df_merged`. (Marimo enforces this — see `lab-conventions/05-notebooks.md`.)

## Files and modules

- Module names are nouns describing what's in them: `io.py`, `preprocess.py`, `models.py`, `fitting.py`, `viz.py`. Not `utils.py`, not `helpers.py`, not `common.py`. (Soft rule, but: a `utils.py` always becomes a graveyard. Pick a real name.)
- Numbered files only for notebooks and pipeline rules, where order matters: `01_data_qc.py`, `02_model_fitting.py`. Never for library modules.

## Project-specific scientific vocabulary

Each project's `CLAUDE.md` should include a short glossary of project-specific terms — the variable names used for the project's actual variables. For a fMRI project:

```markdown
### Glossary
- `tr` — repetition time in seconds (float)
- `n_vols` — number of acquired volumes per run (int)
- `bold` — BOLD timeseries, shape (n_voxels, n_time)
- `design` — design matrix, shape (n_time, n_regressors)
- `confounds` — nuisance regressors, shape (n_time, n_confounds)
```

*Why:* gives Claude and any new reader a fixed vocabulary so variable names in the codebase are predictable. Beats reinventing names per file.

## Gotchas

- `id` shadows a Python builtin. Use `subject_id`, `run_id`, etc.
- `type`, `filter`, `list`, `dict`, `input` are also builtins; avoid as variable names.
- `n` alone is fine as a count in a tight scope; `N` only when the math notation uses it (`N` voxels in an equation).
