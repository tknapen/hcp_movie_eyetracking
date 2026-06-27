# Lab Style

This directory is the canonical reference for **how code in this lab looks** — naming, function shape, comments, errors, plotting, commits. It is prescriptive (the style we want, not necessarily the style our older code has) but realistic (every rule has been chosen because the lab has been burned by its absence).

`lab-conventions/` answers *which tools we use*; `lab-style/` answers *what good code looks like inside those tools*. The two are independent — you can adopt conventions without style, but style without conventions has nowhere to land.

## How to use

In a project's `CLAUDE.md`, alongside the lab-conventions import:

```markdown
## Lab style
Follow `lab-style/LAB_STYLE.md` and every file it indexes.
Project-specific overrides go below, naming the rule overridden and why.
```

Vendor `lab-style/` into projects the same way as `lab-conventions/` (submodule, subtree, or symlink — see `lab-conventions/README.md`).

## Files

| File | Topic |
|---|---|
| `00-philosophy.md` | What this lab's code optimizes for. Read first. |
| `01-naming.md` | Variables, functions, modules, files. |
| `02-functions.md` | Function shape, size, signatures, returns. |
| `03-arrays.md` | NumPy / array-handling idioms specific to fMRI work. |
| `04-errors.md` | Exceptions, validation, logging. |
| `05-plotting.md` | Matplotlib conventions, figure functions. |
| `06-comments.md` | Docstrings, inline comments, what gets documented. |
| `07-commits.md` | Commit messages, branches, PR shape. |
| `08-aspirational.md` | Rules we want to follow but most current code doesn't. |

## Status of these rules

Three categories — every rule below sits in one. The numbered files mark which:

- **Hard** — applied to all new code; existing code is fixed when touched. Violations block PR merge.
- **Soft** — strong preference; matched to project-local style if a project consistently does otherwise.
- **Aspirational** — desired but not yet enforced. See `08-aspirational.md`. Promoted to Hard when current code mostly complies.

## How this doc gets updated

It is a living document, but not a casual one. To change a rule:

1. Open a PR against `lab-style/`.
2. Cite at least two existing files where the new rule is followed (for promotion) or violated (for adoption).
3. Tag a new version.

If a rule appears in `lab-style/` and zero current code follows it, it's either aspirational (move it to `08-aspirational.md` with a target date) or wrong (cut it). Rules with neither support nor enforcement quietly destroy the document's authority.

## Audit

Periodically run a descriptive audit of the actual code (see "the style doc workflow" in our conversation history) to compare reality against this prescription. The audit produces a separate `LAB_STYLE_AUDIT.md` per project; this directory does not change in response to the audit, but the audit is what tells you whether to change it.
