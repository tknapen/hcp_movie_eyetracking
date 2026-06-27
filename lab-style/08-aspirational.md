# 08 — Aspirational

Rules the lab wants to follow but most existing code doesn't yet. They are not enforced — yet — but they shape new code, and they get promoted to Hard rules in the relevant numbered file once existing code mostly complies.

If a rule sits here for more than a year without progress, it's wrong; cut it.

## Format

Each rule has:
- **Rule.** What we want.
- **Why.** What makes it worth the cost of adoption.
- **Current state.** What the lab's code actually looks like now.
- **Promotion criterion.** What changes here when this becomes a Hard rule.
- **Target.** Quarter or year by which we expect to promote.

---

## A1 — All public `src/` functions have shape annotations via `jaxtyping`

**Rule.** Every function in `src/` whose arguments or return values are arrays uses `jaxtyping` shape annotations, not bare `np.ndarray`.

**Why.** Shape bugs are the dominant class of analytical error in this lab's code. `Float[A, "time voxels"]` documents and (with `@jaxtyped(typechecker=beartype)`) enforces.

**Current state.** ~20% of new code has shape annotations; most code uses `np.ndarray` or omits annotations.

**Promotion criterion.** When ≥ 70% of `src/` functions have shape annotations, this moves into `lab-style/02-functions.md` as a Hard rule and adds a pre-commit grep.

**Target.** Q4 2026.

---

## A2 — No `df: pd.DataFrame` without a Pandera (or Patito) schema

**Rule.** Functions accepting a DataFrame document its columns and dtypes via a Pandera schema, validated at the function boundary.

**Why.** "What columns does `df` have?" is the most-asked question in code review. A schema makes the answer the type signature.

**Current state.** Zero current code uses Pandera. Most DataFrame functions document columns in the docstring (better than nothing).

**Promotion criterion.** When the IO module + behavioral-analysis module both use schemas, generalize to all DataFrame-accepting functions.

**Target.** Q2 2027.

---

## A3 — Every pipeline has a fixture dataset and a CI test that runs it end-to-end

**Rule.** `tests/test_pipeline.py` runs the full Snakemake DAG on a tiny synthetic fixture dataset in CI. Failing means the pipeline is broken.

**Why.** "It worked last week" claims about pipelines are usually wrong. A small end-to-end run catches integration bugs that unit tests miss.

**Current state.** No project currently does this; pipelines are validated by manual `snakemake -n` and ad-hoc real runs.

**Promotion criterion.** When the lab has one pipeline with this in place and we've experienced its value catching a bug.

**Target.** Q4 2026.

---

## A4 — Notebooks are gated by `marimo check --strict` in CI

**Rule.** CI runs `marimo check --strict` on all notebooks; violations fail the build.

**Why.** Marimo's DAG-violation checks catch the same hidden-state bugs that drove us off Jupyter. Without CI, the discipline relies on memory.

**Current state.** `marimo check` exists in pre-commit configs but is bypassed if developers don't install hooks.

**Promotion criterion.** When every active project has marimo notebooks (not just one), and `--strict` mode catches at least one real bug.

**Target.** Q3 2026.

---

## A5 — Internal lab handbook as Jupyter Book 2 on private GitHub Pages

**Rule.** A central `lab-handbook/` repo, rendered as Jupyter Book 2 to private GitHub Pages, holds: onboarding, HPC runbooks, BIDS conventions, lab policies, this style document, the conventions document. Single source of truth for lab knowledge.

**Why.** Slack messages, Notion pages, and "ask Tomas" don't survive personnel turnover. A versioned, rendered handbook does.

**Current state.** Conventions and style live in this directory (good); operational knowledge is scattered across Slack, Notion, and individual READMEs (bad).

**Promotion criterion.** Handbook exists and is referenced from new-member onboarding.

**Target.** Q4 2026.

---

## A6 — Every released library has a JOSS paper

**Rule.** Any lab-released library (not analysis code, not paper companions) that passes the 6-month maturity bar gets a JOSS submission within the year.

**Why.** A JOSS paper is a citable, peer-reviewed reference for the software. It gives users a single citation; it gives the lab credit; it forces an external readability check.

**Current state.** Zero JOSS submissions to date.

**Promotion criterion.** Two submissions accepted; we've internalized the workflow.

**Target.** Q2 2027.

---

## A7 — All scripts use PEP 723 inline metadata or live in a project

**Rule.** No naked `.py` scripts that "just work on my machine". Either PEP 723 (self-installing) or part of a project with `pyproject.toml`.

**Why.** Future-you will not remember which Python and which packages "the figure script" needed.

**Current state.** Lots of legacy scripts in personal directories that import system Python.

**Promotion criterion.** When the next paper goes out with all companion scripts as PEP 723.

**Target.** Q3 2026.

---

## How to add a rule here

Open a PR with the format above. Specifically, **fill in the "Current state" honestly** — if you're aspirational about a rule no one's adopting, set realistic expectations.

## How to retire a rule

Two paths:

1. **Promotion**: rule moves to the appropriate numbered file as Hard; PR notes that.
2. **Cut**: rule sat here for more than a year without measurable progress. Cut it. A rule that nobody adopts is wrong; don't pretend otherwise.
