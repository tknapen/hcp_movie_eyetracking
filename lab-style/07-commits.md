# 07 — Commits

## Hard rules

- **Conventional Commits format.** `type(scope): subject`. Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`.
- **Subject in imperative mood, lowercase, no trailing period.** "add design matrix builder", not "Added design matrix builder.".
- **Subject ≤ 72 characters.** A reader scanning `git log --oneline` should see the point.
- **Body explains *why*, separated from subject by a blank line.** Skip the body for trivial commits; require it for anything non-obvious.
- **No commits to `main` directly.** Branch + PR, even for solo work. The PR is the review surface and the audit trail.
- **No force-push to shared branches.** `--force-with-lease` to your own feature branch is fine; never to `main` or `develop`.

*Why:* conventional commits are machine-parseable (auto-changelogs, semver bumps); the imperative-mood subject reads naturally in `git log` ("This commit will [add design matrix builder]"); the body is where future-you finds out why a change was made.

## Examples

```
feat(glm): add design-matrix builder for event-related designs

The previous builder assumed block designs. This adds a Toeplitz-style
HRF convolution with onset/duration parsed from BIDS events.tsv.

Closes #42.
```

```
fix(io): handle fMRIPrep ≥ 23 confound column rename

fMRIPrep 23 renamed FramewiseDisplacement → framewise_displacement.
Detect both for backward compatibility with old derivatives.
```

```
refactor(viz): extract plot_crf into pure function returning Axes

Was previously embedded in a notebook cell; lift to src/viz.py per
lab-style/05-plotting.md.
```

## Branches

- **Feature branches: `feat/short-name`** or `fix/short-name`. Hyphenated, lowercase.
- **One feature per branch.** "while I'm in there" fixes become their own branches.
- **Rebase your feature branch on `main` before merging,** not the other way around. `git pull --rebase origin main` from the feature branch.
- **Squash-merge by default** for feature branches with messy histories; merge-commit only if the individual commits are themselves clean and worth preserving.

*Why:* a clean linear history on `main` makes `git bisect` work and `git log` readable. Messy feature-branch history is fine while developing and a liability once merged.

## Pull requests

- **PR title follows commit convention.** It becomes the squash-merge commit subject.
- **PR description has three sections**: *What* (one paragraph), *Why* (one paragraph), *How to test* (commands the reviewer should run).
- **Link the issue** if there is one. `Closes #42` in the description so GitHub auto-closes on merge.
- **PRs are small.** "Add the model" + "add the fit" + "add the plot" is three PRs, not one. Reviewers say yes to small PRs and procrastinate large ones.

*Why:* the *What/Why/How to test* triad is reviewer-friendly; small PRs get reviewed in a day; large ones rot.

## What doesn't go in a commit

- Generated files (`data/generated/`, `__pycache__/`, `.venv/`, `dist/`). The `.gitignore` from `lab-conventions/07-project-layout.md` handles most.
- Raw data. Use DataLad.
- Secrets. Use `.env` + `pydantic-settings`; commit `.env.example`.
- Anything > 10 MB. Use DataLad or Git LFS for large assets.
- Personal IDE settings. `.vscode/settings.json` may be committed if it encodes lab-wide ruff/pyrefly settings; `.vscode/launch.json` may not (per-developer).

## Tags and releases

See `lab-conventions/10-release.md` for the full release flow. Briefly:

- Tags follow `v<MAJOR>.<MINOR>.<PATCH>` (with the `v` prefix).
- Tags are signed: `git tag -s v0.3.0 -m "Release 0.3.0"`.
- Tags trigger CI; CI does the publishing.

## Gotchas

- `git commit --amend` after pushing rewrites history. Only do it on branches no one else has pulled.
- `git rebase` on a shared branch creates the same problem at scale. Don't.
- A failing pre-commit hook is the lint complaining; fixing the lint is the commit. Bypassing with `--no-verify` to "commit now and fix later" reliably leads to a broken `main`.
- Commitizen (`cz commit`) and conventional-commits hooks are nice-to-have but not required; the rule is the format, not the tool.
