# lab-style

Prescriptive code style for the lab. Pairs with `lab-conventions/` (which covers tooling); this directory covers how the code reads.

## Vendoring

Same patterns as `lab-conventions/`. Pick one:

```bash
# Submodule (recommended for shared projects)
git submodule add git@github.com:<org>/lab-style.git lab-style
git submodule update --init --recursive

# Subtree
git subtree add --prefix=lab-style \
    git@github.com:<org>/lab-style.git v1.0 --squash

# Symlink (solo work only)
ln -s ~/code/lab-style lab-style
```

In the project's `CLAUDE.md`:

```markdown
## Lab style
Follow `lab-style/LAB_STYLE.md` and every file it indexes.
```

## Relationship to lab-conventions

| Question | Where it lives |
|---|---|
| Which package manager? | `lab-conventions/01-environments.md` |
| What does `pyproject.toml` look like? | `lab-conventions/02-packaging.md` |
| Which linter? | `lab-conventions/03-code-quality.md` |
| **What does a good function name look like?** | `lab-style/01-naming.md` |
| **How long should a function be?** | `lab-style/02-functions.md` |
| **How is a Figure built?** | `lab-style/05-plotting.md` |

`lab-conventions/` answers questions a linter could in principle enforce. `lab-style/` answers questions that require taste.

## Versioning

Tag like `lab-conventions/`. Major bump for rule reversals; minor for additions; patch for clarifications.

## Auditing

This is the prescription. The descriptive counterpart — what your repos actually look like — is generated on demand per project as `LAB_STYLE_AUDIT.md`. The audit is throwaway; this directory is durable.
