# Project: HCP 7T Movie Eye-Tracking (`hcpet`)

Reconstruct per-subject, per-movie eye-tracking for the HCP 7T movie-watching
dataset three ways — in-scanner EyeLink (`.asc`), deepMReye (gaze from eyeball
fMRI voxels), and an offline binocular replication — fuse them into one released
BIDS gaze derivative, and run fMRI analyses (confound regression; spatial-attention
encoding/decoding).

## Lab conventions

Follow `lab-conventions/LAB_CONVENTIONS.md` and every file it indexes:

- `lab-conventions/00-principles.md` — the non-negotiables
- `lab-conventions/01-environments.md` — uv + pixi
- `lab-conventions/02-packaging.md` — `pyproject.toml` shape
- `lab-conventions/03-code-quality.md` — ruff, ty/pyrefly, jaxtyping
- `lab-conventions/04-testing.md` — pytest, hypothesis
- `lab-conventions/05-notebooks.md` — marimo, thin-notebook rule
- `lab-conventions/06-pipelines.md` — Snakemake, containers
- `lab-conventions/07-project-layout.md` — directory tree, data tiers
- `lab-conventions/08-commands.md` — the `justfile`
- `lab-conventions/09-when-to-deviate.md` — explicit exceptions
- `lab-conventions/10-release.md` — read only when releasing

## Lab style

Follow `lab-style/LAB_STYLE.md` and every file it indexes (`00-philosophy` …
`08-aspirational`).

> `lab-conventions/` and `lab-style/` here are **committed snapshots** for
> clone-and-run portability. The live, independently-versioned repos are at
> `~/code/lab-conventions` and `~/code/lab-style` (see each dir's
> `.vendored-from`). Re-vendor from there to update.

When uncertain, the convention and style files are authoritative. Anything below
this line is a project-specific override and must name the rule it overrides and why.

## Project-specific context

### What this project does

Three gaze-reconstruction strategies feed a fused BIDS derivative and fMRI
analyses. See `docs/PLAN.md` for the full staged roadmap and `docs/data_dictionary.md`
for the canonical gaze representation. The whole design hinges on **one tested
units/coordinate contract** (`src/hcpet/geometry.py` + `src/hcpet/gaze.py`).

### Data

- `data/raw/` is **read-only** (deny rule in `.claude/settings.json`). On the lab
  server, symlink it to the sources; configure paths via `.env` (`HCPET_*`, see
  `.env.example`) / `configs/project.yaml`.
- HCP raw (volumes + in-scanner `.asc` + `*_eyetrack_summary.csv`) lives under
  `<subject>/unprocessed/7T/tfMRI_MOVIE{1-4}_{AP,PA}/...` and
  `.../LINKED_DATA/EYETRACKER/`.
- The offline replication raw (21 subjects × 4 runs, binocular EyeLink) is the old
  `eyetracking_experiment/data/` tree (kept locally, gitignored) — re-home under
  `data/raw/offline/` on the server.
- HCP acquisition: TR = 1.0 s; MOVIE1 921, MOVIE2 918, MOVIE3 915, MOVIE4 901 TRs.

### Verified facts (don't re-litigate; see docs/PLAN.md)

- HCP in-scanner ET is **monocular** (usually left) at **1024×768**; the offline rig
  is **binocular 1920×1080** (HV13-calibrated). Auto-detect eye config + `DISPLAY_COORDS`
  per file. The only valid cross-cohort frame is **degrees of visual angle (dva)**.
- `TRIALID` (≈1/TR) is the only fMRI sync handle in HCP `.asc`.
- deepMReye needs the **unprocessed VOLUME EPI** (eyeballs in FOV); CIFTI grayordinates
  will not work. Feasibility (eyeball coverage) is **Gate-0 GO/NO-GO #1**.
- HCP screen geometry runs on a **working assumption**: 16° tall ⇒ 48 px/deg,
  linear angular model, square pixels (`configs/geometry/hcp.yaml`). Provisional
  pending real projector distance/size — see `docs/decisions_to_review.md` ★1.
- **Phase encoding splits deepMReye performance**: AP runs (MOVIE1/4) reach the
  paper benchmark (held-out r≈0.82); PA runs (MOVIE2/3) have half the eyeball tSNR
  and recover poorly — status and the open corrected-retrain experiment in
  `docs/stageB_production.md`. Always report AP and PA separately.

### deepMReye env

deepMReye is isolated in the pixi `deepmreye` environment (TF2/CUDA, Python 3.10),
never co-imported with the analysis stack. Run it across a BIDS file boundary:
`pixi run -e deepmreye python -m hcpet.deepmreye ...`. Tune the CUDA pins in
`[tool.pixi.feature.deepmreye]` / `[tool.pixi.system-requirements]` to the GPU node.

### EyeLink tooling

`pymovements` (parsing, dva, event detection) + `hedfpy` (blink/pupil; needs
`edf2asc` from the SR Research Developers Kit on PATH). `cili` is dropped.

### Common tasks

- `just sync` — set up the environment from lockfiles
- `just check` — run all quality gates (lint, typecheck, test, marimo)
- `just gate0-summary` — Gate-0 usability triage (uses HCPET_HCP_RAW_ROOT from .env)
- `just gate0-fov` — Gate-0 eyeball-FOV bounding-box check on MOVIE EPIs
- `just pipeline-dry` / `just pipeline` — Snakemake DAG
- `just pipeline-slurm` — submit to the cluster

### Glossary

- `tr` — repetition time in seconds (1.0 for HCP 7T)
- `n_vols` / `n_tr` — volumes per run (921/918/915/901)
- `dva` — degrees of visual angle; screen-centered, **+x = right, +y = up**
- `gaze` — `GazeTrace` (canonical schema, `src/hcpet/gaze.py`)
- `A` / `A+` — in-scanner EyeLink / its QA-passing subset
- `B` — deepMReye-predicted gaze
- `C` / `C̄` — offline per-subject / offline normative ("where people look") trace
- `eyefrac` — HCP summary-CSV valid-sample fraction
- `segment` — per-TR label ∈ {clip_k, rest, validation_clip}

### Do NOT

- Do not write to `data/raw/`.
- Do not commit anything from `data/`, `results/`, or `logs/`.
- Do not edit the vendored `lab-conventions/` or `lab-style/` here (edit `~/code/...`).
- Do not push to `main`; branch + PR.
- Do not run `git rebase`/`git reset --hard`/`git push --force` on shared branches.
