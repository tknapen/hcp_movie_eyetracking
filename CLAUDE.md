# Project: HCP 7T Movie Eye-Tracking (`hcpet`)

Reconstruct per-subject, per-movie eye-tracking for the HCP 7T movie-watching
dataset three ways — in-scanner EyeLink (`.asc`), deepMReye (gaze from eyeball
fMRI voxels), and an offline binocular replication — fuse them into one released
BIDS gaze derivative, and run fMRI analyses (confound regression; spatial-attention
encoding/decoding).

## Lab conventions

@lab-conventions/CORE.md

The core above is always loaded. Do **not** read the rest of `lab-conventions/` up
front: skills fire when relevant, `.claude/rules/lab/` loads per path, and
`lab-conventions/reference/` is read on demand (component map in CORE.md).

`lab-conventions/` is a **git submodule** pinned to a tag (v3.0.4 since 2026-12-23). After
cloning: `git submodule update --init`. To update: check out the new tag in the submodule,
run `./lab-conventions/deploy.sh`, commit the pin.

## Lab style

Follow `lab-style/LAB_STYLE.md` and every file it indexes (`00-philosophy` …
`08-aspirational`). `lab-style/` is a **committed snapshot** (see `lab-style/.vendored-from`).
Where it cites numbered `lab-conventions/NN-*.md` files, use the old→new map in
`lab-conventions/LAB_CONVENTIONS.md`.

## Inference regime

**Regime B — population-level** (PI, 2026-12-23): group inference is primary, with
multiple-comparison control over the tested family. The subject is the unit of inference
(runs are nested in subjects); models are scored on held-out subjects.

## Project-specific overrides

Each names the lab rule it overrides and why.

- **`persisting-data`: no `.npy`/`.npz`/pickle for derived data** (PI, 2026-12-23). The files
  listed in `tests/test_data_formats.py` may keep writing those formats: the finished
  training results and deepMReye's own box format (pickle) depend on them. All **new** code
  writes netCDF or parquet. Migrating a file means removing it from that list.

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

- **Group-median gaze reference** (2026-12-04): conservatively cleaned EyeLink of the GOOD runs (±150 ms dead zone minimum, TRs need >50% valid samples, flicker a per-TR diagnostic) → per-TR nanmedian; every parameter variable and swept (`just gm-sweep`) — docs/stageB_groupmedian.md. Since 2026-12-05: 500 Hz HTARGET files parse (`io.strip_htarget`), TRIALID-1-only runs get a fitted TR grid, their Stage-A tiers live in `usability_table_recovered.tsv` (`just gm-recover`); the offline replication gets the same pipeline (`just gm-offline`) and is compared with the in-scanner median (`just gm-compare`). Three putative training traces: A in-scanner GOOD (`gm/`), B offline (`gm_offline/`), C combined usable in-scanner + offline (`gm_combined/`, `just gm-combined`); data quality `just gm-quality`; all on one page `just gm-report`; Phase-2 CV design: docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md.
- HCP in-scanner ET is **monocular** (usually left) at **1024×768**; the offline rig
  is **binocular 1920×1080** (HV13-calibrated). Auto-detect eye config + `DISPLAY_COORDS`
  per file. The only valid cross-cohort frame is **degrees of visual angle (dva)**.
- `TRIALID` (≈1/TR) is the only fMRI sync handle in HCP `.asc`.
- deepMReye needs the **unprocessed VOLUME EPI** (eyeballs in FOV); CIFTI grayordinates
  will not work. Feasibility (eyeball coverage) is **Gate-0 GO/NO-GO #1**.
- HCP screen geometry runs on a **working assumption**: 16° tall ⇒ 48 px/deg,
  linear angular model, square pixels (`configs/geometry/hcp.yaml`). Provisional
  pending real projector distance/size — see `docs/decisions_to_review.md` ★1.
- **Eyeball-box registration, not phase encoding, decides deepMReye recovery**: the
  old AP/PA gap (PA held-out r≈0.10) was the default `Similarity` registration clipping
  PA orbits. Extract with `transforms=['Affine','Affine','SyNAggro']` (PA well-placed
  30%→94%, PA held-out r 0.10→0.70, AP ≈0.82 unchanged); one pooled model serves both.
  Gate on placement (`edge_frac ≤ 0.05`), not `euc`. See `docs/stageB_production.md`
  §5c–5d. Still report AP and PA separately.

### deepMReye env

deepMReye is isolated in the pixi `deepmreye` environment, never co-imported with the
analysis stack. Run it across a BIDS file boundary:
`pixi run -e deepmreye python -m hcpet.deepmreye ...`. Tune the CUDA pins in
`[tool.pixi.feature.deepmreye]` / `[tool.pixi.system-requirements]` to the GPU node.

- `deepmreye` = **deepMReye 0.5.0** (since 2026-12-04): Python 3.11, TF 2.21, Keras 3,
  antspyx 0.6.1. Keras 3 breaks 0.3-era scripts: generators yield `((X, y),)` (not
  `[[X, y], []]`) and `load_weights` has no `by_name` — port before reusing
  `stageB_production_mm.py` & co. Registration is hard-wired to Affine/Affine/SyNAggro.
- `deepmreye03` = legacy 0.3 (TF 2.15, Keras 2, Python 3.10): every model and every
  `stageB_all_syn` box up to 2026-12 was made there; use it only to reproduce those.
- Box extraction under 0.5.0 peaks at ~56 GB RAM per worker: `--jobs` ≤ RAM/60 GB.
- DeepMReye **2.0** (Oct 2026, `deepmreye-unsupervised` branch, not on PyPI) is a
  different method (unsupervised CCA basis + linear readout, no GPU, no HTML report);
  not adopted — a separate decision.

### EyeLink tooling

`pymovements` (parsing, dva, event detection) + `hedfpy` (blink/pupil; needs
`edf2asc` from the SR Research Developers Kit on PATH). `cili` is dropped.

### Common tasks

- `just sync` — set up the environment from lockfiles
- `just check` — run all quality gates (lint, typecheck, test, marimo)
- `just log <analysis>` — append a decision-log entry to `docs/notes/<analysis>.log.md`
  (entries up to ★★29 are in `docs/decisions_to_review.md`)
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
- Do not edit `lab-conventions/` or `lab-style/` here; change them upstream (live clones: `~/projects/lab-conventions`, `~/projects/lab-style`).
- Do not push to `main`; branch + PR.
- Do not run `git rebase`/`git reset --hard`/`git push --force` on shared branches.
