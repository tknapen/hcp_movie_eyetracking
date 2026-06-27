# HCP 7T Movie Eye-Tracking — Project Plan

## Context

We want per-subject, per-movie **eye-tracking traces** for the Human Connectome Project (HCP) 7T movie-watching dataset, then **fMRI analyses** that use them. In-scanner EyeLink is usable in only ~half of scans, so we reconstruct gaze three complementary ways and fuse them:

- **Stage A** — parse the in-scanner HCP EyeLink ASCII (`.asc`) recordings (the usable ~50%).
- **Stage B** — **deepMReye**: predict gaze from eyeball fMRI voxels, trained leave-subjects-out on the good-EyeLink subjects, to fill in the ~50% without usable EyeLink.
- **Stage C** — the **offline binocular replication** (already collected: 21 subjects × 4 runs on the same movie files) → a calibrated normative "where people look" reference per movie.
- **Stage D** — fMRI analyses: (1) cross-validate the three sources and release a BIDS gaze derivative; (2) gaze/saccade/blink/pupil as confound regressors; (3) spatial-attention encoding/decoding (pRF-style).

This plan maps prerequisites, sequences the stages behind cheap go/no-go gates, and lands everything in the lab's standard tooling.

**Authoritative references:** this project follows `lab-conventions/LAB_CONVENTIONS.md` and `lab-style/LAB_STYLE.md` (and every file they index). Where this plan and those files disagree, the convention/style files win; any deliberate deviation is named below with its reason.

---

## What already exists (and what to do with it)

`eyetracking_experiment/` is the only git repo today (origin `tknapen/hcp_movie_eyetracking`); the parent `hcp_movie_eyetracking/` is **not** a repo yet.

| Asset | Disposition |
|---|---|
| `experiment/` (exptools2/PsychoPy `HCPMovieELSession`, plays the 8 HCP mp4s) | **KEEP** — it's the Stage-C acquisition code; move under `experiment/`, leave running as-is. |
| `analysis/HCP_unpacking.ipynb` | **REFACTOR** — keep the discovery glob; drop the hardcoded `/tank` path + inline unzip. → `src/hcpet` + marimo. |
| `analysis/HCP_cili_import.ipynb` | **REFACTOR** — port the `TRIALID`→TR alignment off `cili` onto `pymovements`+`hedfpy`. |
| `analysis/Spinoza_HCP_cili_import.ipynb` | **REFACTOR** — Stage-C offline parsing; off `cili`. |
| `data/bids/` (21×4 offline `.asc`/`.edf`, 7.6 GB) | **RE-HOME to `data/raw/` (read-only)** — it is *not* valid BIDS (no `dataset_description.json`/`participants.tsv`, runs 0-indexed, raw `.edf`/`.png`/logs inside `func/`, and `events.tsv` leaks a Python bound-method + absolute `/home/knapen` paths). Rebuild events/sidecars into `data/processed/`. |
| `data/processed/` (4.6 GB), `data_filtered.npy`/`data_unfiltered.npy` | **REPLACE** — products of an unshown `cili` pipeline; treat as unverified, regenerate reproducibly (don't seed the derivative from them). The two `.npy` aren't even in this checkout. |
| `cili` dependency | **DROP** — deprecated/Py2-era. Standardize on `pymovements` + `hedfpy` (your own lib). Cross-check new vs old on 2–3 runs before retiring. |
| `lab-conventions/`, `lab-style/` (already present, each a git repo) | **VENDOR** as submodules of the new top-level repo. |
| `.claude/settings.local.json` | Already grants useful perms; confirms `pymovements`, `hedfpy`, `edf2asc` are installed locally. |

---

## Verified facts that shape the design (don't re-litigate)

1. **HCP in-scanner ET is monocular and on a different screen grid than the offline rig.** The example `102816_7T_MOV2_eyetrack.asc` is `DISPLAY_COORDS 0 0 1024 768`, `SAMPLES GAZE LEFT RATE 1000` — **monocular left eye, 1024×768**. The offline `.asc` are **binocular, 1000 Hz, 1920×1080** (HV13-calibrated). ⇒ **The only valid common frame is degrees of visual angle (dva)**, computed per cohort from each cohort's own geometry. Pixel-space / movie-pixel registration does **not** transfer across cohorts. Eye config and `DISPLAY_COORDS` must be **auto-detected per file**, never assumed.
2. **HCP ships `*_eyetrack_summary.csv`** (under `LINKED_DATA/EYETRACKER/`) with `eyefrac` (valid fraction), `durfrac`, `TRcount`, `TRonset`, `TRduration`, `TRfrac`. This is free first-pass usability triage **and** an independent cross-check on `TRIALID` alignment. (`eyefrac≈16.7%` in the example → the strict-QA usable set may be <50%.)
3. **`TRIALID` (≈1/TR) is the *only* fMRI sync handle** in HCP `.asc` (no `!CAL`/`VALIDATE`/`phase` markers like offline). Run lengths: MOVIE1 921, MOVIE2 918, MOVIE3 915, MOVIE4 901 TR; TR = 1.0 s.
4. **deepMReye is feasible.** The local EPI `example_raw_fMRI_data/102816/.../102816_7T_tfMRI_MOVIE2_PA.nii.gz` (130×130×85 @1.6 mm, 918 vols) has the orbits comfortably inside the acquired slab, and an `_SBRef.nii.gz` is present (clean ANTs moving image). Must still be **visually confirmed** before training. deepMReye needs the **unprocessed VOLUME EPI** (CIFTI grayordinates have no eyeball voxels).
5. **sub-005 / sub-010 run-1 are not cleanly recoverable** — only truncated `.edf.tmp` + `.edf.asc` (no `END`). Salvage (rename `.edf.asc`→`.asc`, append synthetic `END`, mark `partial`); do **not** expect a clean re-conversion.
6. **HCP↔offline movie-version match is unproven** — duration coincidence ≠ frame alignment. Must be established by the repeated-validation-clip lag test (owned by Stage C).
7. **Open blocking fact-find:** HCP 7T **projector distance/size** is not yet known. Without it, HCP dva (and therefore deepMReye labels) are uncomputable. First Stage-0 task.

---

## Target architecture (lab-conventions layout)

`git init` at the parent; promote `hcp_movie_eyetracking/` to the single repo (origin = existing `tknapen/hcp_movie_eyetracking`); preserve the experiment's history via `git subtree` under `experiment/` (optional but preferred); remove the inner `.git`. Package import name **`hcpet`**.

```
hcp_movie_eyetracking/
├── pyproject.toml            # uv + pixi + ruff + pytest + pyrefly (02-packaging)
├── uv.lock  pixi.lock        # committed; pixi for CUDA/ANTs/FSL
├── justfile  .pre-commit-config.yaml  .gitignore  CLAUDE.md  README.md
├── lab-conventions/  lab-style/        # submodules (read-only)
├── .claude/settings.json     # deny Write(./data/raw/**) etc. (07-project-layout)
├── src/hcpet/
│   ├── config.py             # pydantic-settings; loads configs/*.yaml
│   ├── geometry.py           # per-cohort px↔dva, y-flip, ONE units contract
│   ├── gaze.py               # canonical GazeTrace schema + Parquet/BIDS IO (defined ONCE)
│   ├── io.py                 # .asc/.edf readers (pymovements/hedfpy), pybids, edf2asc wrapper
│   ├── manifest.py           # subject×run inventory + usability table
│   ├── segments.py           # per-movie clip/REST/validation-clip table + timeline mapping
│   ├── eyelink.py            # Stage A: parse, TRIALID align, clean, QA
│   ├── deepmreye.py          # Stage B: preprocess/labels/train/predict wrappers
│   ├── offline.py            # Stage C: offline parse, binocular→cyclopean, normative C̄
│   ├── validate.py           # cross-method metrics, baselines, decision cascade
│   ├── nuisance.py           # Stage D Aim 2 regressors
│   ├── encoding.py           # Stage D Aim 3 (pRF/decoding via prfpy/nilearn)
│   ├── viz.py                # all plotting (05-plotting)
│   └── errors.py             # HcpetError hierarchy (04-errors)
├── tests/                    # pytest; synthetic fixtures; geometry round-trip test
├── notebooks/                # marimo .py (thin); archive/ holds the 3 legacy .ipynb
├── workflow/                 # Snakemake: rules/stage_{a,b,c,d}.smk
├── configs/                  # project.yaml, geometry/{offline,hcp}.yaml, qa.yaml, deepmreye.yaml
├── data/{raw,processed,generated}/   # raw read-only; raw→symlinks to /tank + offline source
├── results/{figures,tables}/  logs/
└── experiment/               # the existing PsychoPy Stage-C acquisition code
```

**Deviations from lab-conventions, named:**
- **deepMReye env (01-environments).** deepMReye pins TF2/Keras (older Python) and clashes with `nilearn`/`prfpy`/`pymovements`. Isolate it as either a **second pixi environment** (GPU feature) or an **Apptainer/Docker container** (`bidsMReye`/`deepmreye`) invoked from a Snakemake rule — *not* a `conda` env, and never co-imported with the analysis stack. Stage boundaries are BIDS file handoffs, so no in-process coexistence is needed. (Allowed under `09-when-to-deviate`: hard CUDA/tool constraint.)
- **DataLad + full BEP020 validator-clean BIDS rebuild (06/07).** Real but heavy; staged after feasibility (see sequencing). MVP uses plain git at the parent + file handoff + `data/raw` symlinks to `/tank/shared`. DataLad and the validator-clean rebuild land in v2.

A root `CLAUDE.md` is created from `lab-conventions/EXAMPLE_PROJECT_CLAUDE.md`, importing both convention files and adding the project glossary (`tr`, `n_vols`, `dva`, `gaze`, `A/A+/B/C/C̄`, `eyefrac`, `segment`).

---

## The one thing to get right: a single tested units/coordinate contract

The deepest project risk is a silent x/y/sign/scale error propagating A→B→C→D, made likely by monocular-1024×768 vs binocular-1920×1080, the mandated **+y = up** convention (EyeLink raw is +y down), unvalidated px/deg numbers, and four draft schemas. Mitigation, built first:

- **`geometry.py`**: one `pix2dva(...)` per cohort from *measured* geometry; validate the offline number against the embedded `!CAL` target coordinates (present in the data) and the `RES` field; compute HCP's own number once its projector geometry is known. (Reject the legacy 48 px/deg as offline-only and unvalidated.)
- **`gaze.py`**: the canonical `GazeTrace` column spec lives **once** here + `docs/data_dictionary.md`; A/B/C/D **import** it, never redefine. Columns: `tr`, `time_s`, `gaze_x_dva`, `gaze_y_dva`, `confidence`, `source` (`eyelink_inscanner|deepmreye|offline|hybrid|normative_prior`), `segment`, plus optional `pupil`, event flags. `eye ∈ {left,right,mono,cyclopean}` per source.
- **`tests/test_geometry.py`**: a known on-screen fixation maps to ~(0,0) dva in **both** cohorts and **round-trips through a deepMReye label** with correct sign — the cross-stage guard.

---

## Stage 0 — Prerequisites

**0a. Gate-0 feasibility (days; minimal env only — do BEFORE the heavy scaffold).** These three cheap checks can each kill/rescope a strategy:
1. **deepMReye eyeball-FOV check (GO/NO-GO #1):** run `deepmreye.preprocess.get_masks()` + `run_participant()` + `plot_subject_report()` on ~10 EPIs spanning subjects and AP/PA encodings (use the `_SBRef.nii.gz` as ANTs moving image); visually confirm the eye template lands on real eyeball voxels. If <~60% have adequate coverage → descope Stage B.
2. **HCP `eyetrack_summary.csv` triage (free):** pull the summary CSVs for all HCP subjects, tabulate `eyefrac`/`TRcount`/`TRfrac` → realistic A+ yield and deepMReye training-pool size, before parsing a single `.asc`.
3. **HCP 7T screen geometry fact-find:** obtain projector distance/size (HCP 7T reference manual / S1200+7T docs) → unblocks HCP dva and deepMReye labels.

**0b. Scaffold (lab-conventions build-out).** `git init`; vendor `lab-conventions`/`lab-style` as submodules; `src/hcpet` package via `pyproject.toml` (hatchling + uv-dynamic-versioning); `pixi` for CUDA/ANTs; `justfile`, `.pre-commit-config.yaml`, `CLAUDE.md`, `.claude/settings.json` deny rules; re-home `data/raw` (read-only symlinks to `/tank/shared` for HCP, offline source under `data/raw`); migrate the 3 notebooks to `notebooks/archive/` then `marimo convert`. Build `geometry.py`/`gaze.py`/`segments.py` + their tests. Confirm Stage-D fMRI inventory (HCP MSMAll CIFTI, MNI volume, 7T retinotopy pRF maps).

**0c. Shared prerequisite — `segments.py` movie cut-list.** Build one `movie_segments.tsv` per movie (clip onsets, ~20 s REST text screens, repeated validation clip) from the published HCP cut list, **empirically verified** via group-ISC drops at rest boundaries. Owned here so A/C/D don't each re-invent it.

---

## Stage A — In-scanner EyeLink (`eyelink.py`)

- **Ingest:** reuse the proven glob `{sj}/unprocessed/7T/tfMRI*/LINKED_DATA/EYETRACKER/*_eyetrack.asc` (configurable root); symlink intake + `_intake.json` (detected geometry, eye(s), rate, expected/found TR count); record `eyetrack_summary.csv` as QA priors only.
- **Parse:** `pm.gaze.from_asc(path, patterns=[{'pattern': r'TRIALID\s+(?P<tr>\d+)','column':'tr'}])` with a **HCP** `pm.Experiment(...)`; auto-detect mono/bino and `DISPLAY_COORDS` from the header. Recompute saccades via `pm.events.ivt` on the unfiltered dva trace (don't trust firmware events).
- **Align:** `TRIALID`→TR; **Theil-Sen/RANSAC** fit `eltime ≈ a + 1000ms·tr` to survive dropped/duplicate markers (flag if slope off by >5 ms); clip to `[TRIALID₁, TRIALID_N)`; cross-check against summary `TRonset/TRcount`; annotate clip/REST/validation from `segments.py`.
- **Clean (replaces the crashed `cili` interp):** union(EyeLink EBLINK, `hedfpy` blink) → pad (+100/+150 ms) → linear interp (<250 ms gaps, NaN beyond) → **per-clip median recenter + low-freq detrend** (HCP is uncalibrated/drifty) → `pm.gaze.pix2deg()` (HCP geometry) → optional SG/Butterworth; pupil via `hedfpy.HDFEyeOperator` bandpass. Post-hoc affine recalibration against C̄ deferred to validation.
- **QA → `usability_table.tsv`** (the contract defining the deepMReye LSO split). Per subject×run on non-rest TRs: `valid_fraction ≥ 0.70`, `interpolated_fraction ≤ 0.30`, `on_screen_fraction ≥ 0.85`, clock-fit ok, and the discriminating metric **`corr_to_normative` ≥ 0.5** (vs Stage-C C̄, x/y separately). 3-tier label: **GOOD** (deepMReye training), **USABLE-WITH-CARE** (validation only), **UNUSABLE** (→ Stage B).
- **Output:** 1 kHz cleaned trace + events (`physio`/`physioevents`) and the **1 Hz TR-aligned regressor matrix** (`desc-gaze1Hz`: `gaze_x/y_dva`, `gaze_speed`, `saccade_rate`, `blink_fraction`, `pupil_mean/deriv`, `valid_fraction`, `segment`) — the drop-in Stage-D input.

---

## Stage B — deepMReye (`deepmreye.py`, isolated env/container)

- **Input:** unprocessed VOLUME EPI (`{sj}/.../tfMRI_MOVIE{N}_{AP,PA}/..._tfMRI_MOVIE{N}_{dir}.nii.gz`). Rigid realign first (keep orbits, save 6-DOF for Stage D nuisance); **no** MNI warp (deepMReye does its own ANTs coreg).
- **Preprocess:** `preprocess.get_masks()` → `preprocess.run_participant(..., as_pickle=True)` per run; **QC every `plot_subject_report`** (ANTs at 7T oblique is the fragile step — fall back to `_SBRef` moving image / hand-tuned transform). 
- **Labels:** convert Stage-A GOOD traces (in **dva**, screen-centered) to deepMReye's `[n_TR, 10, 2]` (10 evenly-spaced sub-TR samples/TR; blink/loss → NaN, which the generators skip); `preprocess.save_data(..., center_labels=True)`.
- **Train:** within-dataset **leave-subjects-out** (group = subject; runs stay together) via `data_generator.create_leaveoneout_generators` (or 5-fold `create_cv_generators`); `train.train_model` with `model_opts.get_opts()` defaults (`inner_timesteps=10`, `lr=2e-5`, 25 epochs). Run **pretrained weights** (`osf.io/mrhk9`) first as a free baseline; from-scratch/fine-tune is the principal pipeline. Report a **learning curve** (accuracy vs #training subjects) given the possibly small A+ pool.
- **Predict + uncertainty:** held-out fold for GOOD subjects (never own fold); ensemble of folds for no-EyeLink subjects; keep the per-TR **predicted-error (PE)** as the confidence channel. Output `*_recording-deepmreye_physio.tsv.gz` (+ uncertainty) at 1 Hz.
- **Evaluate (V1):** median Euclidean error (dva) + per-movie Pearson r_x/r_y vs held-out A+ (target ≈ 2–3°, r ≈ 0.84–0.89); verify PE↔true-error calibration; **beat the center-bias and static-C̄ baselines**. *deepMReye recovers slow gaze/drift, not saccades.*
- **GO/NO-GO #2 (smoke test):** ~5 GOOD subjects, leave-one-out, held-out r > ~0.6 / EE < ~4°.

---

## Stage C — Offline replication + normative trace (`offline.py`)

- **Salvage** sub-005/sub-010 run-1 (mark `partial`); renumber offline runs to BIDS `run-1..4`; map run→movie (offline run-0..3 = MOVIE1..4 **Pre** versions per `which_movie=run`) and **verify which version HCP actually used** (Pre vs Post).
- **Parse** binocular `.asc` with `pymovements`+`hedfpy`; eye policy = better-quality eye or **cyclopean mean** (record which); blink interp; `pix2deg` with **offline** geometry (validated vs `!CAL`).
- **Align to the movie file** via the exptools2 `start_type-stim_..._phase-1` onset; trim the 24 s pre/post fixation; resample to the 1 Hz movie-second grid; audit dropped frames via `nr_frames` in `_log.txt`.
- **Prove HCP↔offline alignment (gate):** repeated-validation-clip lag test — A+ vs C̄ ISC must peak at lag 0 (±1 TR). Owned here; gates all cross-cohort metrics.
- **Build C̄:** per-movie robust group trace (median across 21 subjects) + inter-subject dispersion, at native and 1 Hz. Compute the **C-vs-C̄ stimulus-drivenness ceiling** (leave-one-subject-out) — every X-vs-C̄ number is reported relative to it.
- **Regenerate** the broken offline `events.tsv` + `dataset_description.json`/`participants.tsv` into `data/processed/`. C̄ serves as Stage-A's `corr_to_normative` target and a Stage-D stimulus prior — **not** as a per-subject HCP fill-in.

---

## Stage D — fMRI analyses (`validate.py`, `nuisance.py`, `encoding.py`)

Everything flows through the **canonical 1 Hz per-movie grid** (`segments.py`) and the validation matrix.

- **Aim 1 — Resource + method validation (first; the deliverable).** Metrics on the shared grid, x/y separately, movie-content TRs only: per-TR r, median Euclidean error, per-movie 2D gaze-density similarity (CC/KL/SIM/EMD), gaze ISC; **mandatory baselines**: center-bias, static-C̄, pretrained-only deepMReye. **Decision cascade** for the released per-subject×run trace: Tier 1 A+ (`eyelink_inscanner`) → Tier 2 B (`deepmreye`) → Tier 3 hybrid/drift-corrected → forbid silent Tier 4 (release `missing`, not a center-bias fake). Release a **BIDS BEP020 derivative** with per-TR `source` + `quality` + `segment` + sidecar provenance (pipeline version, deepMReye model hash, QA thresholds). Offline C̄ released as a separate reference derivative.
- **Aim 2 — Eye-movement confounds.** TR regressors (gaze x/y, speed, saccade-rate, blink, pupil — from A/C where available; coarse B velocity proxy for B-only subjects, validated against true saccade rate on A+). Quantify ΔISC / Δconnectivity / Δencoding with vs without eye-motion regression on CIFTI grayordinates; localize confounded regions (early visual, MT, FEF). Pupil only within-run z-scored (cross-source incomparable; deepMReye has none).
- **Aim 3 — Spatial-attention encoding/decoding (v2 / second paper).** Encoding: gaze-contingent retinal input → visual cortex BOLD (pRF via `prfpy`). Decoding: predict gaze x/y from cortical BOLD (banded ridge, cross-validated), comparing the 3 trace sources as a further validation. **Circularity firewall:** B is derived from the subject's own EPI — prefer A+ subjects for primary Aim-3; use the idiosyncratic (subject−C̄) gaze component to dissociate gaze from stimulus content.

---

## Risk register & sequencing (go/no-go gates)

| # | Risk | When / gate |
|---|---|---|
| R1 | deepMReye eyeball FOV/coverage at HCP 7T (novel) | **Wk1 GO/NO-GO #1** — ~10 EPIs; <~60% coverage → descope B |
| R6 | TF2/CUDA env clash with analysis stack | Wk1 — stand up isolated deepMReye env/container; run pretrained on one EPI |
| R8 | mono/bino + units/coordinate inconsistency | Wk1–2 — header auto-detect; geometry round-trip test |
| R4 | offline↔scanner movie-timeline mismatch | **Wk2** — validation-clip lag test passes |
| R9 | cili→pymovements silent regression | Wk2 — cross-check old vs new on 2–3 runs |
| R2 | HCP ET uncalibrated/drifty (biases A+ labels) | Wk2–3 — drift decomposition; max-drift label gate |
| R3 | <50% usable shrinks training pool | **Wk3 GO/NO-GO #2** — A+ yield + smoke test; else pretrained-only B |
| R10 | center-bias inflates apparent accuracy | every metric — report gain over center/C̄ |
| R5 | gaze↔stimulus collinearity / B circularity | Stage-D design — firewall via `source` label |
| R7 | deepMReye can't resolve saccades/blinks | Stage-D Aim 2 — capability matrix per source |

**Parallelism:** Stage A (parse) ∥ Stage C (parse) once `geometry`/`gaze`/`segments` exist; Stage B preprocessing (CPU, all subjects) ∥ Stage A; Stage B training waits on Stage A QA.

**MVP path (shortest route to a first validated trace + one fMRI result):** Gate-0 triage → minimal Stage A on ~10–20 high-`eyefrac` subjects (Parquet only, skip BIDS export) → Stage C salvage + C̄ + ceiling → Stage B smoke→small LSO → **V1 error vs A+, vs center-bias, vs C̄ ceiling** → Aim 2's cleanest claim (ΔISC in early visual cortex after gaze/saccade/blink regression on EyeLink-good runs). v2 = DataLad, full BEP020 release, Aim 3, full validation matrix.

---

## Verification

- **Quality gate:** `just check` (ruff + pyrefly + pytest + `marimo check --strict`) green; pre-commit installed. Per `04-testing`, `src/hcpet` ≥80% coverage with synthetic fixtures.
- **Units contract:** `tests/test_geometry.py` — fixation→(0,0) dva in both cohorts + deepMReye-label round-trip.
- **Pipeline:** `just pipeline-dry` (Snakemake DAG) then `just pipeline`; CI runs the DAG on a tiny synthetic dataset.
- **Stage gates:** deepMReye `plot_subject_report` HTMLs show eye-on-eyeball; validation-clip lag test peaks at lag 0; `usability_table.tsv` A+ count meets the LSO floor.
- **Science checks:** B-vs-held-out-A+ median error ≈ 2–3° and beats center-bias + static-C̄; A+/B-vs-C̄ ISC reported against the C-vs-C̄ ceiling; released BIDS derivative passes `bids-validator` (v2) and round-trips through `io.py`.
- **Reproducibility:** a clean checkout + `just sync && just check && just pipeline` reproduces the derivative (seeded), per principle 1.
