# HCP 7T movie EPIs: realignment + topup before deepMReye

**Status (2026-12-08):** built and run overnight on the PI's instruction (2026-12-08, "rerun the
entire pipeline with the fixed (moco and topup) inputs"). Results and numbers: the
"Results" section below and `results/dashboard/dash_preproc7t.html`.

## Why

Until 2026-12-08 every deepMReye box in this project (`stageB_all`, `stageB_all_syn`,
`stageB_all_v050`, the PA topup salvage) was cut from the **raw unprocessed** HCP 7T EPIs: no
head-motion correction and, apart from the 2026-12 PA topup experiment, no distortion
correction. Matthias suspected it; the work symlinks under `stageB_all_v050/.work/` point at
`unprocessed/7T/.../*.nii.gz`, and nothing in the repo computes head motion.

deepMReye's own preprocessing registers the run's **mean** image to its eye template and
applies that one transform to every volume, so head motion within a run moves the eyeballs
through the fixed box. A 40-run pilot (fold-0 held-out runs, mcflirt to the SBRef;
`data/generated/moco_pilot/pilot.jsonl`) measured:

| | AP | PA |
|---|---|---|
| median FD (mm) | 0.21 | 0.14 |
| max translation, median run (mm) | 1.13 | 0.74 |
| max rotation, median run (deg) | 1.1 | 0.68 |
| eyeball tSNR raw -> realigned (median) | 13.3 -> 17.7 | 11.9 -> 14.4 |

Realignment raised eyeball tSNR in 40/40 runs (median x1.36, p 1.8e-12; x2.0 at the 90th
percentile, runs with 3+ mm / 4+ deg excursions). Part of the typical gain is interpolation
smoothing (frame-to-frame tSNR x1.29, non-eye tissue x1.30), but the gain tracks motion
(rho 0.62 with max translation) and the six motion parameters explain a median R^2 of
0.58 (AP) / 0.42 (PA) of the eyeball mean signal, up to 0.93. Within subject the PA/AP
eyeball tSNR ratio stays at 0.73 raw / 0.68 realigned: the PA deficit is not motion.

## What (workflow/preproc7t/Snakefile)

HCP's own recipe (`TopupPreprocessingAll.sh` + `OneStepResampling.sh`), kept in native space:
no MNI warp and no brain mask, because the orbits must survive.

Per **session** (the SE pair is copied into both movie folders: MOVIE1_AP + MOVIE2_PA,
MOVIE3_PA + MOVIE4_AP; runs are grouped by the md5 of the pair, 374 sessions, 351 with both
encodings) — `scripts/preproc7t/topup_session.sh`:

* merge the 3 AP then the 3 PA SE volumes; acqparams `0 -1 0 TRT` / `0 1 0 TRT`;
* topup with FSL's `b02b0_7T.cnf`, writing per-volume warps (`--dfout`), rigid matrices
  (`--rbmout`) and Jacobians (`--jacout`).

Per **run** — `moco_run.sh`, `resample_run.sh`:

1. `mcflirt -reffile SBRef -mats -plots`: every volume to the run's single-band reference
   (same gradient-echo contrast, acquired just before the run).
2. `flirt -dof 6 -interp spline` SBRef -> the first SE volume of the **same** phase
   encoding (both distorted alike, so a rigid fit is enough).
3. `convert_xfm -concat rbm_k sbref2se`, then `convertwarp --rel --premat --warp1=warp_k`:
   one static warp SBRef -> undistorted SE space (k = that SE volume's index in topup).
4. Per volume, the equivalent of `applywarp --rel --interp=spline --premat=MAT_t -w static`:
   motion, SBRef->SE and topup composed into **one** interpolation, then x Jacobian_k (intensity
   correction for the stretched/compressed voxels). `resample_series.py` does this in memory
   with scipy's cubic B-spline (r = 0.999997 against FSL's applywarp, about half the time).
5. deepMReye 0.5.0 `run_participant` on the result (`extract_box.py`) ->
   `data/generated/stageB_all_mcsdc/mask_<run>.p` + `report_<run>.html`, same names as before.

Kept per run under `data/generated/preproc7t/runs/<run>/`: `motion.par`, the mcflirt matrices
(tar), `sbref2se.mat`, the static warp, the Jacobian, the SBRef before/after correction and the
corrected mean. The 4D corrected series (~5 GB float32) lives on local scratch only until its
box is cut.

QC (`qc_session.py`, `qc_report.py` -> `dash_preproc7t.html`): motion per run; per session the
residual AP vs PA offset (6-dof flirt, mean displacement over the head) rigid-only vs after
topup, and topup's own SE consistency; eye/brain signal ratio per encoding; every deepMReye
report linked.

### Running it: memory decides the speed, not cores

```
uv run snakemake -s workflow/preproc7t/Snakefile --cores 70 \
    --resources mem_gb=600 pre_mem_gb=200 --keep-going --rerun-incomplete --config subset=cv
```

Each job reserves its measured peak RSS (`configs/preproc7t.yaml`, measured 2026-12-09):

| step | peak RSS | wall time on a loaded node |
|---|---|---|
| topup | 0.6 GB | about 25 min, single-threaded |
| mcflirt | 15.5 GB | about 6 min |
| resample | 7.9 GB | about 9.5 min |
| deepMReye extraction, stock | 66.7 GB | 341 s at 8 ITK threads, 439 s at 4 |
| deepMReye extraction, chunked (used) | 22.2 GB | 416 s at 4 threads |

The resampled 4D series (5.3 GB float32) waits on `/scratch` until its box is cut. That is
3.4 TB if extraction falls behind, against 2.9 TB of disk.

Two lessons from the first full run on 2026-12-09:

* **Big jobs need their own pool.** With a single memory pool, Snakemake never ran an
  extraction in 4.5 h: freed memory always went to the next 10–16 GB job first.
  `pre_mem_gb` caps topup, moco and resample (and qc) so that extraction always has room. Before that fix, topup had also starved: ranked below moco, with 6 GB reserved.
* **Interrupting the workflow is not free.** A shutdown can catch a resample job after its
  cleanup deleted `mcf.mat/` but before Snakemake recorded it as complete.
  `resample_run.sh` now restores the matrices from `runs/<run>/mcf_mats.tar.gz`. Likewise
  `moco_run.sh` removes a stale `mcf.mat/`, because mcflirt would otherwise write to `mcf.mat+/`.

`/` and `/tmp` on this node are tmpfs (RAM): keep `mem_gb` below what is actually free.

### Chunked extraction: same boxes, a third of the memory

After each of its three registrations, deepMReye resamples the whole series with
`ants.apply_transforms(imagetype=3)`. ANTsPy clones the moving 4D to float64 twice (input and
output buffer) and writes a float64 output, which comes to 67 GB for a 921-volume 7T run.
`antsApplyTransforms -e 3` resamples every volume independently. So `extract_box.py` makes the
same call 100 volumes at a time (`HCPET_DME_CHUNK`), reassembles the series with the first
chunk's header and then runs deepMReye's own `run_participant` unchanged.

Verified 2026-12-09 on a 100-volume run (chunk size 30, so the short last chunk is covered too):

* Single-threaded with a fixed `ANTS_RANDOM_SEED`, the chunked box is **bit-identical** to the
  stock box.
* Stock deepMReye is not reproducible with multithreaded ANTs. Two stock runs give
  r = 0.9971, and stock against chunked gives 0.9960–0.9969, so chunking adds nothing beyond
  that.

The first 32 CV boxes were cut by the stock path, the rest by the chunked one.

## Decisions taken without the PI (2026-12-08, overnight; all in decisions_to_review)

* **Motion target = SBRef, then SBRef -> same-PE SE** (PI-approved "two-step via SBRef" over
  mcflirt directly to the SE: the SE is a spin-echo with different contrast).
* **Pad, not crop, for topup's subsampling.** 85 slices is odd; `b02b0_7T.cnf` subsamples by 2.
  HCP drops the bottom slice, which here is orbit tissue. We add one copy of the top
  (superior) slice and crop the outputs back.
* **TRT 0.0413 s** (0.32 ms effective echo spacing x 129 lines, HCP 7T fMRI/SE protocol). The
  displacement in voxels does not depend on it when SE and BOLD share the echo spacing (they
  do); it only scales the field in Hz and so topup's regularisation weight. The old PA
  experiment used 0.0208.
* **Spline interpolation** (HCP's choice; less smoothing than trilinear).
* **Jacobian modulation applied.** deepMReye's normalisation z-scores each voxel over time and
  then each TR, so a static per-voxel scale cancels; it is kept for fidelity of the means.
* **Scope:** all 725 movie runs; the 650 the CV uses first.
* **Run eligibility unchanged in kind:** regqa's placement gate rerun on the new boxes (arm
  `mcsdc`); the CV uses the frozen folds of `gm_cv` (`build_gm_cv.py --box-arm mcsdc
  --folds-from`), so old and new results pair subject by subject.
* **Evaluation:** PI choice "adopt it, just rerun the CV": stage 2b's recipe (R, lr 6e-5) on
  the new boxes, no head-to-head rule; `compare_gm_boxsets.py` reports the paired change.

## Results

### Preprocessing (2026-12-09/10, all 725 runs)

All 725 movie runs (374 sessions) went through and every run has a box; the final runs
(chain d) had no failed job, in the CV pass or the non-CV pass. The CV's 650 runs took
16:28 -> 22:52 on 70 cores with chunked extraction; the other 75 were done at 00:37. Tables: `data/generated/preproc7t/qc_{runs,sessions}.tsv`,
dashboard `results/dashboard/dash_preproc7t.html` (with every deepMReye report).

| | AP (363 runs) | PA (362 runs) |
|---|---|---|
| FD, median of run means (mm) | 0.16 | 0.14 |
| FD, 95th percentile of run means (mm) | 0.36 | 0.29 |
| runs with a peak translation > 3 mm | 19 | 12 |
| eye / superior-brain intensity, median run mean | 1.03 | 0.71 |

Topup, on the 351 sessions with both an AP and a PA run (the other 23 have only one encoding):

| AP vs PA SBRef | rigid only | topup-corrected |
|---|---|---|
| residual displacement, median (mm) | 0.95 | 0.29 |
| residual displacement, 90th percentile (mm) | 1.85 | 0.44 |
| head correlation, median | 0.60 | 0.73 |

The residual fell in 99.1 % of sessions and the head correlation rose in 98.9 %. The eye-surround
correlation barely moves (0.23 -> 0.25, up in 51 %), as expected: PA loses eye signal (the
intensity ratio above), and topup cannot restore dephased signal. This replicates the pilot
on the whole cohort and is the physical side of the PA deficit (decisions_to_review ★★23).

regqa placement on the new boxes (arm `mcsdc`): AP 326/326 CV boxes placed, PA 308/324
(95 %); 0 degenerate. That is level with the re-registered raw boxes (AP 99.7 %, PA 94.5 %).

**Zero-filled eye voxels.** `resample_series.py` fills samples outside the acquired slab with 0,
as applywarp does. Where motion or the topup warp moves an eye voxel past the inferior edge of
the slab, that voxel is 0 in some volumes. The raw boxes never had this, because deepMReye
moves the whole series with one transform. Median share of in-mask voxels affected: AP 1.6 %,
PA 0.6 %; median share of all in-mask voxel-volumes that are zero: AP 0.29 %, PA 0.11 %; worst
run 5.5 %. It tracks motion (Spearman 0.41 with the peak translation). deepMReye's
normalisation treats zeros as missing (NaN, then 0 after the z-score), which is the right
handling for samples that were never acquired; so it is left as is.

### deepMReye on the new boxes (stage 2b's recipe, seed 0; 2026-12-10)

R at lr 6e-5, the 5 frozen folds, scored on the outer test runs (GOOD pool, movie-content TRs,
per subject the Fisher mean over runs). `compare_gm_boxsets.py` pairs the raw-box model
(`gm_cv:A_all_R_lr6e-5`) with its twin on the new boxes, on the 191 runs that both box sets
score (76 subjects). Table: `data/generated/gm_cv_mcsdc/scores/boxset_compare.tsv`; dashboards
`dash_gm_cv_mcsdc.html` (scores) and `dash_gm_loss.html` (loss curves).

| r with own gaze, median | raw boxes | realigned + topup | paired Δ [95 % CI] | p | subjects better |
|---|---|---|---|---|---|
| all (76) | 0.695 | 0.720 | +0.022 [+0.016, +0.029] | 1e-6 | 59 |
| AP (61) | 0.779 | 0.781 | +0.004 [−0.004, +0.017] | 0.08 | 33 |
| PA (70) | 0.641 | 0.672 | +0.032 [+0.017, +0.046] | 6e-7 | 54 |

| gain over the median-as-prediction null | raw boxes | realigned + topup |
|---|---|---|
| all | +0.001 (p 0.51) | **+0.030 (p 0.057)** |
| AP | +0.080 (p 2e-6) | +0.082 (p 8e-9) |
| PA | −0.059 (p 2e-8) | −0.032 (p 0.002) |

| vs production (fair subjects) | raw boxes | realigned + topup |
|---|---|---|
| all (28) | −0.029 (p 0.001) | −0.022 (p 0.074) |
| AP (24) | −0.025 (p 0.014) | −0.018 (p 0.25) |
| PA (25) | −0.046 (p 0.0004) | −0.021 (p 0.03) |

**Seed 1** (a different 5-fold split of the same subjects; `scores/boxset_compare_seed1.tsv`):

| seed 1, r with own gaze | raw boxes | realigned + topup | paired Δ [95 % CI] | p | better |
|---|---|---|---|---|---|
| all (76) | 0.710 | 0.724 | +0.009 [+0.000, +0.016] | 0.006 | 48 |
| AP (61) | 0.779 | 0.784 | −0.004 [−0.012, +0.003] | 0.34 | 27 |
| PA (70) | 0.647 | 0.670 | +0.020 [+0.007, +0.038] | 0.0004 | 48 |

| new boxes, vs the null and production | seed 1 | seeds 0–1 averaged (pre-registered) | two-seed ensemble (exploratory) |
|---|---|---|---|
| all, vs null | +0.034 (p 0.065) | **+0.034 (p 0.057)** | +0.037 (p 0.026, 48/76) |
| AP, vs null | +0.084 (p 2e-8) | +0.083 (p 1e-8) | +0.086 (55/61) |
| PA, vs null | −0.032 (p 0.0008) | −0.032 (p 0.001) | −0.027 (26/70) |
| all, vs production (28) | | −0.025 (p 0.04) | |

Seed 1's raw-box model scored higher than seed 0's (0.710 vs 0.695), so its paired gain is
smaller; the two new-box models agree (0.720, 0.724). The ensemble averages each subject's two
held-out predictions (`scripts/score_gm_ensemble.py --cv-dir data/generated/gm_cv_mcsdc`); it
gains +0.006 over the single seeds in 76 of 76 subjects.

* **The gain is PA's.** Realignment + topup lift PA by +0.032 and leave AP where it was. It halves
  PA's deficit against the null (−0.059 -> −0.032) but does not close it. That fits the QC:
  topup restores geometry, not the dephased eye signal.
* **Against the null the model now just misses the pre-registered bar** (p < 0.05): +0.030 at
  p = 0.057, where the raw boxes gave +0.001. **Seed 1 (2026-12-10) replicates it** (table below).
  The pre-registered primary, both seeds averaged per subject: **+0.034 [+0.003, +0.044],
  p = 0.057, a miss.** The same p as seed 0 is a coincidence: both have rank sum W = 1095.
* **Per-encoding models (stage 2d rerun, fold 0) still miss the pre-registered +0.03 over the
  pooled model.** The PA fine-tune gains +0.020 (12/12 subjects). Each encoding now gains about
  0.02-0.03 from a model of its own: the PA fine-tune beats its all-runs control by +0.034 (12/12),
  and AP-only beats pooled on AP by +0.029 (6/7). Models trained on one encoding still fail on the
  other although the geometry now matches. Details: `stageB_groupmedian.md`.
* **Fold 0's inner split shows the same picture from the start.** R's starting point (the
  pretrained weights with the y flip) scores 0.564 on the new boxes vs 0.439 on the raw ones
  (PA 0.407 vs 0.266), and its best checkpoint 0.710 vs 0.678.
* **The training loss** ends slightly lower on the new boxes (mean loss over the last 2k steps, over the
  5 folds 2.383 vs 2.409); the curves have the same shape.
* **The `pretrained` baseline is uninformative here.** It runs the stock weights without the y
  flip, so its vertical prediction has the wrong sign (r 0.135 -> 0.139, n.s.).

Two incidents on the way, both fixed:
* Fold 4 failed to start at 03:13 after 4 h of training (`pixi`: getcwd ENOENT, most likely an
  NFS remount under the pipeline's working directory). `train_one` now re-enters the project by
  its absolute path; resumed at 03:17, folds 0-3 skipped by fingerprint.
* Scoring stopped on subject 192439 (fold −1 = never held out in the frozen folds): their MOVIE3_PA
  run passes placement only on the new boxes. They train in every fold; `build_gm_cv.py` and
  `score_gm_cv.py` now drop fold −1 rows from the test runs.
