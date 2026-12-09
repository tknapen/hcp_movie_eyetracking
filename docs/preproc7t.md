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

(filled in as the run completes)
