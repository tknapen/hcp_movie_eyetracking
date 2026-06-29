# Stage B — deepMReye gaze recovery: development plan

**Date:** 2026-06-27 · **Module:** `src/hcpet/deepmreye.py` · **Rule:** `workflow/rules/stage_b.smk`
**Status of dependencies:** Stage A produces cleaned per-subject gaze in **dva** (screen-centred, +y up,
48 px/deg HCP geometry) at native 1 kHz + a 1 Hz TR grid; the 3-tier usability table (GOOD / USABLE /
UNUSABLE) is in progress and will define the leave-subjects-out (LSO) split. Gate-0 #1 (cheap FOV bbox
pre-filter) passed 100 % (1450/1450 files). The **authoritative** eye-on-eyeball QC is still pending —
it is the first real GO/NO-GO of this plan.

This plan is grounded in the **current** deepMReye/bidsMReye source (deepmreye 0.3, 2025-04-07;
bidsmreye 0.5.0, 2024-08-12), not the stale README. Section 0 records the verified API/version facts so
the rest of the plan is concrete; Sections 1–9 are the dependency-ordered build; Section 10 is the risk
register and the NOW-vs-WAIT parallelism split.

---

## 0. Verified deepMReye facts (build against these, not the README)

| Fact | Value (source: current `main` of DeepMReye/DeepMReye + bidsMReye + PyPI + Frey et al. 2021) |
|---|---|
| Package / version | `pip install deepmreye` → **0.3**; packaging is `pyproject.toml`/hatchling (no `setup.py`/`setup.cfg`). |
| Python | `>=3.9,<3.12` — **3.12+ is unsupported**. The scaffolded pixi feature pins `python=3.10.*` ✓. |
| TensorFlow / Keras | **`tensorflow==2.15.0`** (bundles **Keras 2.15**, i.e. Keras 2.x — *not* Keras 3). README's TF-2.2/numpy-1.19 text is **stale**. |
| numpy | TF 2.15 requires **numpy < 2.0** → hard clash with the analysis env (`numpy>=2.1`). This *is* the reason the envs must never co-exist (R6). |
| CUDA / cuDNN | For TF 2.15 the matching stack is **CUDA 12.2 / cuDNN 8.9** (README's 11.2/8.1.0 is stale). GPU optional but wanted for training. |
| antspyx | Heavy CPU dep; the registration engine. bidsMReye pins **`antspyx<0.5`**; main source of install friction. |
| Containers | Docker `deepmreye/deepmreye` (JupyterLab) and **`cpplab/bidsmreye:latest`** (BIDS-app). No first-party Apptainer image → build with `apptainer build foo.sif docker://...`. |
| Pretrained weights | OSF **`osf.io/mrhk9`**. Filenames incl. `dataset_1to5.h5`, **`dataset_1to6.h5`** (bidsMReye default generalization model), **`dataset_5_free_viewing.h5`** (closest regime to movie-watching). |
| `preprocess.get_masks(data_path="")` | → 7-tuple `(eyemask_small, eyemask_big, dme_template, mask, x_edges, y_edges, z_edges)`. Masks ship in the package (`deepmreye/masks/`); auto-download from GitHub raw if missing. Call **once**, reuse. |
| `preprocess.run_participant(fp_func, dme_template, eyemask_big, eyemask_small, x_edges, y_edges, z_edges, replace_with=0, transforms=None, save_path=None, as_pickle=True)` | Reads the 4D EPI via `ants.image_read`, registers to the template (`ants.registration` over masks `[None, eyemask_big, eyemask_small]`, transforms `["Affine","Affine","SyNAggro"]`, metric `"GC"`), cuts the eye box. Writes **`mask_<base>.p`** (pickle, shape `(X,Y,Z,t)`) + **`report_<base>.html`** (QC) into the func folder / `save_path`. Returns `(masked_eye, transformation_statistics)`. `transforms=` lets you **reuse a precomputed transform** (the SBRef fallback hook). |
| `preprocess.normalize_img(img, mad_time=False, standardize_tr=True, std_cut_after=5)` | z-scores across time + per-TR, clips ±5 SD. Applied before `save_data`. |
| `preprocess.save_data(participant, participant_data, participant_labels, participant_ids, processed_data, center_labels=False)` | Concatenates a participant's runs, transposes data→`(t,X,Y,Z)`, labels→`(t,10,2)`, writes **one `.npz` per participant** (keys `data_{i}/label_{i}/identifier_{i}`). **The `.npz`, not the `.p`, is what training consumes.** `center_labels=True` subtracts the per-participant `nanmedian` gaze. |
| Label tensor | **`[n_TR, 10, 2]`** in **dva**: 10 sub-TR samples (`inner_timesteps`), last axis `[x, y]`, centred on 0. Missing/blink → **NaN** (TRs with any NaN are dropped in train + eval). |
| **Sign convention** | Column 0 = horizontal, 1 = vertical; **the exact x/y sign of the distributed pretrained models is NOT documented** (the example even does `label[...,1] *= -1`). → **must be calibrated empirically** (see B2/B4). This is the biggest label-correctness risk. |
| Generators (module = **`deepmreye.util.data_generator`**, *not* `deepmreye.train`) | `create_cv_generators(dataset, num_cvs=5, **a)` (k-fold over subjects *within one dir*), `create_leaveoneout_generators(datasets, training_subset=None, **a)` (LOO *across dirs*), `create_holdout_generators(datasets, train_split=0.6, **a)`. Each "bundle" is an 8-tuple `(train_gen, test_gen, single_test_gens, single_test_names, single_train_gens, single_train_names, full_test_list, full_train_list)`. |
| `train.train_model(dataset, generators, opts, clear_graph=True, save=False, model_path="./", models=None, return_untrained=False, verbose=0)` | → `(model, model_inference)`. `save=True` → `modelinference_{dataset}.h5`. `return_untrained=True` builds the architecture so you can `model.load_weights("dataset_1to6.h5")` (the pretrained-init / baseline path). |
| `model_opts.get_opts()` defaults | `kernel=3, lr=2e-5, filters=32, depth=4, dropout_rate=0.1, inner_timesteps=10, loss_euclidean=1, loss_confidence=0.1, epochs=25, steps_per_epoch=1500, batch_size=8, mc_dropout=False, rotation_x/y/z=5, shift=4, zoom=0.15`. **Opts key is `lr`** (config `deepmreye.yaml: learning_rate` maps to `lr`). |
| Inference | **No `predict()` function** — call `model_inference.predict(X)` → `(pred_y [n_TR,10,2], euc_pred [n_TR,10])`. `euc_pred` is the **learned per-sub-TR euclidean error = the predicted-error (PE) / confidence channel** (trained via `loss_confidence`). Confirmed. |
| Evaluation | `train.evaluate_model(...)` → `(evaluation, scores)`; `util.get_model_scores`→`quantify_predictions`→`calculate_scores` drop NaN TRs, aggregate the 10 sub-TRs by **median**, report Pearson r (X/Y/mean), R², euclidean error mean/median/std (degrees). `percentile_cut=80` keeps the 80 % lowest-`euc_pred` TRs → the "Refined" rows. |
| Paper accuracy (the bar) | Across-dataset held-out **median r ≈ 0.84, R² ≈ 0.59, EE ≈ 2.78°** at the 80 % most-reliable cut. Matches the PLAN targets (2–3°, r 0.84–0.89). No 7T-specific number found → treat 7T as empirical. |

**bidsMReye** (`cpplab/bidsmreye`, CLI `bidsmreye <bids> <out> participant prepare|generalize|all|qc`) does
eyeball extraction + pretrained generalization + a QC report from a container with **zero env setup**, but
it **only runs pretrained models** (default `dataset_1to6`) — it cannot do our custom LSO fine-tuning. So we
use bidsMReye for the fast de-risking paths (GO/NO-GO #1 QC, pretrained-only baseline) and the `deepmreye`
**library** (via the pixi feature) for everything custom.

---

## 1. Environment (B0) — isolated TF2/CUDA, never co-imported

**Recommendation: the pixi `deepmreye` feature is the primary environment; an Apptainer container is the
HPC/SLURM execution path and the resolution-failure fallback.** Rationale: the pixi feature is already
scaffolded in `pyproject.toml` (`[tool.pixi.feature.deepmreye]`, one manifest / two environments — the
lab-canonical shape, `01-environments.md`), gives the full library API, and is reproducible from
`pixi.lock`. The container exists for two reasons: (a) `06-pipelines.md` mandates `conda:`/`container:`
directives on Snakemake rules for HPC portability, and pixi feature-envs are not a Snakemake-native env
type; (b) it is the escape hatch if pixi cannot resolve `tensorflow==2.15.0 + antspyx<0.5 + CUDA 12` on the
GPU node.

**B0a. Pin the feature precisely** (edit `[tool.pixi.feature.deepmreye.*]`, then `pixi install`; never
hand-edit the lock):
- `python = "3.10.*"` (already) — must stay `<3.12`.
- pypi-deps: `deepmreye==0.3`, `antspyx<0.5`, and **pin `tensorflow==2.15.0`** explicitly (don't rely on the
  transitive pull), plus `keras<3.0.0` as a guard (the conflict bidsMReye pins against). Let TF pull `numpy<2`.
- `[tool.pixi.system-requirements]`: set `cuda = "12"` on the GPU node (commented out on laptops → CPU TF).
- Confirm the two environments never share a solve-group: `deepmreye = { features=["deepmreye"],
  no-default-feature = true }` (already set) — this is what keeps `numpy<2` (TF) away from `numpy>=2.1`
  (analysis). Validate by `pixi run -e deepmreye python -c "import numpy,tensorflow,deepmreye,ants"`.

**B0b. Build the Apptainer image** for HPC: `apptainer build containers/bidsmreye.sif
docker://cpplab/bidsmreye:latest` (for QC + pretrained-only) and/or `apptainer build
containers/deepmreye.sif docker://deepmreye/deepmreye` (for the library). Record the digest in the rule's
provenance.

**B0c. Invocation contract** (already documented in `CLAUDE.md` / module docstring):
- Local/dev: `pixi run -e deepmreye python -m hcpet.deepmreye <step> ...`.
- HPC: Snakemake rule carries `container: "containers/deepmreye.sif"` (or the bidsMReye `.sif` for the
  pretrained/QC rules). The module stays importable in the analysis env only for the nibabel-only FOV
  pre-filter (the heavy `import deepmreye`/`import ants` are lazy, inside the heavy functions).

**B0d. GPU vs CPU separation (load-bearing for parallelism).**
- **Preprocessing (`get_masks` + `run_participant`) is pure CPU** (antspyx/ANTs). It is embarrassingly
  parallel across all 725 runs, needs no GPU and no Stage-A output → **can start NOW** (see §10).
- **Training + inference want GPU** (CPU works but ~10–50× slower). These wait on the Stage-A GOOD split.
- Encode this in two Snakemake rules with different `resources:` (preprocess: many CPU jobs, no GPU;
  train: 1 GPU job) so the cluster schedules them independently.

---

## 2. GO/NO-GO #1 — authoritative eyeball/registration QC (B1)

**This is the real Gate-0 #1.** The bbox pre-filter only proved the *acquired slab* reaches the orbits; this
step proves the eye template **lands on real eyeball voxels** with usable signal at 7T oblique.

**B1a. Sample ~10 EPIs spanning subjects and AP/PA.** *Note: encoding direction is confounded with movie
number* — MOVIE1/4 = AP, MOVIE2/3 = PA (verified on the data root). So "span AP/PA" = pick several subjects ×
all four movies (e.g. 3 subjects × MOVIE1–4 + 2 extra). Include at least one low-`eyefrac` subject and one
no-EyeLink subject (coverage must not depend on EyeLink quality).

**B1b. Run preprocessing + report.** Fastest path: bidsMReye container `bidsmreye <bids> <out> participant
prepare` (+ `qc`) on the 10 runs → eyeball extraction + QC HTML with no env build. In parallel, run the
library path (`get_masks` + `run_participant(..., as_pickle=True)` → `report_<base>.html`; deepMReye's
`analyse.plot_subject_report` / the per-run report HTML) to validate B0 end-to-end.

**B1c. What "eye on eyeball" looks like.** In `report_<base>.html`: the overlaid eye-mask box sits on **both
globes** (not on sinus/frontal lobe/bone), the extracted patch shows the **two dark spheres with a bright
lens/anterior chamber**, and the SyN warp has not collapsed the eyes. Eyeball voxels should show
gaze-locked intensity changes across time (the signal deepMReye reads). `transformation_statistics`
(returned by `run_participant`) gives a numeric registration-quality screen to triage which reports a human
must open.

**B1d. SBRef-as-ANTs-moving-image fallback (7T oblique).** Default registration uses the EPI temporal
median (low-SNR, distorted). If reports fail: register the high-SNR **`*_SBRef.nii.gz`** to `dme_template`
to estimate the affine+SyN transform, then `run_participant(epi, ..., transforms=<sbref_transform>)` to
**reuse** that transform when cutting eyeball voxels from the 4D EPI. (Wire-up: confirm the exact transform
object `run_participant` expects against `preprocess.register_to_eye_masks` source during implementation.)
The `*_SpinEchoFieldMap_{AP,PA}` files are present if a distortion-correction pre-step is ever needed, but
deepMReye does its own coreg — do **not** MNI-warp the input (PLAN: rigid realign only, keep orbits).

**B1e. Decision.** ≥ ~60 % of the 10 with clean eye-on-eyeball (qa: `min_subjects_with_coverage: 0.60`)
→ **GO**, scale preprocessing to all runs (B3). < 60 % even with the SBRef fallback → **descope to
pretrained-only B** (or drop Stage B). Record the verdict in `docs/gate0_report.md` (it explicitly lists
this as "still to run").

---

## 3. `preprocess_run` — ANTs coreg + eyeball extraction → pickle (B3)

**Depends on:** B0 (env), B1 (GO). **GPU:** no. **Stage-A dependency:** none → runs NOW for all 725 runs.

**B3a. Implement** `preprocess_run(epi_path, out_dir, *, use_sbref=True) -> Path` exactly as the docstring
TODO: call `get_masks()` **once** per process (cache the 7-tuple — it is identical for every run), then
`run_participant(fp_func=epi_path, dme_template, eyemask_big, eyemask_small, x_edges, y_edges, z_edges,
save_path=out_dir, as_pickle=True)`. When `use_sbref`, run the B1d SBRef transform-estimation first and pass
`transforms=`. Return the `mask_<base>.p` path; the `report_<base>.html` lands beside it.

**B3b. QC HTML per run** is produced automatically by `run_participant`. Add a thin
`viz`/`hcpet.deepmreye` helper that aggregates the per-run `transformation_statistics` into one
`data/processed/derivatives/stageB/preprocess/qc_summary.tsv` and flags runs whose registration metric is an
outlier for human review — we will not open 725 HTMLs by hand.

**B3c. Output layout:** `data/processed/derivatives/stageB/preprocess/sub-<id>/run-<i>/mask_<base>.p`
(+ `report_<base>.html`). These pickles are **reusable regardless of which subjects end up GOOD**, so
preprocess everyone up front.

---

## 4. `make_labels` — Stage-A GOOD dva → `[n_TR, 10, 2]` (B4)

**Depends on:** Stage-A usability table + GOOD **native** traces (1 kHz). **GPU:** no.

**B4a. Source the sub-TR samples from the native 1 kHz cleaned trace, not the 1 Hz grid.** deepMReye wants
10 samples *within* each TR; the 1 Hz grid has only one. So `make_labels(gaze_parquet, n_tr, *,
subtr_samples=10)` reads the native GOOD Parquet, and for each of the `n_tr` 1 s windows takes 10
evenly-spaced samples (100 ms spacing, e.g. via `np.linspace` indexing or a 10-bin mean) → `[n_tr, 10, 2]`.

**B4b. Units, sign, NaN — reuse the project contract.** Values are already in dva from
`hcpet.geometry` (+x right, **+y up**). Build the array directly from `gaze_x_dva`/`gaze_y_dva`; set
**NaN** for any sample inside a blink / tracking-loss / interpolated-beyond-threshold span (deepMReye drops
NaN TRs). Column 0 = x, column 1 = y.

**B4c. The +y-up sign question — resolve empirically, do not assume.** deepMReye's distributed-model x/y
sign is undocumented (Section 0). Procedure: (1) build labels in the project's native +y-up frame; (2) in
B2/B7 run the **pretrained `dataset_1to6` model** on a few GOOD subjects' preprocessed pickles and correlate
the prediction against the same subjects' A+ gaze, per axis; (3) if the y (or x) correlation is strongly
**negative**, the pretrained frame is sign-flipped vs ours → record a single `label_sign = (+1, ±1)`
constant in `configs/deepmreye.yaml` and apply it in `make_labels`. This must be **the same flip** the
geometry round-trip test asserts (`tests/test_geometry.py` already plans a "fixation → (0,0) dva +
deepMReye-label round-trip" guard — extend it with the resolved sign). For from-scratch training the sign is
internally consistent and only matters for interpreting/exporting predictions; for pretrained init/baseline
it is load-bearing.

**B4d. Output:** one label artifact per GOOD run (e.g. `..._labels.npy`, shape `[n_tr,10,2]`) next to its
pickle. Do **not** call `center_labels` here — that is a `save_data` flag (B5).

---

## 5. `build_dataset` — assemble per-subject `.npz` via `save_data` (B5)

**Gap to fill:** the current `deepmreye.py` has `preprocess_run` (per run) and `make_labels` (per run) but
**no assembly step**, while `train` expects a `dataset_dir` of `.npz` files. `save_data` operates
**per participant across runs**. Add a small helper (recommended signature):

`build_dataset(subjects: list[str], preprocess_dir: Path, labels_dir: Path, out_dir: Path, *,
center_labels: bool = True) -> Path`

For each subject: load that subject's run pickles (`normalize_img` each), pair with the run labels
(`make_labels` output), then `preprocess.save_data(participant=sub, participant_data=[...],
participant_labels=[...], participant_ids=[...], processed_data=out_dir, center_labels=center_labels)` →
`out_dir/<sub>.npz`. `center_labels=True` (removes per-subject gaze offset — HCP is uncalibrated/drifty, so
this matters; PLAN R2). One `.npz` per subject = the LSO grouping unit (a subject's 4 runs stay together
automatically). Returns `out_dir`. **Depends on:** B3 (pickles) + B4 (labels) for the GOOD subjects.

---

## 6. `train` — leave-subjects-out, pretrained baseline first (B6)

**Depends on:** B5 (GOOD `.npz` dir) + Stage-A usability table (the GOOD list). **GPU:** yes.

**B6a. Map the config strategy to the real generator calls.** Because each subject is one `.npz`,
grouped-by-subject CV is `create_cv_generators(dataset_dir, num_cvs=config.n_folds)` — runs stay together by
construction. True leave-one-subject-out = `num_cvs = n_subjects` (or
`create_leaveoneout_generators([...])`). `train(dataset_dir, out_dir, *, strategy="leave_subjects_out")`:
- `strategy="leave_subjects_out"` / `"cv"` → `create_cv_generators(..., num_cvs=n_folds)`;
- `strategy="pretrained_only"` → no training; just build + `load_weights` (B6c) for evaluation;
- `strategy="finetune"` → B6c init then continue training.

**B6b. Train opts** from `model_opts.get_opts()`, overridden by `configs/deepmreye.yaml`
(`inner_timesteps=10`, `epochs=25`, `steps_per_epoch=1500`, `batch_size=8`, **`lr`** ← `learning_rate:
2.0e-5`). For each fold: `train.train_model(dataset=f"fold{k}", generators=bundle_k, opts=opts, save=True,
model_path=out_dir)` → `modelinference_fold{k}.h5`. Write a `fold_assignment.tsv` mapping each subject → the
fold in which it is held out (needed by `predict`).

**B6c. Pretrained baseline first (free, no GPU-hours).** Download `dataset_1to6.h5` and
`dataset_5_free_viewing.h5` from `osf.io/mrhk9`; build the architecture with `train_model(...,
return_untrained=True)` then `model.load_weights(<h5>)`; evaluate directly on GOOD subjects. This gives an
immediate accuracy floor, validates B3/B4/B5 end-to-end, and is the vehicle for the B4c sign calibration —
**all before any from-scratch training**.

**B6d. From-scratch / fine-tune is the principal pipeline.** Fine-tune = B6c init + continue training the
LSO folds; from-scratch = default init. Compare all three (pretrained-only / fine-tune / scratch) on the
same held-out folds.

**B6e. Learning curve.** Train on increasing #GOOD subjects (e.g. 5, 10, 20, 40, all) and plot held-out
accuracy vs pool size → tells us whether the A+ pool (Gate-0 #2: up to 147 subjects, attriting after the
`corr_to_normative` gate) is large enough or whether pretrained-init is mandatory.

---

## 7. `predict` + uncertainty (B7)

**Depends on:** B6 (trained folds) + B3 (pickles for *all* subjects, incl. no-EyeLink). **GPU:** preferred.

**B7a. Model selection per subject (no leakage).**
- **GOOD subjects:** use only the fold model in which they were **held out** (`fold_assignment.tsv`) — never
  a model that saw them.
- **No-EyeLink / UNUSABLE subjects** (the ~50 % Stage B exists for, incl. the 73 runs / 19 subjects with no
  ET summary at all from Gate-0): **ensemble across all folds** (mean of predictions; ensemble spread is an
  extra uncertainty signal).

**B7b. Inference.** `pred_y, euc_pred = model_inference.predict(X)` → `pred_y [n_TR,10,2]`,
`euc_pred [n_TR,10]`. Aggregate the 10 sub-TRs by **median** → per-TR `gaze_x_dva`, `gaze_y_dva`; aggregate
`euc_pred` (median) → the per-TR **predicted-error (PE)** channel. Apply the B4c `label_sign` inverse so the
emitted gaze is back in the project +y-up dva frame.

**B7c. Emit BIDS at 1 Hz.** Build a `GazeTrace` (`hcpet.gaze`): `source = deepmreye`, `eye = mono` (HCP
in-scanner is monocular left, so labels/predictions live in that frame), `gaze_x_dva`/`gaze_y_dva`,
`confidence` = a monotone decreasing map of PE (e.g. percentile-rank or `1/(1+PE)`), `segment` from
`segments.py`; no `pupil`/`is_blink`/`is_saccade` (deepMReye can't produce them — schema already marks these
optional/absent for `deepmreye`). Keep the raw PE alongside `confidence` for calibration analysis. Export via
`gaze.to_bids_physio(..., entities={recording:"deepmreye"})` →
**`sub-<id>_task-movie_run-<i>_recording-deepmreye_physio.tsv.gz`** (+ `.json`) at `SamplingFrequency = 1`.

---

## 8. GO/NO-GO #2 smoke test + evaluation (B8)

**Depends on:** B5–B7 on a GOOD subset. **GPU:** yes.

**B8a. Smoke test (qa.yaml `feasibility`).** ~5 GOOD subjects, leave-one-out (`num_cvs=5`). Pass =
held-out **r > ~0.6** / median **EE < ~4°** (`smoke_test_target_r: 0.6`, `smoke_test_max_euclidean_dva:
4.0`). Pass → scale to a small LSO over the GOOD pool. Fail (and pretrained-only also poor) → descope B.

**B8b. Evaluation (V1).** Use `train.evaluate_model` / `util.get_model_scores` (median over sub-TRs;
`percentile_cut=80` for the "Refined" rows) to report, **per movie, x/y separately, movie-content TRs only**:
per-TR Pearson r, median euclidean error (dva), R². Targets ≈ 2–3° / r ≈ 0.84–0.89 (paper bar). Verify
**PE↔true-error calibration** (does low PE really mean low error on held-out A+?).

**B8c. Beat the baselines** (`evaluation.must_beat_baselines`): **center-bias** (always predict (0,0)),
**static-C̄** (Stage-C normative per-movie trace), and **pretrained-only deepMReye**. A Stage-B number that
does not beat center-bias / static-C̄ is not usable (PLAN R10). Reuse `validate.cross_method_metrics`
(already exists) for held-out-A+ comparison.

---

## 9. Integration: `deepmreye.py` signatures, `stage_b.smk`, BIDS handoff

**B9a. Function map (`src/hcpet/deepmreye.py`).**
| Existing signature | Role | Implements |
|---|---|---|
| `fov_bounding_box` / `check_eyeball_fov` (done) | cheap FOV pre-filter (analysis env) | Gate-0 #1 screen |
| `preprocess_run(epi, out, use_sbref=True)` | §B3 | `get_masks` + `run_participant` |
| `make_labels(gaze_parquet, n_tr, subtr_samples=10)` | §B4 | native→`[n_TR,10,2]`, NaN, sign |
| **(add) `build_dataset(...)`** | §B5 | `normalize_img` + `save_data`→`.npz` |
| `train(dataset_dir, out, strategy=...)` | §B6 | `create_*_generators` + `train_model` (+pretrained `load_weights`) |
| `predict(model_dir, dataset_dir, out)` | §B7 | held-out/ensemble `model_inference.predict` → physio |

The only missing piece is `build_dataset` (B5); everything else maps onto the existing stubs.

**B9b. `workflow/rules/stage_b.smk`** — replace the skeleton with the dependency chain (all heavy rules
carry `container: "containers/deepmreye.sif"` for HPC; locally `pixi run -e deepmreye`):
1. `stage_b_fov_check` — **keep** (analysis env, runs now).
2. `stage_b_qc_report` — §B2; bidsMReye/library on ~10 EPIs → `data/generated/stageB_qc/` (GO/NO-GO #1).
3. `stage_b_preprocess` — §B3; wildcards `{sub}/{run}` over **all** runs; CPU `resources:`; no Stage-A
   input → schedulable now.
4. `stage_b_labels` — §B4; input = Stage-A `usability_table.tsv` + GOOD native traces.
5. `stage_b_dataset` — §B5; per subject → `.npz`.
6. `stage_b_train` — §B6; 1× GPU `resources:`; input = GOOD `.npz` dir.
7. `stage_b_predict` — §B7; output `data/processed/derivatives/stageB/deepmreye/` (the directory that
   `stage_d_release` already declares as an input). Use `script:` directives into `src/hcpet`, not inline
   shell (`06-pipelines.md`).

**B9c. BIDS handoff boundary.** Stage A → B handoff = Stage-A GOOD **dva Parquet** traces (in, B4). Stage B →
D handoff = **`_recording-deepmreye_physio.tsv.gz` + 1 Hz `desc-gaze1Hz` regressors** (out, B7), consumed by
`validate.py` (cross-method) and `nuisance.py`. No in-process coexistence — the two envs only ever exchange
files (this is what licenses the env deviation under `09-when-to-deviate.md`). Provenance: record deepMReye
version, model `.h5` hash, fold assignment, and the resolved `label_sign` in the derivative sidecar.

---

## 10. Risks, verify-first, and parallelism (NOW vs WAIT)

**Risk register (PLAN R1/R3/R6 + new findings).**
| # | Risk | Mitigation / gate |
|---|---|---|
| R1 | Eyeball FOV/registration fails at 7T oblique (novel) | **GO/NO-GO #1** (§B2) on 10 EPIs; SBRef moving-image fallback; <60 % → descope. |
| R6 | TF2.15/CUDA/numpy<2 clash with analysis stack | Isolated pixi feature + container; **numpy<2 vs >=2.1 proves isolation is mandatory**; verify first by importing TF+ants+deepmreye and running pretrained on 1 EPI. |
| R3 | <50 % usable shrinks the A+ training pool | Gate-0 #2 gives ≤147 subjects (ample) but attrites after `corr_to_normative≥0.5`; **GO/NO-GO #2** smoke + learning curve; fallback = pretrained-only (`dataset_1to6`). |
| **NEW-1** | **Pretrained x/y sign undocumented** → silent flipped labels | §B4c empirical sign calibration vs A+; lock `label_sign`; extend `tests/test_geometry.py` round-trip. **Verify before any fine-tune.** |
| NEW-2 | `antspyx<0.5` / TF2.15 won't resolve on the GPU node | Container fallback (`cpplab/bidsmreye` / `deepmreye/deepmreye`); build-from-source antspyx documented upstream. |
| NEW-3 | CUDA 12.2/cuDNN 8.9 ≠ GPU-node driver | Pin `system-requirements.cuda="12"`; verify `tf.config.list_physical_devices('GPU')` before training; CPU preprocessing is unaffected. |
| NEW-4 | No 7T-specific accuracy guidance | Empirical via §B8; pretrained-only baseline gives the floor early. |
| R10 | Center-bias inflates apparent accuracy | §B8c: every number reported as gain over center-bias + static-C̄. |

**Verify first (in order):** (1) B0 env import + pretrained-on-1-EPI (R6/NEW-2/NEW-3); (2) GO/NO-GO #1 QC
(R1); (3) pretrained sign calibration (NEW-1).

**Can start NOW — no GPU, no Stage-A dependency (the parallel win):**
- B0 env standup + pretrained-on-1-EPI smoke.
- **GO/NO-GO #1 QC** on 10 EPIs (bidsMReye container = fastest).
- **CPU preprocessing (`preprocess_run`) of all 725 runs** — embarrassingly parallel, pickles reusable
  regardless of the eventual GOOD set. This is the bulk of Stage-B compute and it does not wait on anything.
- **Pretrained-only baseline + sign calibration** on GOOD-*candidate* subjects (high-`eyefrac` from Gate-0).

**Waits on the Stage-A usability table (the critical-path dependency):**
- `make_labels` (B4), `build_dataset` (B5) — need the GOOD dva traces + the GOOD/USABLE/UNUSABLE split.
- LSO `train` (B6), `predict` for GOOD held-out folds (B7), GO/NO-GO #2 + evaluation (B8).
- (No-EyeLink-subject prediction via fold-ensemble can run as soon as trained folds exist; their pickles are
  already preprocessed in the NOW phase.)

**Critical path:** Stage-A usability table → `make_labels` → `build_dataset` → `train` (LSO) → GO/NO-GO #2.
Everything CPU-preprocessing-shaped is off the critical path and should be running while Stage A finishes.
