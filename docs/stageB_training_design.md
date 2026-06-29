# Stage B — using the GOOD EyeLink subjects as deepMReye's training/calibration set

**The idea:** the high-quality in-scanner EyeLink subjects (Stage-A **GOOD**: 145 runs / 58
subjects) are the **labeled training set** that teaches deepMReye the HCP-7T eyeball→gaze
mapping; deepMReye then predicts gaze for the ~half of subjects with *no* usable EyeLink.
The GOOD subjects double as the **calibration anchor** — deepMReye inherits whatever absolute
dva calibration the GOOD labels carry.

## What each training example is

Per GOOD subject × run, a pair:

1. **Input** — the deepMReye eyeball box `mask_*.p` `(X, Y, Z, t)`, from ANTs-registering the
   **unprocessed VOLUME EPI** to the eye template (`preprocess.run_participant`). Requires a
   *good registration* (GO/NO-GO #1) — independent of EyeLink quality, so a run can be GOOD
   EyeLink yet fail registration (e.g. 114823 MOVIE3) and need the transforms fallback.
2. **Label** — the cleaned Stage-A gaze in **dva**, as deepMReye's `[n_TR, 10, 2]` tensor
   (10 sub-TR samples; `gaze_to_label_tensor`). This is the EyeLink "truth".

## What we need to get right (the gotchas)

- **The labels are uncalibrated/drifty.** HCP in-scanner EyeLink has no per-run calibration,
  so the labels carry residual offset/drift. Mitigations already in place: Stage-A per-clip
  recenter + low-freq detrend, and the **GOOD filter itself** (`corr_to_normative ≥ 0.50` vs
  the offline C̄) selects runs whose gaze genuinely tracks where people look. Net: GOOD
  labels are "calibrated enough" to train on; deepMReye predictions then inherit that frame.
- **Label x/y sign/scale is undocumented in deepMReye** (NEW-1). The `label_sign_y` hook in
  `gaze_to_label_tensor` must be calibrated empirically (predicted vs A+) and locked before a
  production fine-tune; a flipped y trains the model against itself.
- **`center_labels=True`** (`save_data`) subtracts the per-participant median — fine on top of
  our per-run recenter (removes absolute offset, keeps the dynamics deepMReye learns).
- **Leave-one-SUBJECT-out** (group = subject; a subject's runs stay together) so we never
  evaluate a subject the model trained on (`create_cv_generators(num_cvs = n_subjects)`).
  Train **from scratch** (principal pipeline; needs no weights) — deepMReye ships **no**
  pretrained weights and no downloader, so a pretrained baseline is an optional manual OSF
  fetch (`osf.io/mrhk9`), not on the critical path.

## The pipeline (concrete steps)

| step | env | script / fn | output |
|------|-----|-------------|--------|
| labels from GOOD traces | analysis | `scripts/stageB_prep_labels.py` (`gaze_to_label_tensor`) | `<sub>_<movie>.labels.npy` |
| eyeball extraction + QC | deepmreye | `scripts/stageB_preprocess.py` (`preprocess_run`) | `mask_*.p`, `report_*.html` |
| build dataset | deepmreye | `stageB_train.py` (`preprocess.normalize_img` + `save_data`) | per-subject `.npz` |
| train LSO (from scratch) | deepmreye (GPU) | `stageB_train.py` (`create_cv_generators` + `train_model`) | model |
| evaluate held-out | deepmreye | `train.evaluate_model` / `util.get_model_scores` | per-subject r, EE |

**GO/NO-GO #2 smoke test:** ~5 GOOD subjects, LSO, held-out **r > ~0.6 / median EE < ~4°**.

## The actual deliverable (after the smoke passes)

Predict gaze for the **no-EyeLink** subjects with a **fold-ensemble** (all GOOD subjects in
training), keeping the per-TR **predicted-error (PE)** as the confidence channel → emit
`*_recording-deepmreye_physio.tsv.gz` at 1 Hz. Held-out GOOD subjects are used only to
**evaluate** (r/EE vs their own EyeLink; beat center-bias / static-C̄ / pretrained baselines;
verify PE↔error calibration; x/y separately, content TRs only). The offline C̄ stays the
independent calibration check (and a post-hoc affine recalibration option).
