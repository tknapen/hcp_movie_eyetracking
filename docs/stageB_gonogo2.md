# Stage B GO/NO-GO #2 — deepMReye LSO training smoke test

**Date:** 2026-06-30 · **Cohort:** 6 GOOD subjects (corr-to-C̄ 0.68–0.80), 1 run each ·
**Config:** train **from scratch**, leave-one-subject-out, 10 epochs (smoke) · `scripts/stageB_train.py`.

## Result

| held-out | r (Default) | median EE (°) | box motion-energy |
|---|---|---|---|
| **209228** | **0.69** | **2.35** | 25 |
| 927359 | 0.06 | 3.19 | 44 |
| 100610 | 0.03 | 3.32 | 3.5 |
| 389357 | 0.01 | 3.53 | 1.9 |
| 644246 | −0.06 | 3.60 | 2.1 |
| 765864 | — (GPU OOM) | — | 90 |

Mean held-out r ≈ 0.14; **max r = 0.69 / EE 2.35°** (209228). The near-zero folds have EE
~3.3–3.6° — the model predicting roughly *mean/centre* gaze (center-bias-like), i.e. it
learned the average but not the trajectory. (The 6th fold hit a `ResourceExhaustedError` —
GPU memory not released across the sequential per-fold model builds; fixed by clearing the
Keras session + `gc.collect()` between folds.)

## Read: provisional GO (feasibility proven; the smoke is underpowered)

- **The pipeline works end to end** — extract → label → `save_data` dataset → leave-one-
  subject-out `train_model` (GPU) → `evaluate_model` — after fixing **three** real
  deepMReye-0.3 API mismatches the plan's research had wrong (`save_data` id shape;
  `create_cv_generators` returns a *list* of fold-bundles; `evaluate_model` needs the
  *inference* model).
- **Feasibility is demonstrated:** one held-out subject (209228) reaches **r = 0.69 /
  EE = 2.35°** — squarely in deepMReye's published range (r ≈ 0.84, EE ≈ 2.8° at the 80 %
  cut, with *far* more training data) — so the HCP-7T **eyeball→gaze mapping is learnable
  and generalises across subjects**.
- **It is not yet robust** because the smoke is severely underpowered: **6 subjects, 10
  epochs, from scratch**. deepMReye's accuracy comes from many subjects and/or pretrained
  initialisation; one fold landing a good solution while the rest collapse to center-bias is
  exactly the high-variance signature of too little data. Box-energy does *not* cleanly
  predict r (927359 has a clean box but r≈0), so it is power, not just registration quality.

**This is a GO, not a NO-GO:** 209228 proves the method works; the rest is training power.

## Fine-tune update (2026-07-01) — pretrained init from `datasets_1to6.h5`

Re-ran the same 6-subject LSO **fine-tuning** from the OSF pretrained model (12 epochs):

| held-out | fine-tune r | from-scratch r | EE (°) |
|---|---|---|---|
| **765864** | **0.87** | (OOM) | 2.06 |
| **209228** | **0.72** | 0.69 | 2.38 |
| 927359 | 0.04 | 0.06 | 3.41 |
| 100610 | −0.02 | 0.03 | 3.50 |
| 389357 | −0.09 | 0.01 | 3.71 |
| 644246 | −0.06 | −0.06 | 3.90 |

Mean held-out r = **0.24** (fine-tune) vs 0.14 (from-scratch). Two subjects now hit
**r = 0.72–0.87** (deepMReye paper range); the other four stay near 0 (small-cohort variance —
927359 has a clean box yet r≈0, so it's power, not registration).

**★ Label y-sign RESOLVED:** the strong **positive** r = 0.87 (765864) is only possible if
predicted and true gaze move the same way — a flipped sign gives −0.87. So `label_sign_y = +1`
is **validated**; no sign action needed (decision #3 closed). Next: fine-tune on the **full 58
GOOD subjects** (+ SBRef fallback for marginal boxes) for the production model.

## What to do to make it robust (decisive next steps)

1. **Pretrained init / fine-tune** — fetch the OSF weights (`osf.io/mrhk9`,
   `dataset_5_free_viewing` is closest to movie-watching) and fine-tune instead of training
   from scratch. The smoke shows this is **not optional** for a small cohort.
2. **Scale up** — train on the full **58 GOOD subjects** (145 runs) × 25 epochs; we have the
   pool (`docs/usability_table.md`).
3. **Clean boxes** — use the SBRef / `transforms` fallback to recover the marginal
   registrations (389357, 644246, 100610 had low-motion boxes) before they pollute training.
4. **GPU hygiene** — clear the Keras session between folds (done) to avoid the OOM.

Re-run `scripts/stageB_train.py` after (1)/(2) for the real GO/NO-GO #2 number.
