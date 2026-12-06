# Group-median deepMReye: which training regime? (analysis, 2026-12-06)

**Status:** analysis and proposal for CV stage 2. It was written during stage 1 and updated
with the final 5-fold result: A r 0.611 vs median null 0.699, Δ −0.082, p = 9e-10, n = 76; on AP
alone +0.028 (p = 0.15), on PA −0.21. Nothing here has been run on a GPU yet; stage 2 needs the
PI's approval. Report: https://claude.ai/artifact/K7wrdFyQKYUBXSMHV4Sjyr.

**Question (PI, 2026-12-06):** *"what the optimal settings of the training regime would be,
given our data and goals … whatever you can learn about deepmreye and … general AI model
training knowledge"*. Matthias Nau also asked how epochs and stopping are chosen.

## 1. Arm A (the "Nau et al. 2025" recipe), what the numbers show

GOOD test runs, content TRs (slopes and flips over all 193 runs; weight changes for fold 0). The ad hoc
analysis scripts were throwaway; the numbers are reproducible from `gm_cv/scores/run_scores.tsv` and the weights.

| Finding | Evidence |
|---|---|
| **The pretrained model's y axis is inverted relative to our +y-up labels.** | Pretrained deepMReye vs own gaze, AP runs: x slope +0.59 (r +0.79), y slope −0.54 (r −0.69); MOVIE1 −0.72, MOVIE4 −0.62. Production, fine-tuned for 15 k steps at lr 2e-5 on own-gaze labels, ended at y slope +0.57: training *can* re-learn the sign. |
| **Pretrained with y negated, no training at all, already matches the null on AP.** | AP: r 0.74 vs median null 0.70 (n = 61 subjects, p = 0.35). PA: 0.31 vs 0.71. |
| **Arm A barely moves the weights.** | 5000 steps × lr 2e-6 caps any weight's Adam displacement at ≈ 0.01. Measured: median relative change 2.2 %, output kernels ≈ 1 % (max abs change 0.002 vs typical weight 0.035). |
| **Arm A ends no better than a constant on its own training labels.** | Keras epoch loss 2.63–2.67 (mean Euclidean + 0.1 × confidence MSE, averaged over the epoch) vs 2.55–2.58 dva for predicting the centre at every TR. |
| **Arm A is far more compressed than noisy labels explain.** | An ideal decoder trained on median labels predicts β·own with β = cov(own, median)/var(own) = 0.60 (x), 0.53 (y). Arm A's slopes on own gaze: x 0.38 (AP) / 0.22 (PA), y 0.12 / 0.06. |
| **PA runs (MOVIE2/3) are the second problem.** | Pretrained r on PA: x 0.57, y −0.12. Arm A lifts PA to 0.52 (null 0.70). Production reached PA x 0.75 / y 0.60, so PA is learnable with real training. |

**Diagnosis.** Arm A is a gentle-calibration recipe. Nau et al. fine-tuned a model whose output
convention already matched their labels, and scored decoded paths against the group median, in
sample. "decay = 0.03", if it was Keras 2's per-step inverse-time decay, would make that even
gentler: lr 2e-6/151 ≈ 1.3e-8 by step 5000. Here the head starts with the wrong y sign and the
PA eye boxes need real learning, so 5000 × 2e-6 leaves the old inverted y mapping partly in place.
The result is compressed, low-r vertical predictions and weak PA predictions.

## 2. What is achievable in principle

- Median labels are noisy relative to each person's eye: own = median + d, with r(own, median)
  ≈ 0.73 (x) / 0.68 (y). Trained with a Euclidean or MSE loss, the best a decoder can do on
  those labels is E[median | eye] ≈ β·eye. Its amplitude is β ≈ 0.6 of own gaze, but its r
  with own gaze is limited only by how well the image encodes the eye. **So beating the null is
  possible in principle, and amplitude is a calibration question, not a ceiling.**
- **Shortcut risk.** A model that recognised *movie time* from cues shared across viewers (pupil
  and luminance responses, blinks locked to scene cuts) would fit median labels *better* than an
  honest eye decoder. It would do well on held-out subjects watching the same four movies, but
  would fail on new movies and on rest. The leave-subjects-out CV cannot see this, apart from
  `resid` / `partial`. Longer training raises the risk, so stage 2 adds a **leave-one-movie-out**
  check (§5, 2c).

## 3. Recommended regime (stage-2 candidate)

| Setting | Proposal | Why | Confidence |
|---|---|---|---|
| Init | `datasets_1to6.h5`, **y output negated** (flip the sign of the y column of the 10 output kernels and biases after loading) | Aligns the pretrained head with our +y-up labels. On AP the starting point then already equals the null. | High |
| Trainable | All layers | 640 runs is plenty. PA needs feature-level change, not just a new head. | Medium |
| lr | Peak **2e-5** (deepMReye's default and production's); sweep {6e-6, 2e-5, 6e-5} | 2e-6 cannot move the weights in 5 k steps. | Medium (sweep) |
| Schedule | Linear warm-up for 500 steps, then cosine decay to 0, per step | Warm-up protects pretrained features from the first noisy Adam steps. Cosine decay is the standard fine-tuning schedule. deepMReye's own polynomial decay is per epoch. | Medium |
| Steps | **20 k** (deepMReye default 25 × 1500 = 37.5 k), with an inner-validation learning curve every 2 k steps, keeping the best and last checkpoints | 40 k samples is 7 % of one pass over ~580 k TRs. The learning curve decides. | Medium |
| Batch | 8 (GroupNorm does not depend on batch size) | Keep it until data loading is no longer the bottleneck. | Medium |
| Dropout | 0.1 (deepMReye default) | Regularises the 79 M-parameter dense heads against label noise. | Medium |
| Augmentation | Keep rotation 5° / shift 5 / zoom 0.2 | Invariance to eye-box placement, which varies across subjects. | Medium |
| Loss | Keep the Euclidean loss (+0.1 confidence) | Robust to heavy-tailed label noise. Amplitude is fixed by calibration (below), not by the loss. | Medium |
| Weight averaging | Adam `use_ema=True`, momentum 0.999 (built into Keras 3) | Cheap variance reduction under noisy labels. | Low–medium |
| Calibration | Per-axis linear (slope, offset) fitted on **inner-validation** subjects' own gaze, applied to the test predictions | Restores own-gaze amplitude (≈ 1/β) without test data. It changes the error in dva, not r. | High (leakage-free) |
| Seeds | 2 for the final CV | Seed variance. | — |

## 4. Choosing settings without test leakage

- **Inner split.** Each outer fold's training subjects split about 80/20 by subject. The inner
  validation is scored as in the outer test: GOOD runs vs own gaze, content TRs, Fisher-z per subject.
- **Early stopping is per fold** and uses only that fold's inner validation (checkpoint with the
  best inner r), so it stays nested and clean.
- **Discrete choices** (lr, y flip on/off) are made on fold 0's inner split. That touches
  subjects who are outer-test subjects in folds 1–4, so the final CV also reports **fold 0's
  outer test alone** as the fully clean estimate.
- **The y flip is a convention, not a tuned value.** It can be confirmed on training subjects only
  (pretrained predictions vs labels), so it does not depend on the test subjects.

## 5. Staged plan on one T4

Cost per step is 0.24–0.28 s from NVMe (data loading is about 0.25 s of it, augmentation 0.06 s).
An in-RAM loader (58 GB per fold vs about 650 GB free) should bring this to about 0.08–0.12 s.

| Stage | Runs | GPU time (NVMe / in RAM) | Decides |
|---|---|---|---|
| **2a** (fold 0, inner split) | a1: arm A + y flip (5 k × 2e-6) · a2: y flip, 2e-5, 20 k, warm-up + cosine · a3: same at 6e-5 · a4: a2 without the flip | ≈ 5 h / ≈ 2 h | Sign hypothesis (a1 vs stage-1 A), lr (a2 vs a3), whether the flip matters at a real lr (a2 vs a4), and steps (learning curves) |
| **2b** (5 folds, seed 0, then seed 1) | The winner, per-fold early stopping | ≈ 8 h / ≈ 4 h per seed | The pre-registered verdict vs the null, pretrained and production |
| **2c** (shortcut check) | Train on 3 movies' median labels, test on the 4th movie's own gaze, held-out subjects (1–4 fits) | ≈ 1.5 h per fit / ≈ 0.7 h | Whether the decoder generalises to unseen stimuli (needed for rest) |

**Decision rule between stages.** Go to 2b only if a2 or a3 beats the inner-validation median null
on AP **and** improves PA over stage-1 A. Stop and rethink, for example the PA box placement or
per-encoding models, if PA stays below 0.5 at its best checkpoint.

## 6. Engineering (each small and testable; `scripts/stageB_gm_train.py`)

1. `--flip-y`: after the strict weight load, negate the y column and bias of the 10 output
   `Dense(2)` layers. Test: the flipped model's y equals −1 × the unflipped model's y on a batch.
2. In-RAM sampler: preload X and labels once, sample like deepMReye (random run, random
   non-NaN TR), augment with `util.augment_input`, prefetch in a thread, yield `((X, y),)`.
3. Per-step lr schedule: warm-up + cosine `LearningRateSchedule` → recompile with
   `Adam(schedule, use_ema=…)`. The `StandardLoss` layer keeps the losses.
4. Inner-validation callback: every N steps, predict the inner-validation GOOD runs, compute r vs
   own gaze (own paths written as npy by `build_gm_cv.py`; the deepmreye env never imports
   hcpet), log the curve to json, save the best and last checkpoints.
5. A batch-loss log every 100 steps, giving learning curves for the training labels.
6. Calibration: fit per-axis slope and offset on the inner validation, store them in run.json,
   apply them in the scorer as a separate model row ("A calibrated").

## 7. Corrections to earlier records

- **★3 (y sign).** Its evidence was a *fine-tuned* model, which follows the labels' sign
  whatever the pretrained convention. Our labels are right (+y up), but the **pretrained head's
  y is inverted** relative to them. This only mattered for low-lr fine-tuning.
- **The production schedule** was written down as "×0.9 decay per epoch". deepMReye's
  `step_decay_schedule` is actually polynomial, lr·(1 − epoch/E)^0.9. Production also ran
  **without augmentation** (`create_holdout_generators` passes none).
