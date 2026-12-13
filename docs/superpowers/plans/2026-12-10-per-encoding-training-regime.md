# Per-encoding training regime: plan (2026-12-10)

**Status:** approved in chat on 2026-12-10. AP and PA are two separate pipelines (decisions ★★27).
The PI's answers:
1. Test "first train on both, then train separately".
2. Use GPU 0 whenever it is idle, and scale out to the cluster with Slurm.
3. Run steps 0–2, report, then 3–4: "we can run all of this over the weekend".

The weekend runs unattended, so every choice below is fixed by a rule written here before any
result exists. I report after step 2, then continue into steps 3–4 unless the PI stops me.

**Question.** For each pipeline (AP, PA), which training regime gives the best held-out decoder?
The PI's starting points: a larger learning rate first, then annealed; real epochs; longer
training.

## 1. Where we start (facts, 2026-12-10)

- **Incumbent:** arm R at peak lr 6e-5. That is a 500-step linear warm-up, a per-step cosine
  decay to 0 over 20k steps, batch 8, dropout 0.1, weight EMA 0.999, augmentation rotation 5° /
  shift 5 voxels / zoom 0.2, y flipped at init, in-RAM sampler. The best inner-validation
  checkpoint is kept.
- **All 8 R models on the realigned boxes peak at their last checkpoint** (step 20k).
  Validation r rises until the lr falls to about 1e-5, then stays flat as the lr reaches 0. In
  4 of 8 runs it dips by up to 0.022 while the lr sits near the peak (steps 2k–4k).
- **"Epochs" are bookkeeping:** 2000 steps between validations. The sampler draws runs and TRs
  with replacement. A per-encoding model has about 260 training runs (about 240k volumes).
  20k × 8 draws see each volume 0.67× on average, and about half are never drawn. One pass is
  about 30k steps.
- **Inner validation per fold:** 12 subjects, 7–12 per encoding. Folds 0–2 of seed 0 together
  give **24 AP and 32 PA subjects** (33 in total).
- **Per-encoding results on fold 0** (★★25):
  - AP-only beats pooled on AP by +0.029;
  - a pooled model fine-tuned on PA (6k steps, lr 2e-5) gains +0.020 on PA, and its curve was
    still rising at 6k steps.
- **Compute:**
  - two local T4s: GPU 1 is ours; GPU 0 is the PI's and is used only when idle;
  - about 0.12–0.16 s per step, so about 1 GPU-hour per 20k steps;
  - Slurm `defq-gpu`: 5 A30s, shared and busy, at most 8 jobs per user. The compute nodes see
    the data and run the deepmreye env (checked 2026-12-10).

## 2. Design

**Pipelines and scoring.**
- A pipeline E ∈ {AP, PA} trains on E's runs in the fold's inner-training list (`--train-encoding E`).
- It is scored on E's runs of the inner-validation subjects: r vs own gaze on content TRs, per
  axis then averaged, Fisher-z mean per subject. This is the trainer's `val_scores` /
  `compare_gm_val.py`.
- The outer test subjects are predicted but never choose anything.

**Tuning set.** The inner-validation subjects of seed 0, folds 0–2. A subject who validates in
two folds gets the mean of their per-fold scores.

**Clean set.** The (about 43) outer-test subjects who are in no tuning fold's inner validation. Step 4
reports them separately; this is the unbiased estimate.

**Noise floor (step 1d).** Retrain the incumbent per pipeline with a second training seed on the
same splits (folds 0–2).
- σ_E is the SD across tuning subjects of the per-subject difference between the two seeds.
- SE_E = σ_E / √n_E.

**Adoption rule** (candidate C vs reference B, per pipeline). C is adopted only if all three hold:
- the mean per-subject Δr (C − B) > 2 · SE_E;
- the mean Δr ≥ +0.005;
- more than half the subjects improve.

Ties keep B, which is the simpler, shorter or incumbent setting.

**Length rule.** Pick the shortest length whose mean score is within 1 · SE_E of the best length.

**Schedule.** Warm-up–stable–decay (WSD):
- linear warm-up for W steps to the peak P, then a constant P;
- a cooldown over D = 20 % of the steps so far, with lr = P · (1 − √(t/D)).

One long stable run saves full checkpoints (weights, Adam moments, EMA, step) at pass
boundaries. Each checkpoint is "cooled down" in its own short branch. That measures several
training lengths from one run, and lets a run be extended later without starting again. A WSD
run with a 20 % cooldown matches a cosine schedule of the same length (Hägele et al. 2024). A
branch's score is that of its final weights: there is no best-checkpoint picking inside a branch.

**Epochs.** Each pass is a permutation of all finite-label (run, TR) pairs, seeded by
(train seed, pass), so every volume is seen exactly once per pass. Augmentation is seeded per
batch, so a resumed run reproduces the uninterrupted one. Training length is counted in passes.

## 3. Steps

All units are on seed 0 and folds 0–2 unless stated. GPU estimates are in T4-hours.

| Step | Units | ≈ T4-h | Decides |
|---|---|---|---|
| **0** Code | Trainer flags, runner, tests (no GPU) | — | — |
| **1a** Speed | fp32 vs mixed float16, 2k steps, AP fold 0 (and on an A30 when one frees) | 0.5 | Adopt mixed16 if ≥ 1.3× faster, the losses stay finite, and inner r at 2k is within 0.01 of fp32 |
| **1b** lr range test | Per E, pretrained + flip, fold 0: lr ramped exponentially 1e-6 → 1e-3 over 3k steps | 0.5 | P_hi = clip(L*/10, 1.2e-4, 3e-4), where L* is the lr at the minimum of the smoothed training loss |
| **1c** Incumbent | R per E on folds 1–2 (fold 0 exists). **Running on GPU 0 since 11:32**, frozen trainer | 4 | The reference |
| **1d** Noise | The incumbent per E with train seed 1, folds 0–2 | 6 | σ_E, SE_E |
| **2a** Peak × length | Per E: WSD from pretrained at P ∈ {6e-5 (W 1000), P_hi (W 2000)}, stable to 2 passes, cooldowns from 1 and 2 passes | 35 | Peak: P_hi vs 6e-5 at 1 pass, by the adoption rule |
| **2b** Longer | Only if, with the winning peak, 2 passes beat 1 pass: extend those stable runs to 4 passes, plus a cooldown | 0–19 | Length, by the length rule over 1, 2 and 4 passes |
| **2c** Pooled → separate | Start from the pooled R model of the same fold (trained on both encodings), then WSD on E's runs at P_ft ∈ {2e-5, 6e-5} (W 500), stable to 1 pass, cooldowns from ½ and 1 pass | 17 | Init: the best 2c setting vs the best 2a setting, by the adoption rule |
| **2d** Decide | The step-2 winner per E must also beat the incumbent by the adoption rule. If nothing does, the incumbent stays | — | The configuration carried into step 3 |
| **2e** PA to 8 passes (added 2026-12-13, PI) | PA only: continue the 4-pass stable run from its saved 4-pass state to 8 passes, plus a cooldown (20 %). It runs beside step 3, which stays at 4 passes | 10–20 | 8 vs 4 passes, by the adoption rule (the same gate as 2 → 4). If adopted, PA's step 4 runs at 8 passes. Knobs judged at 4 passes carry over; with a knob, the tuning folds are trained again at 8 passes |
| **3** Other knobs | One at a time on top of the step-2 winner: (a) lighter augmentation (2° / 2 voxels / zoom 0.1); (b) weight decay toward the starting weights (decoupled, rate 0.05 × lr); (c) PA only: drop the 25 % of PA training runs with the lowest eyeball tSNR. If two or more are adopted, one combined run per E and fold, kept if it beats the step-2 winner by the rule. Free: test-time augmentation (mean over 8 shifted copies) on the saved weights | 30–42 | Each knob, by the adoption rule |
| **4** Confirm | The final configuration per E on seed 0 folds 3–4 and seed 1 folds 0–4 (seed 0 folds 0–2 exist). Leave-one-movie-out on fold 0: final vs incumbent, each trained without one of the pipeline's two movies (AP: MOVIE1, PA: MOVIE2) | 34–40 | The verdicts below |

**Total:** about 130–160 T4-hours. Steps 1–2 (65–80 h) fill the weekend on GPU 1 alone. GPU 0
and the A30s are what make room for steps 3–4; otherwise those run on into next week.

**Dropped, with reasons:**
- Batch 16: T4 memory, and it buys no time.
- Per-layer learning rates: Keras 3's Adam has no per-variable lr without a custom training
  step. The pull toward the starting weights targets the same drift.
- EMA 0.9999: with a cooldown, weight averaging matters little.
- Architecture, loss and label changes: bigger steps, for when the regime plateaus.

**Pre-registered verdicts (step 4, per pipeline E).** These use the outer test, E's GOOD runs and
content TRs, scored by `score_gm_cv.py`.
1. **Beats the median null:** a paired one-sided Wilcoxon test over E's outer-test subjects gives
   p < 0.05 with a median Δ > 0 in seed 0, and seed 1 has the same sign.
2. **Improves on what we have:** the same test against pooled R on the realigned boxes
   (`A_all_R_lr6e-5_mcsdc`), on the same subjects and seeds.
3. Both are also reported on the clean set, and with the two-seed ensemble.
4. **Leave one movie out** is a check, not a gate. Flag it if the final setting loses ≥ 0.02 more
   on the unseen movie than the incumbent does.

**Winner's curse.** Picking the best of about six settings on 24–32 subjects inflates their
tuning scores. Step 4's outer test, and the clean set in particular, gives the honest number.

## 4. Engineering (step 0)

All of these are opt-in trainer flags. The defaults reproduce arm R exactly; a regression smoke
test against the frozen trainer `logs/frozen/stageB_gm_train_a6ae3e3.py` checks it.

1. `--train-seed`: sampler, augmentation and backend RNG (default `--seed`, which stays the split).
2. `--schedule wsd --warmup W --decay-start S --decay-steps D`. The step counter is global, so a
   resumed branch continues the schedule.
3. Full-state checkpoints: `--save-at` steps and passes, plus a rolling checkpoint every 10k steps.
   `--resume DIR` restores the weights, Adam moments and iterations, and the EMA. It needs the
   epoch sampler, whose state is the step itself.
   *Tested (CPU smoke, 2026-12-10):* a resumed run restores the weights, Adam moments, EMA,
   schedule position, data order and augmentation exactly, but not the dropout masks (Keras
   keeps its random-generator state outside the saved state). A cooldown branch therefore
   equals a direct run in distribution, not bit for bit: max |Δ prediction| 0.011°, Δr 3·10⁻⁵
   on the smoke run. The default flags reproduce the frozen trainer bit for bit (weights,
   predictions, batches, losses).
4. `--sampler epoch`: without replacement, per pass, with per-batch seeded augmentation.
5. `--val-every N` and `--pick last|best` (default best, as now).
6. `--lr-range LO:HI`: an exponential ramp that logs the loss every 10 steps. No validation and no
   prediction.
7. `--precision mixed16`.
8. `--augment R,S,Z`, `--wd-to-init RATE`, `--exclude-runs FILE`, `--tta K`.

**Runner:** `scripts/gm_regime.py`, analysis env.
- **Units** are json specs under `data/generated/gm_regime/`. A unit is ready when the files it
  needs exist; a cooldown branch, for example, waits for its stable run's checkpoint.
- **Claims:** an atomic `mkdir` with a heartbeat. A stale claim (no heartbeat for 20 min) is
  re-run, and resumes from the unit's latest rolling checkpoint.
- **Workers:**
  - GPU 1 (always);
  - GPU 0 (idle only: it never starts on a GPU with a foreign process, and a watchdog stops its
    unit as soon as one appears; the unit is resumed later);
  - Slurm array jobs on `defq-gpu`, which leave after 20 min with nothing ready.
- **Snellius (an option, not in use; recorded 2026-12-12):**
  - The PI has GPU budget on Snellius (SURF). It is offline for now because of a security
    vulnerability: from this server every login address gave "No route to host" on 2026-12-12.
  - Why it matters: the A30s never ran a unit, because `defq-gpu` has been drained for
    "Maintenance Monday" since 2026-12-10. On the two T4s, steps 3–4 run past the workers'
    stop (2026-12-15 09:00), to about 2026-12-16. On Snellius every remaining unit could run at
    once, on GPUs several times faster than a T4.
  - What a run needs:
    - the 634 boxes in `data/generated/stageB_all_mcsdc` (57 GB);
    - `data/generated/gm_cv_mcsdc` (12 MB). Its CSVs hold absolute box and label paths, so
      rewrite them in the copy;
    - `datasets_1to6.h5` (0.44 GB);
    - the pixi `deepmreye` env;
    - about 36 GB of RAM and one CPU core, which fits one GPU slot.
  - How:
    - the runner and its deciders stay here, and Snellius only trains;
    - clone the code from GitHub, copy the data once and run a short speed test;
    - submit the ready training units as Slurm jobs;
    - copy each output dir back before writing its done marker here.
  - HCP terms: the boxes are derived HCP data. Keep them in our own Snellius space where others
    can't read them, and delete them afterwards.
- **Decide units** apply the rules in §2. They write `decisions/<step>.json` and create the next
  step's units.
- **Report:** `dash_gm_regime.html`, built with `hcpet.viz`, with validation and training-loss
  curves per pipeline and fold, the lr schedules, and every decision with its numbers.
