# Choices I made that you should reflect on

Ordered by how much they move the science. Each has a dashboard under
`results/dashboard/` (see `index.html`). ★ = highest-stakes.

## ★1. HCP screen geometry — 16° tall ⇒ 48 px/deg, *linear* angular model, square pixels
You gave "16° tall, 16×1024/768 wide". I turned that into a **linear** (constant deg/px)
mapping — not the physical tangent model the offline rig uses — and assumed **square
pixels**. Every HCP dva value (⇒ every `corr_to_normative`, every deepMReye label) rests on
this. **Reflect:** is linear-vs-tangent acceptable at 16°? Are HCP pixels really square? This
is provisional pending the real projector distance/size. → `dash_geometry`.

## ★2. Flicker cleaning aggressiveness
I flag a sample as flicker when a window is **fast (windowed RMS velocity > 50°/s) AND
tortuous (straightness < 0.5)**, plus kinematic ceilings, with the **vertical axis 0.6×
stricter**. The 50 / 0.5 / 0.6 numbers I calibrated on ~2 runs. This removes ~15–30% of
"valid" samples and is the main reason the A+ pool fell from the eyefrac estimate (147
subjects) to **58**. **Reflect:** is this too aggressive? The pool size is sensitive to these
three numbers. → `dash_flicker`.

## ★3. deepMReye label y-sign — RESOLVED (+y is correct)
deepMReye's pretrained x/y sign convention is undocumented; I kept our +y-up labels
(`label_sign_y = 1`). The fine-tune settled it empirically: held-out **765864 reaches r =
+0.87** — a strong *positive* correlation is impossible under a flipped sign (that gives
−0.87). So **+y is validated, no action needed**. The remaining lever is training power (scale
to 58 subjects). → `dash_labelsign`.
**Correction (2026-12-06):** that evidence comes from a *fine-tuned* model, which follows the
labels' sign whatever the pretrained convention. So it confirms our labels (+y up), not the
pretrained model. Scored directly, **pretrained `datasets_1to6` has y inverted** relative to our
labels (AP: y slope −0.54, r −0.69; x +0.59, r +0.79). This hurts low-lr fine-tuning (★★20).
Stage 2 proposes negating the pretrained y output at init.

## ★4. GOOD requires `corr_to_normative ≥ 0.50` on **both** axes
I gated on x AND y. Vertical is the limiter (median corr_y 0.63 < corr_x 0.67); **all 14**
"usable-with-care" runs are y-limited (x≥0.5, y<0.5; zero the other way). **Reflect:** should
y have a lower threshold than x, given vertical is inherently noisier? That alone would grow
the pool. → `dash_corr`.

## 5. Cut list from the **Pre** mp4s; REST = luminance<12 for ≥15 s; validation = last ~83 s clip
Boundaries detected from the videos (good — ground truth), but the thresholds (lum<12,
min-rest 15 s, validation 83±12 s) are mine, and I cut from the **Pre** version (most
subjects; v2 validation onset differs ≤1 TR). Verified against gaze (clips move ~5–6× faster
than REST). **Reflect:** any boundary you want hand-checked? → `dash_segments`.

## 6. Offline onset re-keyed to the movie-content marker (+25 s past the start fixation)
I changed offline `t=0` from the start-fixation marker to `stim_trial-0_phase-1`. Validated by
the cross-cohort lag collapsing to 0. **Reflect:** confirm this marker is right for all runs. →
`dash_alignment`.

## 7. Offline normative C̄ uses the **left** eye (the calibrated active eye), not cyclopean
Left-eye for C̄; cyclopean had lower flicker but I kept left for calibration fidelity.
**Reflect:** left vs cyclopean for the normative reference.

## 8. Per-**run** median recentre (the PLAN wanted per-**clip**)
Stage-A cleaning recenters by the whole-run median, not per-clip — simpler, but won't track
slow within-run drift across clips as well. **Reflect:** upgrade to per-clip recenter.

## 9. Smoke cohort = best-corr run per subject; from-scratch first, now fine-tuning `datasets_1to6`
6 subjects (mostly MOVIE2), one run each; `center_labels=True`, deepMReye default `normalize_
img`. **Reflect:** cohort representativeness; which pretrained init (`datasets_1to6` vs
`dataset5_free_viewing`).

## 10. QA / cleaning thresholds = `configs/qa.yaml` defaults
valid≥0.70, on-screen≥0.85, interp≤0.30, blink-pad 100/150 ms, interp gaps ≤250 ms, clock
tol 5 ms. Plan-derived, not tuned to this data. **Reflect:** any you want revisited.

---

*Added on restart (2026-08-20), from the July production phase — details in
`stageB_production.md`:*

## ★★29. Regime step 4: the final setup beats the median null and the pooled model on both pipelines (2026-12-17)
Outer-test runs, seeds 0 and 1, content TRs, own-gaze r (median over runs;
`decisions/step4.json`, `step4_run_scores.tsv`). Final setup: pretrained start, peak 6e-5,
4 passes plus a 0.2× wind-down, no extra options. The last 9 runs went to Snellius (A100,
17–97 min each) after the lab server's 2026-12-14 outage; outputs copied back without
checkpoints.

| | final | pooled (A_all_R_lr6e-5_mcsdc) | median null | final − null (both seeds, per run) | final − pooled |
|---|---|---|---|---|---|
| AP (68 subjects, 216 runs) | 0.835 | 0.779 | 0.686 | +0.140, p 6e-12 | +0.057, p 6e-12 |
| PA (70 subjects, 210 runs) | 0.765 | 0.674 | 0.704 | +0.055, p 4e-5 | +0.085, p 2e-13 |

- Both verdicts hold per seed and on the clean set (AP +0.148–0.150 vs null; PA +0.057–0.060).
- **PA beats the median null for the first time** (stage 2 tied it).
- **Leave one movie out (check, not gate): flagged on PA.** Trained without MOVIE2, the final
  setup loses 0.039 on it vs 0.004 for the incumbent (rule: flag at ≥ 0.02 more). AP is
  unflagged (0.040 vs 0.040). On the unseen movie the PA final still scores 0.722 vs the
  incumbent's 0.702 and the null's 0.688 (15 subjects, fold 0 only).

**Reflect:** accept the final setup for both pipelines? The PA flag says part of the PA gain is
movie-specific; it rests on one fold of 15 subjects.

## ★★28. Regime step 2: train 4 passes; PA gets an 8-pass test (2026-12-13) — PI decided
**Step 2's result** (`decisions/step2final.json`, inner-validation subjects, seed 0 folds 0–2):
- Length is the lever; the higher peak (1.2e-4) is not. Both pipelines keep lr 6e-5 and train
  4 passes. Against the incumbent: AP 0.827 vs 0.790 (+0.037, 24 of 24 subjects better), PA
  0.718 vs 0.651 (+0.067, 31 of 32).
- Each doubling buys about half the last: AP +0.013 (1 → 2 passes), +0.006 (2 → 4); PA +0.021,
  +0.012. AP's validation curve was flat from 2.5 to 4 passes; PA's was still rising.
- Pooled, then separate (2c) was dropped, but only its 1-pass version met the 4-pass winner.
  At equal length it was ahead, so whether a pooled start helps is still open.

**Decision.** AP stops at 4 passes. PA gets a test of 8 passes (step 2e): its stable run
continues from the saved 4-pass state, and 8 passes are kept only if they beat 4 by the
adoption rule. If they do, PA's step 4 runs at 8 passes, which roughly doubles its cost.
Snellius is the option for that if the local GPUs are too slow (plan §4).

**Outcome (2026-12-13 20:42; `decisions/step2e.json`, `step3.json`, `final.json`):**
- 8 passes do not help PA: 0.7176 vs 0.7181 at 4 passes (−0.0006, 15 of 32 subjects better).
  The stable run's validation curve kept rising, but after the cooldown the gain was gone.
- Step 3 adopts nothing. Against the 4-pass winner:

  | | AP | PA |
  |---|---|---|
  | Lighter augmentation | −0.0075 (4/24) | −0.0101 (13/32) |
  | Weight decay to init | +0.0000 (11/24) | −0.0002 (16/32) |
  | Drop lowest-tSNR quarter | — | −0.0065 (11/32) |
  | Test-time augmentation | +0.0028 (24/24) | +0.0042 (31/32) |

  Test-time augmentation helps nearly every subject, but by less than the bar (0.005 AP,
  0.0057 PA).
- The final configuration of both pipelines is the step-2 winner: WSD from the pretrained
  weights, peak lr 6e-5, 4 passes and a 20 % cooldown, mixed16, with no knobs and no test-time
  augmentation. Step 4 (confirmation folds and leave-one-movie-out) started at 20:42.

## ★★27. AP and PA are trained as two separate pipelines (2026-12-10) — PI decided
**Decision.** Each phase-encoding direction gets its own model, its own training run, its own
scores and its own verdict. AP and PA are two separate pipelines. A model pooled over both is no
longer the product, and the pre-registered 2d rule (+0.03 with 9 of 12 subjects better) no longer
decides this question.

**The evidence behind it** (★★25, realigned + topup boxes, fold 0 inner split):
- an AP-only model beats the pooled model on AP by +0.029 (6 of 7 subjects);
- a PA fine-tune beats the pooled model on PA by +0.020 (12 of 12) and its all-runs control by
  +0.034 (12 of 12);
- each encoding's model fails on the other's runs (r 0.45 and 0.37), so a run has to be decoded
  by the model of its own encoding. Against the pooled model on the same runs, each loses
  about 0.3.

**What follows from it:**
- The CV verdict, the release gate and the comparison with the median null are reported per
  pipeline. The rule for each is fixed before the next CV runs.
- Every training-regime test runs per encoding, on that encoding's runs, and is scored on that
  encoding's inner-validation subjects.
- The rest decoder applies the model that matches each rest run's encoding.
- The 5-fold two-model test offered in ★★25 (pooled, then a 6k-step fine-tune per encoding) is
  folded into the regime plan below.
- **Open:** may a pipeline start from a checkpoint pooled over both encodings (2d's best PA model
  did: pooled, then fine-tuned on PA), or must each start from the public pretrained weights?

**Next, planned and not yet run:** optimise each pipeline's training regime: a higher peak
learning rate that is then annealed, longer training and the epoching. The plan is discussed
with the PI before anything runs.

## ★★26. The boxes were cut from raw EPIs; a realign + topup pipeline replaces them (2026-12-08)
Matthias suspected it, and it is true: until 2026-12-08 every deepMReye box (`stageB_all`,
`_syn`, `_v050`, the PA salvage) was cut from the **unprocessed** EPIs. There was no head-motion
correction and no distortion correction. deepMReye registers only the run's mean image, so head
motion within a run moves the eyes through the fixed box.

In a 40-run pilot, realignment raised eyeball tSNR in 40 of 40 runs (median ×1.36). Every result
up to ★★25 is therefore a raw-EPI result, the PA diagnosis of ★★23 included.

You approved the design: SBRef two-step, Snakemake, and "adopt it, just rerun the CV". The
details are in `docs/preproc7t.md`. I took these decisions overnight on my own:
- **Topup config:** FSL's `b02b0_7T.cnf`, with all 3 + 3 SE volumes (HCP's recipe). Using
  one pair would have been about 3× cheaper; I kept HCP's recipe.
- **Topup padding:** 85 slices is odd and the 7T schedule subsamples by 2. HCP drops the
  bottom slice, but here that slice is orbit tissue, so I **pad one copy of the top slice**
  instead and crop it off afterwards.
- **Total readout time:** **0.0413 s** (0.32 ms × 129). It does not change the displacement in
  voxels, only topup's regularisation weight. The 2026-08 PA experiment used 0.0208.
- **Interpolation:** **spline**, as HCP does. It runs in memory (`resample_series.py`), which
  matches FSL's applywarp to r = 0.999997 at half the cost.
- **Jacobian:** modulation is applied. deepMReye's per-voxel z-scoring cancels it anyway.
- **Scope:** all 725 runs, the 650 CV runs first.
- **Eligibility:** regqa's placement gate is rerun on the new boxes (arm `mcsdc`). The CV keeps
  the frozen folds, so old and new results pair subject by subject.
- **Pretrained baseline:** re-predicted on the new boxes (`pretrained_mcsdc`).

**Results (2026-12-10, seed 0; details in `docs/preproc7t.md` § Results):**
- All 725 runs are preprocessed; every run has a box. Topup cuts the AP-PA SBRef mismatch from
  0.95 to 0.29 mm (median, 99 % of sessions better). Motion is small (FD median 0.15 mm).
- Stage 2b's recipe on the new boxes, paired with the raw-box model on the same 191 runs:
  **all +0.022 (59/76 subjects better, p 1e-6); PA +0.032 (54/70, p 6e-7); AP +0.004 (n.s.)**.
- Against the median null: **+0.030 at p = 0.057** (raw: +0.001, p 0.51); the rule needs
  p < 0.05. PA is still below the null (−0.032, raw −0.059). The gap to production narrows
  (all −0.022, p 0.074; raw −0.029, p 0.001).
- Reading: realignment + topup recover about half of PA's deficit. The rest matches the
  cohort-wide eye-signal loss in PA (eye/brain intensity 0.71 vs 1.03 in AP), which topup
  cannot undo. This revises ★★23: the boxes did limit PA, through missing preprocessing.
- My calls overnight: the new boxes are the box set from now on (your "adopt it"). Zero-filled
  eye voxels at the slab edge (median 0.3 % of AP voxel-volumes) are left to deepMReye's
  missing-value handling.
- **Seed 1 (done 13:07) replicates seed 0.** New vs raw boxes: PA +0.020 (48/70, p 0.0004), AP
  −0.004 (n.s.), all +0.009 (p 0.006). **The pre-registered verdict (seeds 0–1 averaged per
  subject) is still a miss: +0.034 over the null [+0.003, +0.044], p = 0.057**; the rule needs
  p < 0.05. That p equals seed 0's by coincidence: the rank sums are the same (W = 1095). The
  release gate against production fails (all −0.025, p 0.04). Exploratory, not the
  pre-registered test: the two-seed ensemble beats the null by +0.037 (48/76, p = 0.026); AP +0.086,
  PA −0.027. The weekend's per-encoding regime runs (★★27) aim at this gap.
- Per-encoding check on the new boxes (your "Yes", 2026-12-09, with an AP-only model added):
  it **fails the rule again, but by less**; see ★★25.

## ★★25. Stage 2d: per-encoding training misses the bar, on both box sets (2026-12-07; new boxes 2026-12-10)
**Update 2026-12-10, on the realigned + topup boxes (★★26).** The rule fails again: fine-tuning
on PA gains +0.020 over the pooled model (12/12 subjects), short of +0.03. But specialising now
matters more:
- the PA fine-tune beats its all-runs control by **+0.034 in 12 of 12** subjects (raw boxes:
  +0.013);
- a new AP-only model beats the pooled model on AP by **+0.029 in 6 of 7**;
- more pooled training adds nothing (−0.003 on PA).

AP and PA models still fail on each other's runs (0.45 and 0.37), although topup now matches
their geometry. **Reflect:** test a two-model decoder (pooled, then a 6k-step fine-tune per
encoding) on 5 folds, about 4 GPU-hours after seed 1? It would be an exploratory follow-up, not
the pre-registered test. Details are in `stageB_groupmedian.md`.

**The raw-box result (2026-12-07).** Fold 0, inner split, 12 PA subjects. The rule fixed in
advance needed at least +0.03 on PA with at least 9 of 12 subjects better. No arm reached it:
- PA-only training: +0.005.
- Fine-tuning on PA: +0.019 (10/12). It costs AP 0.06.
- The all-runs control: +0.009.

Specialising alone adds +0.013 (10/12). The effect is real but too small to matter. Details are
in `stageB_groupmedian.md`.

**Stage 2 overall:**
- **Two seeds** tie the null (+0.001, +0.002). The two-seed ensemble adds +0.007 and does not
  change that.
- **AP** beats the null by +0.08, the same gain over the null that production has.
- **PA** falls short of the null; its eye signal limits it.
- **Unseen movies** cost about 0.05.

**Reflect:** what next?
1. Use R as the rest-data decoder, with AP runs as the main product and PA runs flagged by an
   eyeball-tSNR or field quality score.
2. The data-matched 75 % control (★★24).
3. A proposal for denoising the eyeball signal.
4. The 25-min box-round pilot (★★23).

## ★★24. Stage 2c: the decoder transfers to unseen movies, losing about 0.05 (2026-12-07)
Leave one movie out, fold 0, 16 subjects. Details are in `stageB_groupmedian.md`.
- **Unseen movie:** r 0.656 against 0.699 in-movie (−0.048, 16/16 subjects, p = 3e-5).
- **By encoding:** AP 0.699 (in-movie 0.747), PA 0.596 (0.638).
- **No collapse:** pretrained scores 0.06–0.19.
- **Reading:** the model reads the eyes, but about 7 % of its in-movie r is either
  movie-specific or due to 25 % less training data.

**Reflect:** run the data-matched control (75 % of runs drawn from all four movies, about
1 GPU-hour) to tell those two apart? For rest, the unseen-movie numbers are the honest
expectation.

## ★★23. PA: a new round of box placement probably cannot help; 2d tests the model side (2026-12-07)
You approved both PA levers (box placement, per-encoding models), AP-level accuracy for rest, and
the ★★22 calls. Details are in `stageB_groupmedian.md`, under the ninth round.

**What the evidence showed:**
- **Every PA test box is placed.** The deficit follows eyeball tSNR instead. That explains about
  two thirds of the AP/PA gap in gain over the null.
- **Topup leaves tSNR unchanged in boxes that were placed before and after** (0.98 ×). My earlier
  "topup ×1.5" came from mis-placed boxes, and I was wrong to quote it. This comparison used the
  old (Similarity) boxes; topup with the v050 registration is untested.
- **The extra PA noise is already in the raw EPI.** It depends on the subject: the deficit shows
  where the field compresses the eyes in PA. Half of 10 subjects have no deficit.

**Judgment calls:**
- **I have not run the box-round pilot.** It would re-cut 20 PA runs from the existing topup EPIs,
  in about 25 min of CPU. It can fix only seating at the box's top face (about 11 % of PA runs)
  and coverage, not tSNR.
- **Stage 2d (per-encoding) runs after the chain**, with an all-runs control and a pre-registered
  rule.

**Reflect:**
- Drop the box round, or run the 25-min pilot to close it with direct evidence?
- Is eyeball denoising, or a per-run quality weight for PA runs, worth a proposal?

## ★★22. Stage 2b: R ties the median null; it wins on AP and loses on PA (2026-12-07)
5 folds, seed 0, 76 outer test subjects. Details in `stageB_groupmedian.md` and `dash_gm_cv.html`.
- **Pre-registered verdict:** R does not beat the null over all subjects (Δr +0.001, p = 0.39).
- It beats pretrained deepMReye by +0.56 and loses to production by 0.03 (release gate: FAIL).
- **AP:** +0.080 over the null (82 % of subjects, p = 2e-6). That matches production's gain over
  the null on the same subjects (+0.077).
- **PA:** −0.059 (15 % of subjects better). Production also falls short on PA (−0.032).
- Every fold shows the same signs.
- PA predictions keep individual information (partial r 0.45 given the median). What they lack is
  a clean shared component.

**Judgment calls:**
- **I treat the all-subject tie as the verdict.** I don't count AP as a pass: the encoding split
  was a secondary scope, not the gate.
- **I let the approved chain run on** (2c, then 2b seed 1).
- **A free check once seed 1 lands.** Seed 1 uses a different split, so each subject gets a
  second held-out model. Averaging the two predictions is a legitimate two-model ensemble, which
  might sharpen the shared component that PA lacks.

**Reflect:**
- PA is the bottleneck for both label types. Is it worth another round of PA box placement, or
  per-encoding models?
- Is the use case for the group-median decoder, rest data, served well enough by AP-level
  accuracy?

## ★★21. Stage 2a: the regime fixes most of the gap; 2b runs R at lr 6e-5 (2026-12-07)
Fold 0, inner split (12 subjects), scored against own gaze. Details in `stageB_groupmedian.md`
and `dash_gm_stage2a.html`.
- R gives inner r 0.66–0.68, against 0.57 for stage-1 A (+0.09; better in 12/12 subjects,
  p = 0.0005).
- AP beats its inner null (+0.04).
- PA rises from 0.47 to 0.62 but stays below its null (0.71).
- The y flip matters only at initialisation. At a real lr the network re-learns the sign.

The pre-registered rule says go to 2b. **Judgment calls:**
- I took a3 (lr 6e-5) as the winner. It has the best inner r, but it beats 2e-5 by only
  +0.005 (p = 0.11).
- I kept the flip, which is neutral at this lr.

2b then gives the outer verdict on all 76 subjects. 2c, leave one movie out on fold 0, follows.
**Reflect:** is PA's remaining gap a training problem (more steps, per-encoding heads) or
box placement on PA? The PA box fix in August (r 0.10 → 0.70) shows PA is sensitive to it.

## ★★20. CV stage 1: arm A loses to the median null; the training regime is the cause (2026-12-06)
5 folds, seed 0, 76 GOOD subjects, prediction vs own gaze. **A r 0.611 vs median null 0.699
(Δ −0.082, p = 9e-10): does not beat the null.** It is level on AP (+0.028, p = 0.15) and loses on
PA (−0.21). It beats pretrained (+0.46) and fails the gate vs production (0.65 vs 0.74, n = 28).
Report: https://claude.ai/artifact/K7wrdFyQKYUBXSMHV4Sjyr · `dash_gm_cv.html`.

Diagnosis (`docs/superpowers/plans/2026-12-06-gm-training-regime.md`):
- the pretrained head's y is inverted relative to our labels (AP slope −0.54); see the ★3 correction;
- 5000 × 2e-6 barely moves the weights (about 1–2 %);
- PA needs real learning (production reached it at 15k steps, lr 2e-5).

**Reflect / decide:**
- Approve stage 2a? It runs on fold 0 with an inner split: the y flip; lr 2e-5 vs 6e-5 over 20k
  steps; and the flip vs no flip at a real lr. About 2–5 GPU-h on one T4.
- Settings chosen on an inner split of the training subjects, with per-fold early stopping,
  and fold 0's outer test reported as the fully clean estimate. OK?
- Leave-one-movie-out check (2c) against a decoder that learns movie time rather than the eye?
- Post-hoc amplitude calibration from inner-validation subjects (fixes dva, not r). OK?

**PI answered (2026-12-06):** *"Yeah move the data to ram. I want to follow your recommended
regime for the next iteration"*, then *"yes agreed on the entire proposal"*. So all four
points above are approved:
- the in-RAM loader;
- arm R (the regime);
- stage 2a on fold 0's inner split (a0–a4);
- per-fold best checkpoint on the inner split;
- 2c (leave one movie out);
- inner-validation calibration.

The inner split is 20 % of each fold's training subjects, with at least 3 GOOD runs per movie
(`gmeval.inner_split`, `gm_cv/inner/`). Runner: `bash scripts/stageB_gm_pipeline.sh stage2a`.

## ★★19. Phase-2 CV narrowed to two in-scanner traces (2026-12-05) — PI decided
The PI answered ★★18: *"None, we'll stay with GOOD. We can use the general correspondence
with the offline data as a validation but we'll keep everything based on in-scanner data."*
- No offline-precision cut, no trace D, no `offline_matched` pool; GOOD is the test pool.
- Training traces: **A** (GOOD) vs **U** (all usable in-scanner runs). B and C are out.
- The offline median validates (CV plan §5.1: r of labels, predictions and the decoded
  group path with B), and never decides.
- Grid: ≈ 45 fits, ≈ 20–40 GPU-h (was ≈ 59 / 30–60).

**Reflect:**
- My reading: "everything in-scanner" removes B and C as *training labels*, and keeps C's
  in-scanner part as U. Correct?
- GOOD itself is selected partly on r ≥ 0.5 with the offline C̄. I treat that as the offline
  data validating the test gaze. OK, or should GOOD drop that criterion?
- Tie-break: A (your round-2 "GOOD-only signal") if A and U are indistinguishable. OK?
- Approve CV stage 1 (≈ 6–12 GPU-h)?

**PI answers (2026-12-06, seventh round):** *"1. Yes, only GOOD 2. That's fine 3. What do you
mean? Let's see when we get there 4. Yeah go ahead. Make sure to select the right gpu since
I'm also running other stuff on one of the gpus"*
- 1 → train **only trace A** (the in-scanner GOOD median). U leaves the grid too, so the CV
  no longer compares traces: it asks whether A beats its nulls.
- 2 → GOOD keeps its r ≥ 0.5 criterion against the offline C̄; the test pool is unchanged.
- 3 → the A-vs-U tie-break is moot (no U).
- 4 → stage 1 approved and launched 2026-12-06 19:41. The pipeline picks an idle GPU by
  UUID (no foreign compute process, ≥ 10 GB free) and pins it, so it never shares the GPU
  running the PI's other job.

## ★★18. The offline experiment as a selection target: trace D and an offline-matched test pool (2026-12-05)
Per the PI's fifth round (docs/stageB_groupmedian.md):
- **The matched rule.** The usable in-scanner runs are cut on TRs kept until their
  single-run reliability (rho1) matches the offline runs': **TRs kept ≥ 0.615** keeps 70 %
  (353 runs; rho1 0.419 vs offline 0.412).
  - Given the target's SE, the cut lies anywhere from TRs kept ≥ 0.48 to ≥ 0.68.
  - Matching the offline experiment's *bad* runs (10th percentile) needs ≥ 0.72
    (277 runs).
  - A *typical* in-scanner run already matches an offline run without any cut.
- **Trace D.** The matched runs' median is A with 158 more runs (r 0.99 with A and C).
  The recommendation is not to train on it.
- **Test pool `offline_matched`.** The rule as a test pool: 347 runs / 127 subjects
  against GOOD's 193 / 76. It is selected without C̄, so it carries no reference bias.
  Proposed as the primary CV test pool.

**Reflect:**
- Which notion of offline precision: the rho1 match (0.615), the bad-run match (0.72), or
  the typical run (no cut)?
- Should `offline_matched` replace GOOD as the primary test pool?
- Is D a training arm, or is it dropped as ≈ A?

## ★★17. Three putative training traces, a data-quality report, a Phase-2 CV design (2026-12-05)
Per the PI's fourth round (docs/stageB_groupmedian.md):
- **Trace C:** the median of every usable in-scanner run (any tier) plus every offline run,
  123–132 + 19–21 per movie. It is the most reliable label (split-half 0.98–0.99), but it
  is trace A in effect: it correlates 0.98–0.99 with A, because the offline runs are
  outvoted 6 to 1.
- **The three compared:**
  - A GOOD in-scanner run is predicted equally well by C-LOO and A-LOO (r 0.70–0.72),
    and by B at 0.64–0.68.
  - The single-subject reliability of unselected in-scanner runs (0.35–0.38) is below
    the offline rig's (0.39–0.47).
  - GOOD's 0.45–0.49 is inflated by its selection on r with C̄.
- **Data quality:** `dash_gm_quality.html`, in `dash_gm_report.html` with everything else.
  - Drift is small: rest-block fixation drifts 0.3–0.4 dva per 10 minutes, and drift
    barely predicts agreement.
  - Edge time, jitter and the fraction of TRs kept do predict agreement.
  - No validation exists in the files.
- **CV design** (proposal, `docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md`):
  - 5 subject-grouped folds; A and C are rebuilt per fold without the test subjects.
  - Test pool: 193 GOOD runs from 76 subjects, scored on their own conservative gaze.
  - Paired comparisons; decision rule fixed in advance.
  - Stage 1 is about 10–20 GPU-hours.

**Reflect:**
- Should C weight the two datasets equally rather than by run count?
- Is the GOOD test pool acceptable, given its selection bias (the plan also scores an
  unselected pool)?
- Approve CV stage 1?

## ★★16. 500 Hz runs parsed, a fitted TR grid for single-marker runs, an offline twin trace (2026-12-05)
Per the PI's third round (docs/stageB_groupmedian.md):
- **HTARGET parsing.** The 68 remote-mode 500 Hz files broke pymovements. `read_asc` now parses a temporary copy without the head-target columns.
- **Fitted TR grid.** 49 runs carry only `TRIALID 1`, and 2 more lose their markers part-way. They get a grid fitted to the markers present (TR = 1000.058 ms on the EyeLink clock, the median over 600 full-marker runs). A present marker more than 100 ms off the grid rejects the run.
  - The markers themselves are rounded to the 60 Hz display frame (spacing 967 / 983 / 1000 / 1017 / 1033 ms), so they carry about ±17–33 ms of jitter anyway.
  - `scripts/validate_tr_grid.py` measures the cost of the fit on every full-marker run.
- **Recovered grading.** Stage A grades the recovered runs in a separate table (`usability_table_recovered.tsv`); the original table and the Stage-B pools are unchanged.
- **Switches.** Both are on by default and both are sweep arms: `synthetic_tr_grid` (the fitted grid) and `include_recovered` (the recovered GOOD runs join the pool).
- **Offline twin trace.** The offline replication (left eye, full 1920×1080 screen) goes through the same cleaner and reference code under one parameter set. `dash_gm_compare.html` sets the two medians side by side.
- **Centring.** Per-run median (it beat detrend on the sweep). Screen edges: the full screen, as before.

**Reflect:** the recovered runs enter a GOOD pool that Stage A graded with the same thresholds. The fitted-grid runs depend on the fixed clock: accept, or keep them out (`synthetic_tr_grid: false`)? Which of the two traces trains Phase 2, or both?

## ★★15. Group-median gaze reference: >50%-valid TRs, ≥150 ms dead zone, GOOD runs, swept (2026-12-04)
Per the PI's spec (Nau et al. 2025 recipe) and decisions of 2026-12-04, Phase 1 of the
group-median training:
- Removal: missing (NaN, 0/0, pupil ≤ 0) ∪ on/beyond-edge (raw px, inclusive) ∪ 2-D SG
  speed > 1000 °/s ∪ EyeLink blinks, with a ±150 ms dead zone and no interpolation.
- A TR keeps its median only if MORE than 50% of its *nominal* samples survive.
- Per-run median centring; a per-axis nanmedian across ≥ 10 GOOD-tier runs per TR.
- Flicker is a per-TR diagnostic.

Every parameter is variable (`--set`, `configs/gm_sweep.yaml`). `dash_gm_sweep.html`
ranks settings by r with the offline C̄ on common TRs, plus split-half and leave-one-out
r. Training (Phase 2) waits for the PI's choice. See docs/stageB_groupmedian.md.
**Reflect:** the sweep's suggestion vs the baseline; Q3 (centring), Q6 (screen edge vs
movie frame), Q7 (500 Hz runs).

## ★★14. The `euc` confidence gate was RETIRED from the release (2026-08-22)
`euc ≤ 1.6` came from the old AP model and does not transfer to the harmonized one: the
scale shifted (old median 1.39 → pooled 1.69 AP / 1.94 PA) and, once registration was fixed,
`euc` stopped predicting quality — corr(euc, r-vs-C̄) = **+0.007** AP / **+0.013** PA (was
−0.34), with median quality flat across every threshold (0.520 at ≤1.6, 0.528 at ≤2.6).
Keeping it would have discarded ~75% of runs for no measurable gain. The release now gates on
**placement alone**, the signal validated against ground truth; `euc` ships as an advisory
per-TR channel. **Reflect:** accept placement-only gating, or do you want a second
quality signal before release (e.g. an r-vs-C̄ floor — noting that conflates idiosyncratic
viewing with error)? → `dash_salvage_all`.

## ★★13. Release gate must include box placement — 10 shipped runs are wrong (2026-08-21)
`euc` is blind to a mis-placed eyeball box. Of the 233 AP runs released as trusted, **10 have
a clipped box and ~0 accuracy** vs C̄. Adding `edge_frac ≤ 0.05` (`hcpet.regqa`) removes
exactly those. **Reflect:** approve adding the placement gate to the release criteria and
re-issuing the AP salvage coverage table. → `dash_regqa`, `stageB_production.md` §5c.

## ★11. Salvage trust gate: `euc ≤ 1.6`, calibrated on held-out GOOD
The released no-EyeLink AP traces are gated by the model's own predicted error (euc↔accuracy
corr −0.91 on held-out runs); 1.6 keeps 233/295 runs (79%), trusted median r-vs-C̄ 0.53.
**Reflect:** is 1.6 the right operating point, and do the 62 untrusted runs ship flagged or as
`missing`? → `dash_salvage_apply`.

## ★12. PA (MOVIE2/3) disposition — topup RULED OUT (2026-08-21); gate decision open
The full-cohort corrected-on-corrected experiment (88/88 runs corrected) gave held-out
median r +0.100 → +0.036: **topup does not rescue PA**, and it destroys the confidence gate
(corr(euc,accuracy) −0.57 → −0.05). The live question is now the release rule: a strict
`euc ≤ 1.70` gate on the *uncorrected* PA model ships ~30% of runs at worst-case r ≈ +0.67,
but that threshold was read off the same 10 runs. **Reflect:** validate the gate on
independent runs and ship ~30% of PA, or ship PA as `missing` until the seed-ensemble
experiment reports? → `dash_pa_decision`, `stageB_production.md` §5b.

## 13. Validation-clip repeats are not interchangeable (offline: ISC 0.61→0.42)
Any analysis pooling the four repeats as identical presentations (ISC noise ceilings, C̄ on
the validation clip) should model or restrict repeat. **Reflect:** which convention for the
release. → `dash_testretest`.
