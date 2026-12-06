# Group-Median Training, Phase 2: CV Design to Choose Between Two In-Scanner Training Traces

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** design + task plan, 2026-12-05, **revised the same day after the PI's sixth round** (§0): everything is based on in-scanner data, and the offline data serve only as validation. It **revises** `2026-12-04-gm-phase2-training.md` (the "old plan"); the old plan's trainer, scorer and orchestration are reused, and §9 lists what changes. Phase 2 still starts only after the PI signs off Phase 1.

> **Seventh round (2026-12-06), narrows this further:** *"Yes, only GOOD"*. Only trace **A** is trained; trace U is dropped, so the A-vs-U comparison below (§1, §5, §7) is not run. The CV asks whether A beats the median-as-prediction null, pretrained deepMReye and production on the GOOD test pool. Stage 1 (seed 0, five folds) was approved and launched the same day. The sections below are kept as designed; read "A vs U" as "A vs its nulls".

**Goal:** Decide, with leakage-free paired cross-validation, which of two in-scanner population-median gaze traces (A: GOOD runs; U: every usable run) makes the better deepMReye training label. Every model is trained on a population median and tested on held-out subjects' **own** GOOD in-scanner gaze. The offline median is a validation reference only.

**Architecture:**
1. One frozen subject-level fold table is shared by both traces, every seed and arm, so every comparison is paired on the same test runs.
2. Both traces are rebuilt per fold without the fold's test subjects.
3. The old plan's 0.5.0 trainer runs once per (trace × fold × seed × training-EPI arm).
4. One scorer measures:
   - prediction vs own gaze;
   - against nulls: the median-as-prediction, pretrained deepMReye and production;
   - residual (individual) decoding;
   - **validation** against the offline median (B), which no model trains or selects on.

**Tech Stack:** numpy, scipy, polars, matplotlib, pytest; the `deepmreye` pixi env (deepMReye 0.5.0, Keras 3); `just`.

**Spec:**
- The PI's requests of 2026-12-04 and 2026-12-05 (four rounds), the decisive ones verbatim in §0.
- `docs/stageB_groupmedian.md`.
- The old plan's Appendix A (training recipe = Nau et al. 2025, arm A).

## Global Constraints

The old plan's Global Constraints hold unchanged, in particular:
- **Boxes:** from `data/generated/stageB_all_v050` (deepMReye 0.5.0).
- **Placement gate:** `regqa/boxes.parquet` with `arm == "v050"`. Never overwrite `regqa/placement.csv`.
- **Environments:** the analysis env writes csv/npy, and the deepmreye env reads only those.
- **Data:** no commits under `data/`, `results/` or `logs/`.
- **Thresholds:** every one lives in `configs/qa.yaml` (`conservative:`), plus a new `cv:` block (Task 1).

The traces are built by the same conservative pipeline and parameters as Phase 1, so a trace differs only in **whose** gaze enters the median.

---

## 0. The requests

Fourth round (2026-12-05), which set up the comparison:

> I thought it might be nice to create a third putative training set based on all possible valid traces, even combining in scanner and offline gaze samples for maximal median robustness. So for our training sweep we could use those main 3 versions of the training data. Perhaps you can already in parallel make a plan for the train/test CV splits we'll need to create to adjudicate between the different training traces? We'll need plenty of high quality single subject gaze traces in scanner to test on. So train on those population medians, test on single subject data with good gaze traces

Sixth round (2026-12-05), answering ★★18 (the offline-matched cut, trace D, the `offline_matched` test pool), which narrows it:

> None, we'll stay with GOOD. We can use the general correspondence with the offline data as a validation but we'll keep everything based on in-scanner data.

**What the sixth round changes:**
- **No offline-precision cut**, no trace D, no `offline_matched` test pool. The titration (`just gm-titrate`) stays a Phase-1 diagnostic.
- **Test pool: GOOD**, as before.
- **Training labels: in-scanner only.** B (offline) and C (in-scanner + offline) leave the training grid. C's in-scanner part stays, as trace **U**.
- **The offline median B becomes a validation reference** (§5.1). Nothing is trained, selected or tuned on it inside Phase 2.

## 1. The two training traces, and the validation reference

| Trace | Who enters the median (per movie, per TR nanmedian, ≥ `min_contrib`) | Fold-dependent? | Size per movie |
|---|---|---|---|
| **A — in-scanner GOOD** | In-scanner runs graded GOOD by Stage A, including the recovered 500 Hz / fitted-grid runs (`include_recovered: true`), that keep ≥ `contrib_min_tr_frac` (0.25) of their TRs. This is the PI's round-2 choice ("signal from GOOD-only runs"). | **Yes**: the fold's test subjects are removed. | 44–59 runs |
| **U — in-scanner usable** | Every *usable* in-scanner run that passes the same contributor rule, whatever its Stage-A tier: trace C without the offline runs. | **Yes**: the fold's test subjects are removed. | 119–132 runs |
| *B — offline (validation only)* | Every offline-replication run that cleaned (left eye, desktop EyeLink): 21 other people. | No: nobody in it is ever an HCP test subject. | 19–21 runs |

**What the A–U comparison asks.** Is a label from fewer, selected runs (A) better or worse than one from 2.5× as many unselected runs (U)?
- **U is the purely in-scanner label.** A's selection includes Stage A's r ≥ 0.5 with the offline C̄, so the offline data already enter A as a validation gate, while U uses no external reference at all.
- **Expect a close race.** In Phase 1, A and the U-dominated C correlate 0.98–0.99. A GOOD run is predicted equally well by C-LOO and A-LOO (r 0.70–0.72).

**Retired from the grid (sixth round):** B and C as training labels, the proposed trace D (≈ A with 158 more runs, r 0.99), and the `combined_offline_scale` arm, which only C needed.

## 2. The test pool

**Rule (a test run).** All of the following hold:
1. **Stage-A GOOD**, from `results/dashboard/run_table.csv`, or a GOOD tier in `data/generated/usability_table_recovered.tsv`.
2. **Phase-1 ground truth:** it cleaned, passed the clock/marker or fitted-grid gate, and is `usable` in `gm/conservative_qa.tsv`.
3. Its conservative **`content_frac` ≥ `test_min_content_frac`** (0.5): at least half its movie-content TRs are valid after the PI's > 50 % rule.
4. A **placed deepMReye 0.5.0 box** (`regqa/boxes.parquet`, `arm == "v050"`, `placed`).

A *test-eligible subject* has ≥ 1 test run.

**Counts (2026-12-05).** The query is §2.1 below.

| Pool | Runs | Subjects | MOVIE1 | MOVIE2 | MOVIE3 | MOVIE4 |
|---|---|---|---|---|---|---|
| Stage-A GOOD, original (2026-12-04) | 145 (144 after the recovered table re-grades one) | 57 | 36 | 34 | 45 | 29 |
| **GOOD incl. recovered** | **199** | **78** | 46 | 48 | 61 | 44 |
| … ∩ placed v050 box | **195** | **77** | 46 | 47 | 58 | 44 |
| … ∩ content_frac ≥ 0.5, original runs only (old QA) | 142 of 142 placed original | 56 | 36 | 34 | 43 | 29 |
| **Test pool** (∩ conservative-usable ∩ content_frac ≥ 0.5, after the 2026-12-05 re-clean) | **193** | **76** | 46 | 47 | 56 | 44 |
| Stage-A basic gates only (valid ≥ 0.70, on-screen ≥ 0.85, interp ≤ 0.30, clock OK; no C̄ correlation) ∩ placed | 219 | 79 | 50 | 50 | 60 | 59 |

**Details behind the counts:**
- **One overlap.** The recovered table re-grades one original GOOD run (130518 MOVIE3: only 157 content TRs on the markers, GOOD again on the fitted grid). The GOOD set is therefore **199 unique runs, not 200**.
- **Runs per subject** in the GOOD ∩ placed pool: 18 subjects have 1 run, 20 have 2, 19 have 3, and 20 have 4.
- **Encodings:** 90 AP runs (MOVIE1/4) and 105 PA runs (MOVIE2/3).
- **The content_frac gate removes 2 recovered runs** (measured after the re-clean): 130518 MOVIE3 (content_frac 0.18) and 186949 MOVIE3 (0.01). Both recordings stop early; Stage A graded them GOOD on the few TRs they have. Over the 195 placed GOOD runs content_frac has a 5th percentile of 0.76 and a median of 0.94.
- **Before the re-clean the gate barely bit.** Among placed original GOOD runs, content_frac has a 5th percentile of 0.78 and a median of 0.94, so the gate removed none of the 142. The tighter 0.75 variant removes 1 run.
- **Production-fair subset.** Of the 77 eligible subjects, 49 were in production's training cohort (`stageB_mm_syn/cohort.csv`, role `train`). **28 subjects / 73 runs were never trained on by production**, including its 8 held-out subjects. Only these give a fair comparison with production (baseline iii). The old plan also excludes `PROD_LEAKY_SUBJECTS` = {130518, 145834}.

**GOOD is the test pool (PI, sixth round: "we'll stay with GOOD").** The decision rule (§7) uses only GOOD.

**The selection-bias caveat, and a diagnostic for it.**
- **The bias.** Stage-A GOOD requires r ≥ 0.5 with the offline C̄ on both axes. That pre-selects test subjects whose gaze follows the shared, stimulus-driven path, and it favours median-trained models in general. It treats A and U alike, so the paired A–U comparison is fair; the *absolute* scores are optimistic.
- **Diagnostic pool, `quality`** (reported, not decisive): the Stage-A *basic gates only* (no C̄ correlation), ∩ placed ∩ `content_frac` ≥ 0.5, ≈ 219 runs / 79 subjects before the content gate. It costs no GPU time: the predictions exist for every held-out run, so only the scorer changes.
- **Folds.** The folds are built over the union of both pools, so every subject of either pool is held out exactly once per seed.

**Considered and declined (sixth round):** the `offline_matched` pool (usable, TRs kept ≥ 0.615; 347 runs / 127 subjects).

### 2.1 Count query (read-only; reproduces the table)

```python
import polars as pl
S = {"subject": pl.String}
ut  = pl.read_csv("data/generated/usability_table.tsv", separator="\t", schema_overrides=S)
rec = pl.read_csv("data/generated/usability_table_recovered.tsv", separator="\t", schema_overrides=S)
box = (pl.read_parquet("data/generated/regqa/boxes.parquet")
         .filter(pl.col("arm") == "v050").select("subject", "movie", "placed"))
cols = ["subject", "movie", "tier", "valid_fraction", "on_screen_fraction",
        "interpolated_fraction", "clock_ok"]
st = pl.concat([ut.join(rec.select("subject", "movie"), on=["subject", "movie"], how="anti")
                  .select(cols).with_columns(pl.lit(False).alias("recovered")),
                rec.select(cols).with_columns(pl.lit(True).alias("recovered"))],
               how="vertical_relaxed").join(box, on=["subject", "movie"], how="left")
good = st.filter(pl.col("tier") == "good")                              # 199 runs, 78 subjects
pool = good.filter(pl.col("placed").fill_null(False))                   # 195 runs, 77 subjects
print(pool.group_by("movie").agg(pl.len(), pl.col("subject").n_unique()).sort("movie"))
```

## 3. Folds

| Choice | Value | Why |
|---|---|---|
| Unit | **Subject.** All of a subject's runs, all 4 movies, including runs without eye tracking, are test or train together. | A subject's 4 movies share anatomy, box placement and viewing style. Splitting them leaks the subject into training through both the EPI and the median. |
| K | **5** | 77 eligible subjects → ≈ 15 test subjects (≈ 39 test runs) per fold, so every eligible subject is tested once per seed. Each fold's training set loses only ≈ 8 % of the 184 placed subjects. Trace A's smallest movie median (MOVIE4: 44 GOOD runs) keeps ≈ 35 contributors, well above `min_contrib` = 10. LOSO would cost 77 fits per trace. |
| Stratification | The stratum is `encodings × n_test_runs` (as in the old plan's `assign_folds`). Then every fold is checked for ≥ 5 test runs **per movie**, ≥ 1 test run at **500 Hz**, ≥ 1 on a **fitted grid**, and ≥ 4 **production-fair** subjects. On failure, the next seed offset is tried, and the offset is recorded. | Every fold tests every movie and every acquisition type, so per-movie and per-rate scores come from all folds. |
| Seeds | **2** (0, 1) for the main grid; a 3rd only if the decision is within noise (§7). | Training stochasticity (augmentation, batch order) and the fold draw both vary between seeds. |
| Sharing | **One folds table for both traces and both EPI arms.** | Paired comparison: the same test runs, the same held-out subjects, and the same training EPI. Only the label differs. |
| Never-tested subjects | `fold = -1`: no eligible gaze, or no eye tracking at all. They train in every fold. | Labels are population medians, so training needs no own gaze (§4). |

**The folds file** `data/generated/gm_cv/folds.tsv` has one row per (seed, subject) and is written once, then frozen; the script refuses to overwrite it without `--force`.

| Column | Type | Meaning |
|---|---|---|
| `seed` | int | 0, 1, … |
| `subject` | str | HCP id |
| `fold` | int | 0..K-1, or -1 = never tested (trains in every fold) |
| `test_pool_good` | bool | subject has ≥ 1 test run under the GOOD rule (§2) |
| `test_pool_quality` | bool | … under the basic-gates rule |
| `n_test_runs` | int | test runs (GOOD rule) |
| `movies_tested` | str | e.g. `MOVIE1,MOVIE3` |
| `encodings` | str | `AP`, `PA` or `AP+PA` |
| `stratum` | str | `encodings|n_test_runs` |
| `has_500hz`, `has_fitted_grid` | bool | any test run at 500 Hz / on a fitted TR grid |
| `in_prod_train` | bool | in production's training cohort |
| `prod_fair` | bool | `not in_prod_train and subject not in PROD_LEAKY_SUBJECTS` |
| `seed_offset` | int | the re-draw offset used to satisfy the fold checks |

Its companion `data/generated/gm_cv/test_runs.tsv` has one row per (seed, fold, subject, movie) test run, with columns `pool` (`good` / `quality`), `encoding`, `srate`, `tr_grid`, `content_frac`, `box` (path).

The generator is **`scripts/build_gm_folds.py`** (`just gm-folds`), using `hcpet.gmeval.assign_folds` (old plan, Task 1).

## 4. Leakage rules and the training EPI

| Route | Rule |
|---|---|
| **Label** (A, U) | Fold k's median for every movie is recomputed **without any run of fold k's test subjects**, including their non-GOOD runs, which U would otherwise include. The builder asserts this: none of the fold's test subjects appears in the fold's contributor list. |
| **Validation reference** (B) | One offline median for all folds. Its people are never HCP test subjects. It is never a label, a selection criterion or a tuning target in Phase 2. |
| **MRI** | Fold k trains on **no run of its test subjects**, in any movie. |
| **Parameters** | The conservative parameters are fixed before Phase 2 (PI sign-off). No threshold is tuned on test scores, except through the pre-declared arms below. |
| **Selection** | The GOOD tier uses C̄ (offline). It is a property of the test runs, not a model input: this is where the offline data validate the test gaze. The `quality` pool shows the bias (§2). |

**Training EPI.** The labels are population medians, so a training run needs only a placed box. Its subject needs no usable gaze of their own; that is the point of the recipe. The no-EyeLink subjects therefore train too.

| EPI arm | Training runs per fold | Note |
|---|---|---|
| **`epi_all`** (default) | All placed v050 runs (699 runs / 184 subjects) minus the fold's test subjects: **≈ 640** | Most data. Risk: a subject who did not watch (eyes closed, drowsy) is paired with the movie median, which is label noise. |
| **`epi_gazeok`** | Placed runs whose own gaze passes the Stage-A **basic gates** (no C̄ correlation), minus the test subjects: **≈ 175** | Labels are plausible for these runs (the eyes were open and on screen). About 4× less data. |

`epi_gazeok` is a sweep arm; it is run in stage 2 only (§7).

## 5. Scoring

Per test run, on movie-content TRs (primary) and all TRs (secondary), with ≥ `min_scored_trs` (100) TRs finite in both series:
- the prediction per TR is the median of its 10 sub-TR outputs;
- both series are **centred per run** (median) before scoring.

| Score | Definition | Role |
|---|---|---|
| `r_own_x`, `r_own_y`, `r_own` | Pearson r(pred, own conservative path) per axis; `r_own` = mean of x and y | **Primary** |
| `euc_own` | median Euclidean error (dva), centred | Primary (absolute) |
| `null_med_T` | r(fold median of the **trained** trace T, own): the median itself used as the prediction | **Stimulus-only null.** deepMReye must beat it, because every subject watches the same movie. |
| `gain_over_null` | `r_own − null_med_T` | What the MRI adds |
| `null_best` | max over traces A and U of r(fold median, own) | Trace-agnostic null: the best either label could do without MRI |
| `resid_T` | r(pred − median_T, own − median_T), per axis then averaged | **Individual decoding** beyond the shared path |
| `partial_all` | partial r(pred, own \| median_A, median_U) | Trace-agnostic version of `resid_T`, comparable across traces |
| `r_med_T` | r(pred, fold median_T) | Leakage-free analogue of Nau et al.'s in-sample metric |

**Aggregation:**
- **Per subject:** the Fisher-z mean of its test runs.
- **Then per pool:** GOOD and quality, overall, by encoding, by movie, by rate (500 / 1000 Hz) and by grid (markers / fitted).

**Paired comparison A vs U:**
- **Test.** Over subjects (the same subjects in both traces), take each subject's mean over seeds, then run a Wilcoxon signed-rank test on the per-subject differences. With one pair there is no multiplicity correction.
- **Effect sizes:** the median Δr with a subject-bootstrap 95 % CI (2000 resamples), and the matched-pairs rank-biserial correlation.

**Baselines and ceilings, scored on the same test runs:**
1. **Median-as-prediction** (`null_med_T`, `null_best`), above.
2. **Pretrained deepMReye** without fine-tuning (`datasets_1to6.h5`, the old plan's `pretrained` arm), once per fold. It does not depend on the trace.
3. **Production** (individually trained, `stageB_mm_syn/pred`, `salvage_syn/pred`). It is scored only on the **production-fair** subset (28 subjects / 73 runs) and is reported with that caveat. The old plan's release gate (paired median r ≥ production per encoding) stays.
4. **Ceilings:**
   - **Median ceiling:** r(fold median, own), the same as `null_med_T`. A label-only model is bounded by it in the limit of perfect stimulus decoding.
   - **Test–retest ceiling:** the ~83 s validation montage is identical at the end of all four movies (`hcpet.segments`). For a subject with ≥ 2 test runs, r(own gaze on the montage in run i, in run j) bounds how reproducible an individual's own path is. A model cannot be expected to track idiosyncratic gaze beyond it.

### 5.1 Validation against the offline experiment (PI, sixth round)

The offline median B comes from 21 other people on a desktop EyeLink, so it is independent of every HCP subject, EPI and label. It validates; it never decides (§7).

| Score | Definition | Reads as |
|---|---|---|
| `r_off_label_T` | r(fold median_T, B), per movie | How much of the in-scanner label is the shared viewing path that a bespoke experiment measures. Phase 1: A–B 0.87–0.93 per axis. |
| `r_off_pred` | r(pred, B), per test run | A prediction should follow the offline path about as well as the run's own gaze does (Phase 1, a GOOD run vs B: median 0.64–0.68). |
| `r_off_own` | r(own, B), per test run | The same for the run's own gaze: the reference for `r_off_pred`. |
| `r_off_group` | r(nanmedian of all held-out predictions per movie and TR, B) | Population-level check: the decoded group path against the offline group path. |

**Flags** (reported on the dashboard, not used to pick a trace): a trace whose `r_off_pred` falls clearly below `r_off_own` (paired median difference < −0.05) or whose `r_off_group` falls below its label's `r_off_label_T`.

## 6. Secondary splits

| Split | Design | Why | Cost |
|---|---|---|---|
| **Held-out movie** | Folds × movie: train on 3 movies' EPI and labels (still minus the fold's test subjects), test the fold's subjects on the 4th movie. The validation montage TRs are **excluded from scoring**, because they occur in all 4 movies and so were seen in training. | Generalisation to unseen content: the precondition for rest-state decoding (the long-term goal). Traces may rank differently here: a median that fits one movie's idiosyncrasies may not transfer. | 4 fits per trace per fold-group; run with K=5 subject folds merged into one test set per movie, so 4 fits × 2 traces = 8 fits at seed 0 |
| **Encoding** | No separate training. Report every score by AP (MOVIE1/4) vs PA (MOVIE2/3). Production's AP/PA gap (held-out 0.815 vs 0.697) is the reference. | The phase-encoding direction changes the eyeball distortion. | 0 |
| **Noise ceiling** | Split-half reliability of each trace (`compare_gaze_references.py` curves), and the per-subject test–retest on the validation montage (§5) | Tells how much room is left | 0 (CPU) |

## 7. Compute, the sweep grid, and the decision rule

**Cost per fit**, from production logs and the old plan:
- **Fit:** production's fine-tune ran 1500 steps in ~3 min on the T4 (≈ 0.12–0.19 s/step, without augmentation). Arm A (5000 steps, augmented) is ≈ 10–40 min; the old plan's Task 9 smoke measures it.
- **npz build:** ≈ 5 s/run × ~640 runs in a process pool ≈ 5–10 min, ≈ 57 GB transient per fold.
- **Prediction:** ≈ 40 test runs, a few minutes.
- **Total:** ≈ **0.5–1 GPU-h per fit** with the T4 alone.

**Re-labelling instead of rebuilding.** The npz holds both X and y, and only y differs between traces. Task 6 adds a label swap that rewrites y in a copy without re-normalising X, so the two traces share one build per fold. Its speed must be measured.

| Stage | Grid | Fits | GPU-h (≈) |
|---|---|---|---|
| 0. Smoke | trace A, `sched_paper`, fold 0, 200 steps | 1 | 0.25 |
| 1. Main | 2 traces (A, U) × 5 folds × seed 0 × `epi_all`, + pretrained × 5 folds (prediction only) | 10 + 5 | 6–12 |
| 2a. Seeds | the 2 traces × 5 folds × seed 1 | 10 | 5–10 |
| 2b. EPI arm | the 2 traces × 5 folds × seed 0 × `epi_gazeok` | 10 | 3–8 (smaller sets) |
| 2c. Held-out movie | 2 traces × 4 movies × seed 0 | 8 | 4–8 |
| 3. Release | the winner, all subjects (`foldall`) | 1 | 1–2 |
| **Total** | | **≈ 45** | **≈ 20–40** (≈ 1–2 days on one T4) |

With B and C out of the grid (sixth round), the total drops from ≈ 59 fits / 30–60 GPU-h.

**Outputs** (none committed):

```
data/generated/gm_cv/
  folds.tsv, test_runs.tsv                     frozen (§3)
  medians/<trace>/seed<s>/fold<k>/<MOVIE>{,_n,_mad}.npy, contributors.tsv
  labels/<trace>/seed<s>/fold<k>/<MOVIE>.npy    [n_TR, 10, 2] (replicate_label)
  train_runs/seed<s>/fold<k>_<epi>.csv          subject, movie, encoding, box, label
  fold_support.tsv                              per trace × seed × fold × movie: min/median n, frac TRs labelled
  scores/run_scores.tsv, subject_scores.tsv, paired.tsv, ceilings.tsv
data/generated/stageB_gm/<trace>_<epi>_A/seed<s>/fold<k>/   weights, pred/, TRAIN.done
results/dashboard/dash_gm_cv.html
```

**Decision rule** (pre-registered here, before any score is seen):
1. **Primary:** per-subject `r_own` on content TRs, test pool GOOD, `epi_all`, averaged over seeds 0–1.
2. **A trace wins** if it beats the other with a paired Wilcoxon p < 0.05 **and** a median Δr ≥ 0.02 (a bootstrap CI that excludes 0). It must also not be worse on `euc_own` by more than 0.05 dva.
3. **Otherwise, a tie.** The tie-breaks, in order:
   1. held-out-movie `r_own` (generalisation);
   2. `partial_all` (individual decoding);
   3. **A**, the PI's round-2 choice ("signal from GOOD-only runs").
4. **Any trace must beat its own `null_med_T`** (paired, p < 0.05) to be useful at all. If neither does, report it and stop before a release fit.
5. **Reported, not decisive:** the `quality` pool (§2) and the offline validation flags (§5.1). A winner that raises an offline flag is reported as such to the PI.
6. The PI makes the final call. The rule above is the recommendation the dashboard prints.

## 8. Tasks

The old plan's Tasks 1–3 (`gmeval`: `assign_folds`, scoring, `classify_runs`, `plot_paired_scores`), 5 (trainer), 6 (scorer) and 7 (orchestration) are still needed. Do them first, with the changes listed in §9. The tasks below are new, or replace old Task 4.

### Task 1: `cv:` config block

**Files:** modify `configs/qa.yaml`, `src/hcpet/config.py`, `tests/test_config.py`.

**Interfaces:** produces `CvParams` (frozen, `extra="forbid"`) with the fields `k: int = 5`, `seeds: list[int] = [0, 1]`, `test_pools: list[Literal["good","quality"]]`, `traces: list[Literal["A","U"]] = ["A", "U"]`, `epi_arms: list[Literal["all","gazeok"]]`, `min_test_runs_per_movie: int = 5`, `validation_reference: Path` (the offline median directory, `gm_offline/reference/median`), and `load_cv_config()` (strict, like `load_conservative_config`).

- [ ] Write the failing test: `load_cv_config()` matches the yaml; an unknown key raises.
- [ ] Implement the `cv:` block and the model; run `uv run pytest tests/test_config.py -q`.
- [ ] Commit `feat(config): cv block for the Phase-2 trace comparison`.

### Task 2: Test pools and fold checks (`gmeval`)

**Files:** modify `src/hcpet/gmeval.py` and `tests/test_gmeval.py`.

**Interfaces:**
- Consumes `classify_runs`, `assign_folds` (old Tasks 1–2) and the Stage-A tables.
- Produces:
  - `test_pools(stage_a, conservative_qa, placement, *, params) -> pl.DataFrame`, which adds `pool_good` and `pool_quality` per run;
  - `fold_checks(folds, test_runs, *, min_per_movie) -> list[str]`, the failures;
  - `assign_checked_folds(...) -> (folds, seed_offset)`.

- [ ] **Tests:**
  - a 500 Hz-free fold fails the check;
  - re-drawing is deterministic;
  - a subject's runs never split across folds.
- [ ] Implement, run the tests, then commit.

### Task 3: `scripts/build_gm_folds.py` (`just gm-folds`)

**Interfaces:**
- **Reads** `run_table.csv`, `usability_table_recovered.tsv`, `gm/conservative_qa.tsv`, `gm/reference/runs.tsv` (`content_frac`), `regqa/boxes.parquet` (v050) and `stageB_mm_syn/cohort.csv`.
- **Writes** `gm_cv/folds.tsv` and `test_runs.tsv` (§3). It refuses to overwrite without `--force`.
- **Prints** the per-fold table: subjects, runs per movie, 500 Hz, fitted, prod-fair.

- [ ] Write the script, run it, and paste the per-fold table into `docs/stageB_groupmedian.md`.

### Task 4: Fold-wise medians for traces A and U (`scripts/build_gm_cv_medians.py`)

**Interfaces:**
- **Reuses** `hcpet.conservative.group_median_path`, `center_run`, `replicate_label` and `classify_truth` (with `recovered_good`).
- **Contributors** come from `gm/reference/runs.tsv` (A: `contributor` under `truth_pool=good`; U: under `truth_pool=usable`). No offline run enters a label.
- **Writes** the §7 `medians/`, `labels/`, `fold_support.tsv` and `contributors.tsv`.

**Steps:**
- [ ] **Pure helper** `fold_median(stack, subjects, exclude, *, min_contrib)` in `hcpet.gmcompare`. Test: excluded subjects never contribute, and excluding nobody reproduces the Phase-1 median.
- [ ] **Leakage assertion** in the script: `contributors ∩ fold test subjects = ∅` for A and U.
- [ ] **Support check:** fail loudly if any trace × fold × movie labels fewer than 90 % of TRs.
- [ ] Commit.

### Task 5: Training run lists for both EPI arms

**Steps:**
- [ ] Extend Task 4's script (or the old plan's `build_group_median.py`, if already written) to write `train_runs/seed<s>/fold<k>_{all,gazeok}.csv`. The columns are the old plan's (`subject, movie, encoding, box, label`), with `label` pointing at the trace's label file.
- [ ] Test that no test subject appears in a training list.

### Task 6: Trainer changes (`scripts/stageB_gm_train.py`, old Task 5)

**Steps:**
- [ ] Add `--trace {A,U}`, `--seed`, `--epi {all,gazeok}`. The output directory becomes `stageB_gm/<trace>_<epi>_<arm>/seed<s>/fold<k>/`, and `keras.utils.set_random_seed(seed)` is called.
- [ ] **Label swap:** `relabel_npz(src, dst, label)` copies a built npz with new labels. Measure it against a rebuild on 10 runs. If it is ≥ 3× faster, build X once per (seed, fold, epi) and relabel per trace.
- [ ] Extend the fingerprint in `TRAIN.done` with trace, seed and epi.

### Task 7: Scorer (`scripts/stageB_gm_validate.py`, old Task 6) → `scripts/score_gm_cv.py`

**Steps:**
- [ ] **New metrics:** `null_med_T`, `null_best`, `gain_over_null`, `resid_T` and `partial_all` (§5), added to `gmeval.score_run` with synthetic tests:
  - `resid_T = 0` when pred = median;
  - `partial_all` is invariant to which trace trained the model.
- [ ] **Offline validation** (§5.1): `r_off_label_T`, `r_off_pred`, `r_off_own`, `r_off_group` against the Phase-1 offline median (`cv.validation_reference`), and the two flags. Test: a prediction equal to B gives `r_off_pred = 1`.
- [ ] **Per-subject aggregation** (Fisher z), GOOD and `quality`, and the paired Wilcoxon + bootstrap + rank-biserial for A vs U.
- [ ] **Test–retest ceiling** on the validation montage (`ceilings.tsv`).
- [ ] **Production** only on `prod_fair`.

### Task 8: Dashboard `dash_gm_cv.html`

**Steps:**
- [ ] **Score figures:**
  - the per-trace distributions of `r_own` and `gain_over_null`;
  - paired-difference plots (`plot_paired_scores`);
  - scores by movie, encoding and rate;
  - the held-out-movie panel;
  - ceilings;
  - the offline validation panel (§5.1).
- [ ] **Verdict** line from the §7 rule.
- [ ] **Links:** link the dashboard from the status site and the Phase-1 dashboards artifact.

### Task 9: Orchestration and compute

**Steps:**
- [ ] **Recipes:** add `just gm-folds`, `gm-cv-medians`, `gm-cv-train TRACE EPI SEED FOLD` and `gm-cv-score` to `justfile` and `scripts/stageB_gm_pipeline.sh` (GPU pick, fingerprints, `logs/`).
- [ ] **Run stages 0 → 1, then stop.** Score, report to the PI, and run stage 2 only on approval.

## 9. What changes relative to the 2026-12-04 Phase-2 plan

| Old plan | Now |
|---|---|
| One label: the GOOD median (trace A), with arms = training schedules (A = paper, B = production schedule). | **Two in-scanner traces** (A = GOOD, U = usable) × the paper schedule; the offline median is validation only (sixth round). The old plan's "arm A/B" (schedule) is renamed `sched_paper` / `sched_prod`; `sched_prod` stays conditional, as before. |
| Test-eligible = ground truth ∩ placed ∩ content ≥ 0.5 (≈ 58 GOOD subjects). | The same rule, but GOOD now includes the **55 recovered** runs: ≈ 77 subjects / ≈ 195 runs. GOOD decides; the unselected `quality` pool is reported. |
| Placed count "≈ 704" (0.3 arm). | v050 arm: **699 placed of 725**, 184 subjects (measured 2026-12-05). |
| `folds.csv`, one seed. | `gm_cv/folds.tsv`, 2 seeds, checks per movie, 500 Hz and fitted grid; shared by all traces. |
| Nulls: pretrained, production. | Plus **median-as-prediction** per trace and best-of-two, the residual / partial decoding scores, the validation-montage test–retest ceiling, and the **offline validation** scores (§5.1). |
| Release gate vs production per encoding. | Unchanged, applied to the winning trace. |

## Self-review

- **Spec coverage:**
  - the two in-scanner traces, and the sixth round's "keep everything based on in-scanner data": §1, §4 (no offline run in any label or selection inside Phase 2);
  - "we'll stay with GOOD": §2, §7 (GOOD alone decides);
  - "the general correspondence with the offline data as a validation": §5.1, §7 point 5;
  - "plenty of high quality single subject gaze traces in scanner to test on": §2, ≈ 195 runs / 77 subjects, vs 142 / 56 before the 500 Hz recovery;
  - "train on population medians, test on single subject data": §4 and §5;
  - adjudication: §5 and §7.
- **Counts still to confirm:** the recovered runs' conservative `content_frac` arrives with the 2026-12-05 re-clean. Task 3 prints the final numbers.
- **Type names:** consistent with the old plan's `gmeval` (`assign_folds`, `classify_runs`, `score_run`, `paired_wilcoxon`, `subject_bootstrap_ci`).
