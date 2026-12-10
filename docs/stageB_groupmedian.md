# Group-median deepMReye training (Nau et al. 2025 style)

Two phases, at the PI's request (2026-12-04):

1. **Phase 1: the ground-truth gaze reference** from the in-scanner EyeLink `.asc` alone:
   conservative cleaning, TR resampling, the median across the GOOD subjects, checks, and a
   parameter sweep. It ends at a PI checkpoint.
2. **Phase 2: training**: leave-subjects-out folds, fold medians as labels, deepMReye
   0.5.0 fine-tuning, and scoring against each held-out subject's own Phase-1 path. It
   starts only after the PI signs off Phase 1.

Plans:
- `docs/superpowers/plans/2026-12-04-gm-phase1-gaze-reference.md`
- `docs/superpowers/plans/2026-12-04-gm-phase2-training.md`

## The PI's spec (verbatim)

> for the training of deepmreye on the fMRI subjects
> * first, clean up the training gaze data conservatively.
>    * samples missing as zeros or NaNs, remove
>    * samples on or beyond the screen edge, remove
>    * samples where the speed of gaze trajectories is higher than is physiologically possible, remove
>    * blinks, remove
>    * all of these removed (set to NaN) with 250 ms DMZs on both ends
>    * resample this to TR, and if <50% of samples inside a TR are NaNs, we need to set the entire TR's samples to NaN
> * with this conservative selection, we can create a group median gaze path using nanmedian across subjects.
> * this median gaze path becomes the training set.
> * testing is then done on the individual gaze paths.
> * this follows the Sherlock analyses that Matthias has performed before - please read the paper's pdf

Phasing note: *"one based on the .asc files, which gives us the ground truth gaze paths
for all of the 'good' subjects and performs validations and checks on those eye tracking
data, its sample rejection, subsampling to the TR and median across subjects, and only
after that focus on the training."*

## The PI's decisions (2026-12-04, second round)

The PI answered the plan's open questions:

> Yeah only those trs with over 50% signal should be let into the analysis. Also, the
> intervals before and after artefacts such as blinks or missing data should be set to
> 150ms at least. Only get the signal from good-only runs but let's make this - and the
> other parameters - things we can set to vary and test what the best specific settings
> are. Fair to use flicker as a diagnostic and take it timepoint by timepoint.

How each is implemented:

| Decision | Implementation |
|---|---|
| A TR enters only with **over 50 %** valid samples. | `to_tr_grid_strict` keeps a TR iff `n_valid > min_valid_fraction × nominal`, a strict inequality: exactly 50 % is dropped. `min_valid_fraction ≥ 0.5` is enforced by `ConservativeParams`. |
| Dead zone **at least 150 ms** on both sides. | Default `dmz_ms: 150`; `ConservativeParams` rejects anything below 150. The sweep tries 150 / 200 / 250 / 300. |
| Signal from **GOOD-only runs**. | Default `truth_pool: good` (the 145 GOOD-tier runs). `usable` is a sweep arm. |
| **Every parameter variable**, and the best settings tested. | Every key of `configs/qa.yaml` `conservative:` is overridable (`--set key=value`). `configs/gm_sweep.yaml` lists the values to try, and `just gm-sweep` + `just gm-sweep-report` score each setting (below). |
| Flicker is a **diagnostic, timepoint by timepoint**. | `flicker_mode: diagnostic`: each TR's flicker fraction is stored and analysed per TR (below), but nothing is removed. `flicker_mode: tr` (drop TRs with > `flicker_tr_max_fraction` flicker) and `sample` (mask the samples, with the dead zone) are sweep arms. |

## The PI's decisions (2026-12-05, third round)

> - Centering: no preference from first principles - choose the best one.
> - Full screen
> - yeah try to integrate the 500 Hz ones.
>
> Please also create a separate per TR median trace, putatively for training, based on the
> offline experiment, based on the same pipeline. And compare the two putative training
> trace types: this is possibly a nice indicator for signal quality effects
>
> -Decision follows later

| Decision | Implementation |
|---|---|
| Centring: choose the best (Q3). | **Per-run median** stays the baseline: it beat linear detrend on r with C̄ (0.894 vs 0.890) at equal split-half and LOO r. The sweep arm `centring: detrend` stays (see Phase 1 results). |
| **Full screen** (Q6). | The edge test was already on the full display (`DISPLAY_COORDS`: 1024×768 in-scanner, 1920×1080 offline), not the movie frame; unchanged. |
| **Integrate the 500 Hz runs** (Q7). | Two fixes. (1) The 68 remote-mode files (`SAMPLES ... HTARGET`, 500 Hz) broke pymovements; `hcpet.io.read_asc` now parses a temporary copy without the head-target columns (`strip_htarget`). (2) 49 runs carry only `TRIALID 1` (16 of the 500 Hz ones, 33 at 1 kHz), 2 more stop early: they get a TR grid fitted to the markers present (`hcpet.conservative.tr_grid`, `synthetic_tr_grid: true`, TR = `tr_clock_ms` = 1000.058 ms on the EyeLink clock, measured). Stage A grades them in a separate table (`just gm-recover` → `usability_table_recovered.tsv`; the original table and the Stage-B pools are untouched), and its GOOD runs join the pool when `include_recovered: true`. Both switches are sweep arms. |
| An **offline** median trace by the same pipeline, and a comparison. | `just gm-offline`: the offline replication (desktop EyeLink, left eye) through the same cleaner (`hcpet.offline.load_offline_samples` puts each run on the HCP TR grid from its movie onset) and the same reference code, under the same `configs/qa.yaml` parameters → `data/generated/gm_offline/`, `dash_gm_gaze_offline.html`. `just gm-compare`: agreement, reliability vs n, prediction of individuals, and per-TR divergence → `dash_gm_compare.html` (below). |
| Sign-off. | Later. Phase 2 still waits. |

## The PI's requests (2026-12-05, fourth round)

> I thought it might be nice to create a third putative training set based on all possible
> valid traces, even combining in scanner and offline gaze samples for maximal median
> robustness. So for our training sweep we could use those main 3 versions of the training
> data. Perhaps you can already in parallel make a plan for the train/test CV splits we'll
> need to create to adjudicate between the different training traces? We'll need plenty of
> high quality single subject gaze traces in scanner to test on. So train on those
> population medians, test on single subject data with good gaze traces. Also, please
> provide a full report on in scanner asc data quality with things like drifts, etc, in a
> proper readable format dashboard - and integrate it with the group median analysis one,
> which should also feature a lot of detailed figures and analyses.

| Request | Implementation |
|---|---|
| A **third trace (C)** from every valid trace, in-scanner + offline. | `just gm-combined` (`scripts/build_combined_reference.py`): every in-scanner run that cleaned, passed the gates and kept ≥ `contrib_min_tr_frac` of its TRs, whatever its Stage-A tier, plus every offline contributor; the same per-TR nanmedian → `data/generated/gm_combined/reference/`. |
| The **three traces** for the training sweep. | A = in-scanner GOOD (`gm/reference`), B = offline (`gm_offline/reference`), C = combined (`gm_combined/reference`). `just gm-compare` now sets all three side by side. |
| A **CV plan** to adjudicate between them. | `docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md` (proposal): 5 subject-grouped folds; A and C rebuilt per fold without the test subjects; test on held-out GOOD runs' own conservative gaze (193 runs / 76 subjects); a decision rule fixed in advance. |
| A **data-quality report** on the in-scanner `.asc` data, drift included. | `just gm-quality` (`scripts/build_quality_report.py`, `hcpet.gazequality`, `hcpet.io.calibration_info`) → `gm/quality/runs_quality.tsv`, `dash_gm_quality.html`. |
| **Integrate** it with the group-median analysis, with detailed figures. | `just gm-report` (`scripts/build_gm_report.py`) → `dash_gm_report.html`: one page, contents sidebar; quality, traces A / B / C, the comparison, the sweep and the CV design. |

## The PI's request (2026-12-05, fifth round)

> Lets also use the offline dataset as a selection target. The rationale being that we
> want to titrate the in scanner data selection such that it approximates the precision of
> a bespoke offline experiment

| Request | Implementation |
|---|---|
| The **offline dataset as a selection target**: titrate the in-scanner selection to the offline experiment's precision. | `just gm-titrate` (`scripts/titrate_offline_target.py`, `hcpet.gmtitrate`) → `data/generated/gm_titrate/`, `dash_gm_titrate.html` (part 5 of `dash_gm_report.html`). The matched selection becomes **trace D** and a candidate **CV test pool** (`offline_matched`, CV plan §1.1 and §2). |

## The cleaner (Phase 1)

`src/hcpet/conservative.py` (pure), `hcpet.eyelink.load_run_samples` /
`clean_run_samples` (HCP I/O; parse once, clean under any parameters):

1. Whole recording, on a complete 1/sr grid (rows the tracker never wrote are missing);
   the ~94 s before `TRIALID 1` count, so the dead zone reaches into TR 0.
2. Removed: missing (NaN, 0/0, pupil ≤ 0) ∪ on/beyond the screen edge (raw px, inclusive)
   ∪ 2-D Savitzky–Golay speed > `max_speed_deg_s` ∪ EyeLink blinks; ± `dmz_ms`; no
   interpolation.
3. TR k = `[TRIALID_k, min(TRIALID_k+1, TRIALID_k + 1 s))`; TR value = per-axis median of
   the valid samples, kept only with > `min_valid_fraction` of the nominal samples.
4. Per-run centring (`centring: median | detrend`).
5. Ground truth = runs that parse, pass the clock and marker gates and are in the pool;
   contributors keep ≥ `contrib_min_tr_frac` of their TRs; group median = per-axis
   nanmedian across contributors, NaN below `min_contrib` per TR.

## The parameter sweep

`configs/gm_sweep.yaml`, one key at a time around the baseline (`mode: ofat`, 17 settings)
or every combination (`mode: grid`). Each setting's median is scored per movie
(`hcpet.gmsweep.reference_metrics`):

- **r with the offline C̄ on common TRs**: r with the offline replication's normative path
  (independent data), computed only on the TRs that every setting meeting the coverage
  floor labels. Stricter settings label fewer, easier TRs, so this keeps the comparison
  like for like. It is the ranking metric.
- **Split-half reliability** of the median (Spearman–Brown, 20 random halvings).
- **Leave-one-out r**: how well the others' median predicts one run's own path. This is
  what Phase 2 tests against.
- **Coverage**: the fraction of TRs labelled (the floor is `min_frac_tr_label: 0.9` in
  every movie), the support per TR, and the fraction of samples removed.

The report suggests the best-ranked setting that meets the floor. The choice stays with
the PI.

## Flicker, timepoint by timepoint

`build_gaze_reference.py` asks three questions of the per-TR flicker fraction
(`flicker.tsv`, `flicker_bins.tsv`, `dash_gm_gaze.html`):

- At a run's flicker-heavy TRs, is it further from the others' median? This is answered by
  the per-run and pooled Spearman ρ of flicker against distance, and by the median
  distance per flicker bin.
- Are TRs where many runs flicker the TRs where subjects disagree? This is answered by the
  ρ of mean flicker against the across-subject MAD, per TR.
- Where in each movie does flicker happen? This is answered by the timeline of mean
  flicker per TR.

## How to run

```bash
export HCPET_HCP_RAW_ROOT=/research/FGB-CognitivePsychology-Knapen/shared/2021/visual/HCP_movie_unprocessed
just gm-clean 24          # baseline traces -> data/generated/gm/conservative/ (+ params.json)
just gm-reference         # -> data/generated/gm/reference/, results/dashboard/dash_gm_gaze.html
just gm-sweep 32          # every sweep setting -> data/generated/gm/sweep/runs/
just gm-sweep-report      # -> data/generated/gm/sweep/summary.tsv, dash_gm_sweep.html
just gm-offline 16        # trace B: the offline replication -> data/generated/gm_offline/
just gm-combined          # trace C: usable in-scanner + offline -> data/generated/gm_combined/
just gm-compare           # A vs B vs C -> data/generated/gm_compare/, dash_gm_compare.html
just gm-quality 12        # data quality -> data/generated/gm/quality/, dash_gm_quality.html
just gm-titrate           # trace D: in-scanner selection at the offline precision -> gm_titrate/
just gm-report            # everything on one page -> dash_gm_report.html
# another baseline, e.g. after the PI picks a setting:
just gm-clean 24 --set dmz_ms=250 --out data/generated/gm_dmz250
just gm-reference --gm data/generated/gm_dmz250 --html results/dashboard/dash_gm_gaze_dmz250.html
```

## Phase 1 results (2026-12-04, baseline = the PI's settings)

Runs: 650 with an `.asc`. 581 cleaned; 69 failed to parse (68 × 500 Hz `HTARGET`, 1
without `TRIALID`). 535 pass the clock and marker gates. Of the 145 GOOD runs, 144 pass,
and all 144 keep ≥ 25 % of their TRs. The median GOOD run keeps 89 % of its TRs and
loses 14.8 % of its in-TR samples (`just gm-clean 24`: 12 min at 24 jobs, alongside the sweep;
`just gm-reference`: 45 s).

| Movie | Contributors | TRs labelled | Min / median per TR | r C̄ x / y | Split-half x / y | LOO r (median) | r vs usable pool x / y |
|---|---|---|---|---|---|---|---|
| MOVIE1 | 36 | 100 % | 13 / 32 | 0.877 / 0.886 | 0.966 / 0.961 | 0.715 | 0.985 / 0.978 |
| MOVIE2 | 34 | 99.9 % | 6 / 32 | 0.899 / 0.922 | 0.965 / 0.964 | 0.714 | 0.989 / 0.983 |
| MOVIE3 | 45 | 100 % | 17 / 41 | 0.879 / 0.904 | 0.969 / 0.965 | 0.692 | 0.990 / 0.988 |
| MOVIE4 | 29 | 99.9 % | 6 / 27 | 0.914 / 0.874 | 0.965 / 0.928 | 0.671 | 0.982 / 0.965 |

- No contributor has r < 0.3 with the leave-one-out median on both axes.
- One escalation: in MOVIE1, r(median-centred, detrend-centred median) on y is 0.974 (< 0.98; Q3).
- The rest-block offset of the median is −0.3 to −1.0 dva in x: fixation sits left of the movie median.

**Flicker, timepoint by timepoint** (`reference/flicker.tsv`, `flicker_bins.tsv`):
- About 18–20 % of samples are flagged per TR on average.
- At a run's flicker-heavy TRs the run sits further from the others' median, and
  monotonically so. The median distance is 1.0–1.4 dva at < 5 % flicker and 1.5–1.9 dva
  at > 50 %.
- The per-run Spearman ρ is 0.10–0.18, positive in 93–100 % of runs.
- TRs where many runs flicker have a wider across-subject spread (ρ with the MAD,
  0.26–0.35).
- Flicker therefore marks somewhat worse gaze, but only weakly. As a mask it would remove
  63 % of samples; see the sweep.

**Sweep** (`just gm-sweep 32`: 13 clean-level settings × 581 runs, 18 min at 32 jobs;
`just gm-sweep-report`: 40 s; `sweep/summary.tsv`, `dash_gm_sweep.html`). Movies averaged:

| Setting | r C̄ (common TRs) | Split-half | LOO r | TRs labelled (worst movie) | Removed |
|---|---|---|---|---|---|
| **baseline** | **0.894** | 0.960 | 0.698 | 99.9 % | 16 % |
| dmz 200 / 250 / 300 ms | 0.891 / 0.890 / 0.888 | 0.958–0.955 | 0.699–0.702 | 99.6–99.1 % | 19–23 % |
| speed 600 / 800 / 1500 °/s | 0.894 | 0.960 | 0.698 | 99.9 % | 16–17 % |
| > 60 / 75 / 90 % valid | 0.891 / 0.887 / 0.885 | 0.957–0.952 | 0.700–0.709 | 99.4–96.2 % | 16 % |
| flicker per TR (> 50 %) | 0.893 | 0.958 | 0.700 | 99.8 % | 16 % |
| flicker per sample | 0.885 | 0.944 | (0.776) | **22 %** | 63 % |
| detrend centring | 0.890 | 0.960 | 0.699 | 99.9 % | 16 % |
| pool: all usable runs | 0.898 | 0.979 | 0.679 | 100 % | 45 % |
| min_contrib 5 / 15 | 0.894 | 0.960 | 0.698 | 100 / 97.8 % | 16 % |
| contributors ≥ 50 % TRs | 0.894 | 0.960 | 0.698 | 99.9 % | 16 % |

Reading:
- The median is robust. Every setting with enough coverage lands within ~0.01 of the
  baseline on r with C̄, and the speed limit makes no difference between 600 and 1500 °/s.
- Stricter dead zones and valid-sample rules trade a little reliability of the median for
  slightly cleaner individual paths (LOO r +0.01).
- Masking flicker per sample destroys coverage.
- The only setting that beats the baseline is the all-usable pool (+0.004 r, split-half
  0.979 vs 0.960). It mixes in noisier runs: LOO r is 0.679, and 45 % of samples are
  removed vs 16 %. The difference is far below anything that should override the PI's
  GOOD-only choice. The real test of the pool is Phase 2's deepMReye accuracy.

**PI verdict:** _pending._

Dashboards: private artifact https://claude.ai/artifact/KuQRgaf8n4EFt8MRSzpkgL
(`dash_gm_gaze.html`, `dash_gm_sweep.html`).

## Phase 1 results, update (2026-12-05: 500 Hz runs, three traces, data quality)

**Re-clean** (`just gm-clean 24 --force`, new defaults: HTARGET parsing, fitted TR grid).

| | 1 kHz | 500 Hz | Total |
|---|---|---|---|
| Runs with an `.asc` | | | 650 |
| Cleaned | 581 | 68 | 649 (was 581) |
| All TRIALID markers | 535 | 51 | 586 |
| Fitted grid (markers missing) | 37 | 17 | 54 |
| Grid rejected (a marker > 100 ms off) | 9 | 0 | 9 |
| **Usable** | | | **640** (was 535) |

- The one failure left is 233326 MOVIE2, which has no `TRIALID` at all.
- **The fitted grid costs nothing measurable.** On the 586 full-marker runs, a grid
  fitted from `TRIALID 1` alone ends a median of 31 ms off the last marker (5–95 %:
  −46 to +5 ms). The per-TR path keeps r = 0.992 / 0.994 (x / y, median; 5th percentile
  0.980 / 0.983) and moves by 0.045 dva per TR (median; `just gm-validate-grid`,
  `gm/tr_grid_validation.tsv`). 500 Hz and 1 kHz runs agree equally well.

**Trace A** (in-scanner GOOD incl. recovered; `gm/reference/checks.tsv`):

| Movie | Contributors (recovered) | Min / median per TR | Split-half x / y | LOO r | r C̄ x / y |
|---|---|---|---|---|---|
| MOVIE1 | 46 (10) | 15 / 41 | 0.970 / 0.966 | 0.712 | 0.883 / 0.881 |
| MOVIE2 | 48 (14) | 9 / 44 | 0.974 / 0.971 | 0.714 | 0.904 / 0.925 |
| MOVIE3 | 59 (14) | 21 / 54 | 0.975 / 0.973 | 0.704 | 0.884 / 0.907 |
| MOVIE4 | 44 (15) | 6 / 41 | 0.978 / 0.952 | 0.684 | 0.927 / 0.890 |

- Split-half rises from 0.93–0.97 to 0.95–0.98 with the 53 recovered contributors; LOO r
  and r with C̄ are unchanged.
- Escalation (as before): MOVIE1 r(median, detrend-centred median) on y is 0.976 (< 0.98).

**Trace C** (combined; `gm_combined/reference/checks.tsv`):

| Movie | In-scanner + offline | Min / median per TR | Split-half x / y | LOO r | r with A x / y | r with B x / y |
|---|---|---|---|---|---|---|
| MOVIE1 | 123 + 21 | 34 / 107 | 0.985 / 0.986 | 0.684 | 0.983 / 0.982 | 0.917 / 0.906 |
| MOVIE2 | 119 + 19 | 31 / 106 | 0.987 / 0.984 | 0.686 | 0.993 / 0.988 | 0.909 / 0.947 |
| MOVIE3 | 132 + 21 | 39 / 120 | 0.986 / 0.986 | 0.680 | 0.988 / 0.988 | 0.900 / 0.928 |
| MOVIE4 | 130 + 21 | 30 / 117 | 0.990 / 0.980 | 0.654 | 0.990 / 0.982 | 0.941 / 0.920 |

- C is the most reliable label: split-half 0.98–0.99.
- C is in effect trace A. It correlates 0.98–0.99 with A and 0.99–1.00 with its own
  in-scanner part, because the 21 offline runs are outvoted 6 to 1. Weighting the two
  datasets equally would be a variant to add if the PI wants B's information to count.

**The three compared** (`just gm-compare`, `gm_compare/compare.tsv`):

| Movie | r(A, B) x / y | Distance A–B (dva) | Noise floor A / B | ρ₁ GOOD / usable / offline | GOOD run vs A-LOO / B / C-LOO |
|---|---|---|---|---|---|
| MOVIE1 | 0.875 / 0.867 | 0.75 | 0.56 / 0.83 | 0.48 / 0.37 / 0.40 | 0.712 / 0.664 / 0.717 |
| MOVIE2 | 0.894 / 0.930 | 0.53 | 0.40 / 0.51 | 0.49 / 0.35 / 0.47 | 0.714 / 0.678 / 0.721 |
| MOVIE3 | 0.869 / 0.902 | 0.80 | 0.53 / 0.96 | 0.46 / 0.38 / 0.39 | 0.704 / 0.638 / 0.701 |
| MOVIE4 | 0.924 / 0.893 | 0.75 | 0.50 / 0.63 | 0.45 / 0.36 / 0.40 | 0.684 / 0.646 / 0.687 |

- A and B agree at lag 0, with an SD ratio of 0.95–1.07, so the two datasets share a
  scale. Their distance (0.53–0.80 dva) sits just above the in-scanner split-half noise
  floor and within the offline one.
- **Who predicts a GOOD in-scanner run best?** C-LOO ≈ A-LOO (0.70–0.72), then B
  (0.64–0.68). Part of the advantage of A and C is shared in-scanner signal (same
  scanner, same screen) and part is the GOOD selection: GOOD runs were picked for r ≥ 0.5
  with C̄.
- **Single-subject reliability** (Spearman–Brown ρ₁ from the split-half curve):
  - GOOD 0.45–0.49, offline 0.39–0.47, all usable in-scanner runs only 0.35–0.38.
  - The selection inflates GOOD's ρ₁. The unselected pool is the honest in-scanner number
    and sits below the offline rig.
  - About 15–18 GOOD runs equal the reliability of the 19–21 offline runs.
- **Where A and B part:** at TRs where the people disagree among themselves. The
  correlation of the A–B distance with each median's spread is ρ ≈ 0.40–0.53. In-scanner
  flicker matters less (ρ 0.03–0.24), and so do invalid samples and eccentricity
  (≤ 0.15).

**Sweep, re-run** (`just gm-sweep 32 --force`: 14 clean-level settings × 649 runs; movies
averaged; `sweep/summary.tsv`):

| Setting | r C̄ (common TRs) | Split-half | LOO r | TRs labelled (worst movie) | Removed | Contributors |
|---|---|---|---|---|---|---|
| **baseline** | **0.902** | 0.970 | 0.703 | 99.9 % | 18 % | 197 |
| dmz 200 / 250 / 300 ms | 0.901 / 0.898 / 0.896 | 0.968–0.966 | 0.704–0.711 | 99.9–99.7 % | 20–25 % | 197 |
| speed 600 / 800 / 1500 °/s | 0.902 | 0.970 | 0.703 | 99.9 % | 18 % | 197 |
| > 60 / 75 / 90 % valid | 0.900 / 0.896 / 0.895 | 0.968–0.962 | 0.708–0.720 | 99.8–99.3 % | 18 % | 196–197 |
| flicker per TR / per sample | 0.900 / 0.882 | 0.968 / 0.941 | 0.705 / (0.744) | 99.9 / **76 %** | 18 / 61 % | 197 / 145 |
| detrend centring | 0.899 | 0.970 | 0.702 | 99.9 % | 18 % | 197 |
| no fitted TR grid | 0.900 | 0.967 | 0.703 | 99.9 % | 17 % | 180 |
| no recovered runs | 0.896 | 0.960 | 0.698 | 99.9 % | 16 % | 144 |
| pool: all usable runs (≈ trace C without offline) | 0.902 | 0.983 | 0.682 | 100 % | 44 % | 504 |
| min_contrib 5 / 15; contributors ≥ 50 % TRs | 0.902 | 0.970 | 0.703 | 99.9–100 % | 18 % | 197 |

- The recovered 500 Hz and fitted-grid runs help, if modestly: r with C̄ rises 0.896 →
  0.902, and split-half 0.960 → 0.970. The baseline is again the best setting, now tied
  with the all-usable pool on r with C̄.
- Everything else reads as before: stricter dead zones and valid-sample rules buy a little
  LOO r at a small cost in the median's reliability, and masking flicker per sample
  destroys coverage.

**Data quality** (`just gm-quality`, `dash_gm_quality.html`, `gm/quality/summary.tsv`;
medians over runs):

| Pool | Runs | TRs kept | Samples removed | Flicker | Rest drift x / y (dva per 10 min) | Residual drift x / y (dva) | Jitter x / y (dva) | r with independent median |
|---|---|---|---|---|---|---|---|---|
| GOOD | 199 | 0.89 | 0.15 | 0.15 | 0.39 / 0.28 | 0.93 / 0.89 | 1.20 / 0.93 | 0.655 |
| other usable | 441 | 0.50 | 0.49 | 0.34 | 0.50 / 0.47 | 0.96 / 1.07 | 1.25 / 1.00 | 0.586 |
| offline | 82 | 0.86 | 0.22 | 0.13 | 0.27 / 0.23 | 0.84 / 0.71 | 1.19 / 0.86 | 0.635 |

- **Loss** is mostly blinks and missing samples, which are the same thing at 1 kHz
  (ρ = 1.0 between the two). Valid samples fall to about 0.5 in GOOD runs and 0.2 in the
  other usable runs during every rest block: the eyes close on the blank screen.
- **Calibration.** Every file holds one HV5 calibration: 566 GOOD and 4 FAILED. 79 files
  hold no calibration result. None holds a validation, so no accuracy in degrees exists.
- **Drift is small and secondary.**
  - Rest-block fixation drifts 0.3–0.4 dva per 10 minutes in GOOD runs. A few runs
    jump by 4–7 dva between two blocks, which looks like head motion or a slipped pupil
    fit.
  - The run's slow deviation from the other dataset's median spans about 0.9 dva.
  - Drift correlates only weakly with agreement (ρ −0.2 to −0.3).
- **What predicts agreement** with independent viewers (usable in-scanner runs, n = 640):
  time at the screen edge (ρ = −0.5), jitter (−0.4) and the fraction of TRs kept (+0.4).
  Calibration fit and drift matter little.
- **Quality is mostly a property of the person.** The fraction of TRs kept correlates
  r = 0.60 between a subject's movies.

Report: `dash_gm_report.html` integrates all of the above with the sweep and the CV
design.

## Phase 1 results: the offline experiment as a selection target (2026-12-05)

**Method:**
- **Precision.** A pool's precision per run is rho1, the single-run reliability: the
  Spearman-Brown fit through the split-half curve of its medians, on content TRs, as in
  `dash_gm_compare`.
- **Target.** The offline pool's rho1: 0.396 / 0.466 / 0.391 / 0.395, jackknife SE
  0.018–0.024, mean 0.412.
- **Pool.** Every usable in-scanner run that C uses (504 runs), whatever its Stage-A tier.
  GOOD is not a starting point, because it was selected on r with the offline C̄.
- **Rules.** Each cuts the pool at one global threshold on a metric that looks at no
  reference:
  - TRs kept;
  - jitter (TR-to-TR change of the run minus the in-scanner leave-one-out median);
  - edge loss;
  - a composite of TRs kept and jitter.
- **Match.** The loosest threshold at which the kept runs' rho1, averaged over movies,
  reaches the offline target.
- **A second yardstick, per run.** r_cross is r with the *other* dataset's median,
  disattenuated by that median's reliability.

**Results:**

| Fraction kept (TRs kept ≥) | Runs | rho1 (mean of 4 movies) | r_cross median | r_cross 10th pct |
|---|---|---|---|---|
| all usable (0.25) | 504 | 0.365 | 0.653 | 0.503 |
| 0.85 (0.48) | 428 | 0.400 | 0.658 | 0.544 |
| **0.70 (0.615): the match** | **353** | **0.419** | 0.665 | 0.553 |
| 0.55 (0.72) | 277 | 0.444 | 0.674 | 0.586 |
| 0.40 (0.80) | 202 | 0.464 | 0.680 | 0.596 |
| Stage-A GOOD (in the pool) | 197 | 0.47 | 0.69 | — |
| **offline** | 82 | **0.412** | **0.648** | **0.575** |

- **Three answers, by yardstick.** How far to tighten depends on what "the precision of
  an offline experiment" means:
  - **A typical run** (median r_cross): no cut is needed. A median usable in-scanner run
    agrees with the offline median as well as a median offline run agrees with the
    in-scanner median (0.653 vs 0.648).
  - **The pool's single-run reliability** (rho1, the primary): keep the top **70 %**,
    **TRs kept ≥ 0.615**. Because the offline target has an SE of ≈ 0.01 on the mean,
    the match lies anywhere between keep 85 % and 60 % (TRs kept ≥ 0.48 to 0.68).
  - **The bad runs** (10th percentile of r_cross): the offline rig has few bad runs.
    Matching its 10th percentile (0.575) takes the top **55 %** (TRs kept ≥ 0.72,
    277 runs).
- **Choice of rule.** TRs kept is the primary rule, fixed beforehand.
  - Edge loss matches at the same 70 %.
  - Jitter matches at 65 %.
  - The composite matches at 75 % (378 runs): slightly more runs at the same rho1, at the
    cost of a reference (the in-scanner LOO median) in the selection metric.
- **MOVIE2 is the exception.** Its offline rho1 (0.466) is high, and on its own it would
  need TRs kept ≥ 0.78 (45 %). At the global threshold its rho1 is 0.419, at the edge of
  the offline value's 95 % interval. The other movies match already at 90 % (MOVIE1, 3)
  or 70 % (MOVIE4).
- **Trace D = the matched selection** (TRs kept ≥ 0.615): 82 / 82 / 95 / 94 runs.
  - It contains 195 of the 197 GOOD runs in the pool, plus 158 runs Stage A did not grade
    GOOD.
  - Its rho1 is 0.40–0.43, against GOOD's 0.45–0.49 and offline's 0.39–0.47.
  - Its median has split-half reliability 0.98–0.99. r with A is 0.99, with C 0.99, and
    with B 0.88–0.91.
  - **As a label, D is A** with more runs. Just 18–23 D runs give a median as reliable as
    the offline one from all its 19–21 runs.
- **As a test pool**, the rule (∩ placed v050 box ∩ content_frac ≥ 0.5) gives **347 runs /
  127 subjects**, against GOOD's 193 / 76; 192 of the GOOD test runs are in it.
  - It is selected without C̄, so it removes the selection bias the CV plan flags.
  - Proposed as the primary test pool (CV plan §2, `offline_matched`). The PI decides.
- **Caveat.** rho1 counts as noise everything a run does not share with its pool. That
  includes real differences between viewers, not only measurement noise. The offline
  population (other people, another screen and room) may differ in such idiosyncrasy, so
  "offline precision" is a practical target, not a pure noise level. The repeated
  validation clip could separate the two (test–retest within a subject).

## The PI's decisions (2026-12-05, sixth round)

> None, we'll stay with GOOD. We can use the general correspondence with the offline data
> as a validation but we'll keep everything based on in-scanner data.

| Decision | Effect |
|---|---|
| **No offline-precision cut** ("None"). | Trace D and the `offline_matched` test pool are dropped. `just gm-titrate` stays as a Phase-1 diagnostic. |
| **Test pool: GOOD.** | GOOD alone decides in the CV; the unselected `quality` pool is reported only. |
| **Everything based on in-scanner data.** | Training labels are in-scanner only: **A** (GOOD) and **U** (every usable in-scanner run, i.e. C without its offline runs). B and C leave the training grid. |
| **Offline correspondence as validation.** | The offline median B is a validation reference in the CV scorer (CV plan §5.1): never a label, selection criterion or tuning target. |

The CV plan (`docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md`) is revised to match: 2 traces, ≈ 45 fits, ≈ 20–40 GPU-h.

## The PI's decisions (2026-12-06, seventh round)

> 1. Yes, only GOOD 2. That's fine 3. What do you mean? Let's see when we get there
> 4. Yeah go ahead. Make sure to select the right gpu since I'm also running other stuff on
> one of the gpus

| Decision | Effect |
|---|---|
| **Only GOOD** as a training label. | Trace A alone is trained; U leaves the grid with B and C. The CV now tests whether A beats its nulls (median-as-prediction, pretrained, production) rather than comparing traces. |
| GOOD's selection on the offline C̄ is fine. | The GOOD test pool is unchanged. |
| Tie-break moot. | — |
| **CV stage 1 approved**, on the right GPU. | `stageB_gm_pipeline.sh stage1`: smoke (200 steps), pretrained × 5 folds, A × 5 folds (seed 0), then the scorer. The GPU picker pins an idle GPU by UUID. |

## Phase 2

Stage 1 started 2026-12-06 19:41 (`logs/stageB_gm_stage1_20261206_194157.log`). It finished at 22:48 on
GPU 1 (the picker's idle choice), about 3 h in all. Each A fold took 12–23 min to fit once the npz
moved to node-local NVMe (`/scratch`): 0.14–0.26 s/step, against 1.63 s/step from NFS.

### Stage 1 results (5 folds, seed 0, arm A = Nau et al. 2025 schedule)

GOOD test pool (76 subjects, 193 runs), content TRs, prediction vs each subject's own gaze;
per-subject Fisher-z means; paired Wilcoxon over subjects. Dashboard: `results/dashboard/dash_gm_cv.html`;
report (private artifact): https://claude.ai/artifact/K7wrdFyQKYUBXSMHV4Sjyr.

| Model | r own (all) | AP | PA | Error (dva) | Resid r | Amplitude x / y |
|---|---|---|---|---|---|---|
| median as prediction (null) | 0.699 | 0.697 | 0.709 | 1.43 | — | 1 / 1 |
| **A fine-tuned** | **0.611** | 0.722 | 0.500 | 2.49 | 0.30 | 0.46 / 0.23 |
| pretrained deepMReye | 0.135 | 0.063 | 0.186 | 3.10 | 0.22 | 0.74 / 1.05 |
| production (28 fair subjects) | 0.739 | 0.805 | 0.676 | 1.98 | 0.53 | 0.93 / 0.95 |

- **Verdict (pre-registered): A does NOT beat the median null.** Δr −0.082 [−0.114, −0.049],
  p = 9e-10, n = 76. On AP alone it is level (+0.028 [−0.003, +0.045], p = 0.15). PA carries
  the loss (−0.21).
- **A beats pretrained deepMReye:** Δr +0.464, p = 4e-14.
- **The release gate fails** against production on AP, PA and all (Δ −0.06, −0.15, −0.10; n = 24–28).
- The folds agree: A's median r is 0.61–0.63 in every fold.
- **Offline validation:** the median of A's decoded paths over held-out subjects correlates
  0.78–0.83 with the offline median, against 0.87–0.91 for the own-gaze median and 0.02–0.31
  for pretrained. No flag.

**Why** (`docs/superpowers/plans/2026-12-06-gm-training-regime.md`):
- Pretrained deepMReye's y is inverted relative to our +y-up labels. On AP runs its slope on own
  gaze is −0.54 for y and +0.59 for x.
- 5000 steps × lr 2e-6 moves the weights by only about 1–2 %, so A keeps part of the inverted y
  mapping (y slope +0.12 AP / +0.06 PA) and learns little for the PA eye boxes.
- Pretrained deepMReye with y negated, and no training at all, already matches the null on AP
  (0.74 vs 0.70, p = 0.35).
- Stage 2 proposal: align y at init, peak lr 2e-5 with warm-up + cosine decay, about 20k steps
  with per-fold inner-validation early stopping, dropout 0.1, EMA, inner-validation calibration,
  in-RAM loading, and a leave-one-movie-out shortcut check. The PI approved all of it (round 8, below).

## The PI's decisions (2026-12-06, eighth round)

*"Yeah move the data to ram. I want to follow your recommended regime for the next iteration"*,
then *"yes agreed on the entire proposal"*. Code: commit 4de2b45.
- **Arm R:** the y output negated at init, with a self-check.
- **Schedule:** 10 × 2000 steps, peak lr 2e-5, 500-step warm-up, cosine decay to 0.
- **Regularisation:** dropout 0.1 and weight EMA 0.999.
- **Inner split:** 20 % of each fold's training subjects, with at least 3 GOOD runs per movie. The labels exclude both the outer test and the inner-validation subjects.
- **Checkpoint:** the best inner-validation checkpoint is kept.
- **Calibration:** an amplitude gain fitted on inner validation.
- **Loading:** in-RAM loading (61 GB per fold).

On a T4: 0.11 s per step; an inner-validation pass of 30 runs takes about 85 s. A 20k-step model takes 56 min.

### Stage 2a results (fold 0, seed 0, inner split only; 2026-12-07)

The inner validation is 12 subjects: 8 with AP runs and 12 with PA runs. All runs are GOOD, scored on content TRs against own gaze. The outer test subjects played no part. Dashboard: `results/dashboard/dash_gm_stage2a.html`.

| Run | Schedule | r init | r best (step) | AP | PA | Amplitude x / y |
|---|---|---|---|---|---|---|
| inner median (null) | — | — | 0.699 | 0.683 | 0.706 | 1 / 1 |
| a3 R, lr 6e-5 | 20k, cosine, EMA, flip | 0.439 | **0.678** (18k) | 0.728 | **0.618** | 0.50 / 0.39 |
| a2 R, lr 2e-5 | 20k, cosine, EMA, flip | 0.439 | 0.662 (20k) | 0.733 | 0.607 | 0.50 / 0.37 |
| a4 R, no flip | 20k, cosine, EMA | 0.154 | 0.660 (20k) | 0.731 | 0.608 | 0.50 / 0.39 |
| a1 stage-1 A + flip | 5k × 2e-6 constant | 0.439 | 0.582 (5k) | 0.671 | 0.459 | 0.42 / 0.32 |
| a0 stage-1 A | 5k × 2e-6 constant | 0.154 | 0.567 (5k) | 0.645 | 0.474 | 0.42 / 0.21 |

Paired comparisons over the 12 subjects (Wilcoxon):

| Comparison | Median Δr | Subjects better | p |
|---|---|---|---|
| Regime a2 vs a0 | +0.093 | 12/12 | 0.0005 |
| lr 6e-5 vs 2e-5 (a3 vs a2) | +0.005 | 8/12 | 0.11 |
| Flip vs no flip at a real lr (a2 vs a4) | 0.000 | 6/12 | 0.85 |
| Flip vs no flip at the stage-1 schedule (a1 vs a0) | +0.008 | 8/12 | 0.20 |

What this shows:
- **The schedule causes the stage-1 shortfall; the y sign does not.** At a real lr, the network
  re-learns the inverted y within the first 2k steps. The flip only helps at initialisation
  (0.15 → 0.44).
- **PA is the axis that needs training:** 0.27 at the flipped init, then 0.47 under A and
  0.61–0.62 under R.
- **AP beats its inner null under R** (+0.04, 8 subjects).
- **PA stays below its inner null** (−0.09 to −0.10), so overall r is still about 0.02–0.04
  below the null.
- **Under R the curves rise until 16–20k steps.** Under A they were still rising at 5k.
- **Predictions are compressed** to 0.4–0.5 of the median's amplitude, the expected regression to
  the mean under noisy labels. The inner-validation gain (≈ 2.3 for x and 3.3 for y) restores
  the amplitude.

**Decision (the pre-registered rule):**
- a2 and a3 beat the inner null on AP.
- They improve PA over stage-1 A (0.47 → 0.61–0.62).
- PA is above 0.5.

So 2b goes ahead.
- **Winner: a3 (R at lr 6e-5).** It has the best inner r, but its lead over a2 is not
  significant (p = 0.11).
- The flip is kept: it is neutral and gives a better initialisation.
- Fold 0 of 2b is a3 itself, reused through its fingerprint.
- The order is 2b seed 0 (folds 1–4) → 2c (leave one movie out, fold 0, 4 fits;
  `scripts/build_gm_lomo.py`, `scripts/score_gm_lomo.py`) → 2b seed 1.

### Stage 2b results (5 folds, seed 0; 2026-12-07)

R at lr 6e-5. Each fold stops early on its own inner split; the best steps were 18k, 14k, 20k,
14k and 20k for folds 0–4, about 55 min per fit. Scoring uses the outer test subjects (76),
their GOOD runs only and content TRs. r is Fisher-z averaged per subject, then the median is
taken over subjects. Dashboard: `results/dashboard/dash_gm_cv.html`.

| Model | All (76) | AP (61) | PA (71) | Amplitude x / y |
|---|---|---|---|---|
| fold median (null) | 0.699 | 0.697 | 0.709 | 1 / 1 |
| **R, lr 6e-5** | 0.695 | **0.779** | 0.640 | 0.56 / 0.39 |
| R, calibrated | 0.695 | 0.779 | 0.640 | 1.18 / 1.27 |
| stage-1 A | 0.611 | 0.722 | 0.500 | 0.46 / 0.23 |
| pretrained | 0.135 | 0.063 | 0.186 | 0.74 / 1.05 |
| production (fair subjects only: 28 / 24 / 25) | 0.739 | 0.805 | 0.676 | 0.93 / 0.95 |

R vs the null, paired over subjects (Wilcoxon):

| Scope | n | Median Δr | Subjects better | p |
|---|---|---|---|---|
| All | 76 | +0.001 | 50 % | 0.39 |
| AP | 61 | **+0.080** | 82 % | 2e-6 |
| PA | 71 | **−0.059** | 15 % | 4e-9 |
| Fold 0 alone (the clean estimate), all | 16 | −0.010 | 44 % | 0.63 |
| Fold 0 alone, AP | 13 | +0.039 | 77 % | 0.07 |
| Fold 0 alone, PA | 15 | −0.049 | 13 % | 0.004 |

The sign is the same in every fold: AP +0.07 to +0.09, PA −0.05 to −0.11.

On the subjects production never trained on:
- R vs production: AP −0.025 (p = 0.014, n = 24), PA −0.046 (p = 0.0004, n = 25), all −0.029
  (p = 0.001, n = 28).
- Production vs the null: AP +0.077 (p = 0.002), PA −0.032 (p = 0.07), all +0.041 (p = 0.27).
- R vs the null on the same subjects: AP +0.079, PA −0.057.

Partial correlation with own gaze, controlling for the fold median: R 0.59 on AP and 0.45 on PA;
production 0.62 and 0.47; stage-1 A 0.53 and 0.33. R's predictions correlate more with each
subject's own gaze than with the median it was trained on: 0.78 vs 0.64 on AP, 0.64 vs 0.53 on PA.

What this shows:
- **The pre-registered verdict.**
  - R does not beat the median null over all subjects (+0.001, p = 0.39).
  - It beats pretrained deepMReye by +0.56 (p = 4e-14).
  - It fails the release gate against production (−0.03).
- **The tie averages a clear AP win and a clear PA loss.** Both hold in all five folds.
- **On AP, median labels add as much over the null as own-gaze labels** (+0.079 vs +0.077 on the
  same 24 subjects). Paired, production is still 0.025 better.
- **On PA, production does not beat the null either** (−0.032). PA is limited more by its eye
  data than by the labels.
- **PA predictions still carry individual information.** The partial r is 0.45. What PA
  predictions lack is a clean copy of the shared, stimulus-driven component: they correlate only
  0.53 with the median.
- **The decoder reads the eyes, not the movie's timeline.** On held-out subjects it tracks their
  own gaze better than its own training target. Stage 2c tests this directly on unseen movies.
- **Calibration restores amplitude but does not lower the error.** The x and y amplitudes go
  from 0.56 / 0.39 to 1.18 / 1.27 of the median's. The centred Euclidean error goes from 2.28 to
  2.39 dva overall (PA: 2.43 → 2.39). r is unchanged by construction.

## The PI's decisions (2026-12-07, ninth round)

"Ok on all decision questions in the dashboard." The open questions in the stage-2 report were:
- **PA is the bottleneck for both label types. Is it worth another round of PA box placement,
  or per-encoding models?** Yes, both.
- **For the rest-data use case, is AP-level accuracy enough?** Yes.
- **The ★★22 judgment calls stand:**
  - the all-subject tie is the verdict;
  - the approved chain runs on (2c, then 2b seed 1);
  - the two-seed ensemble is scored after seed 1.

A caveat I raised after the answer: per-encoding models were tested twice with own-gaze labels and
did not help. In July, PA-only scored 0.245 against pooled PA's 0.252. In August, the pooled
model matched the AP/PA pair (PA 0.697 vs 0.704). So stage 2d is a single cheap check with
median labels, on fold 0's inner split, with a control arm.

### What drives the PA deficit (2026-12-07)

These numbers come from stage 2b's outer test runs: 193 GOOD runs, R at lr 6e-5. They are joined
with the v050 box QC (`data/generated/regqa/boxes.parquet`, arm v050). The scripts are in the
session scratchpad, `diag/pa_diag.py` and `diag/pa_diag2.py`.
- **Every PA test run has a placed box.** The median edge_frac is 0.001. Placement no longer
  limits PA.
- **The eye signal is weaker in PA.** The median eyeball tSNR is 6.7 in PA and 15.2 in AP.
  - Within subjects, PA tSNR is 2.2 times lower (n = 56).
  - A subject's AP and PA tSNR correlate (ρ = 0.58), so part of it is the subject.
- **Within PA, tSNR predicts how much the decoder adds.**
  - Spearman ρ with R's gain over the null is 0.51 (n = 103). With R's partial r it is 0.51.
    With production's gain it is 0.66 (n = 35).
  - The null itself does not depend on tSNR (ρ = 0.01), so this is decoder skill.
  - PA tSNR terciles (medians 5.1 / 6.8 / 10.1) give gains of −0.131 / −0.078 / −0.016.
- **tSNR explains about two thirds of the AP/PA gap.** In a linear model over runs, with a
  subject bootstrap:
  - the PA effect on the gain is −0.143 [−0.175, −0.116];
  - with log tSNR added it shrinks to −0.053 [−0.098, −0.012];
  - log tSNR's coefficient is +0.122 per log unit [+0.072, +0.175];
  - eyeball motion adds nothing once tSNR is in.
- **At matched tSNR (8–12), AP still beats PA.** AP gains +0.057 over the null and PA −0.017
  (22 and 26 runs).
- **The two PA movies behave the same.** MOVIE2 and MOVIE3 differ little (gain −0.078 vs −0.050,
  tSNR 7.0 vs 6.6). On PA the y axis is weaker than x: 0.50–0.59 against 0.73–0.77.

Two levers seemed to follow:
1. **Raise PA's eyeball tSNR.** This was meant to be the box round, about two thirds of the gap.
   The model predicts that doubling tSNR adds +0.085 of gain (correlational). The next section
   shows that placement and topup cannot do this.
2. **Address the residual PA penalty** of about 0.05 at matched tSNR, which is what stage 2d
   tests. The penalty may come from distortion changing the eye's geometry.

### Can a new round of box placement raise PA tSNR? Probably not (2026-12-07)

The inventory and its scripts are in the session scratchpad, under `box-options/` and `diag/`.
- **Topup does not raise tSNR in boxes that were placed before and after.** On those 20 PA runs,
  median tSNR went 7.90 → 7.76 (paired ratio 0.98, p = 0.10). The July figure of 10.3 → 15.3 came
  from mis-placed boxes, which hold brighter non-eye tissue. In the old boxes, mis-placed PA boxes
  had tSNR 12.5 (n = 254) and placed ones 7.5 (n = 108). **Caveat:** both arms of this comparison are the
  OLD, Similarity-registered boxes, the only topup-corrected boxes that exist. Topup with the
  v050 (SyNAggro) registration is untested. The case against a box round therefore rests mainly
  on two other facts: the noise is already in the raw EPI, and topup rescales signal and noise
  together.
- **The extra PA noise is already in the raw EPI, before any registration.** Eyeball tSNR was
  measured in native space for 12 subjects.
  - In 5 of 10 newly checked subjects, PA tSNR is below 0.75 × AP's. In the worst three it is
    0.31–0.44 × AP's.
  - In 4 subjects PA is as good as or better than AP (1.02–1.65 ×).
  - Tissue outside the eyes has similar tSNR in both directions.
  - The deficit appears where the distortion compresses the eyes along the phase-encode axis
    in PA, at a local scale of 0.63–0.83. Compressed EPI regions are unstable from volume to
    volume.
  - Across subjects the PA/AP ratio follows the local scale (ρ = 0.54, n = 9, p = 0.13).
  - So the PA deficit depends on the subject's field at the eyes. It is not a property of every PA
    scan.
- **What re-registration could still fix:**
  - about 11 % of PA boxes still touch the top (z_hi) face slightly;
  - 23 PA runs are unplaced.
  Neither can change the PA-vs-null verdict, because every scored PA run is already placed.
- **What a confirming retrain would cost:** topup for 238 more fold-0 PA training runs, about 21
  CPU-hours and 1.1 TB of temporary disk.

The remaining levers are how the model handles PA (stage 2d) and the eyeball signal itself.
For the signal, the options are denoising, or a per-run quality weight from the field or the
tSNR.

### Stage 2d design (per-encoding check; runs after the chain, about 1.5 GPU-hours)

Fold 0, inner split. The decision uses the 12 inner-validation PA subjects only
(`scripts/compare_gm_val.py`, paired with a3's saved best-checkpoint predictions).

| Arm | What | Checkpoint picked on |
|---|---|---|
| d1 `A_all_R_PAonly` | R at lr 6e-5, PA runs only, 20k steps | inner PA r |
| d2 `A_all_R_PAft` | a3's fold-0 checkpoint + 6k steps on PA runs only (lr 2e-5, cosine, EMA) | inner PA r |
| d3 `A_all_R_ALLft` | control for d2: the same 6k steps on all runs | inner r (all) |

**The reference.** a3 scores PA 0.618 on the inner validation. Its PA curve rises monotonically,
so its best checkpoint is also its PA maximum, and comparing against it is fair. lr 6e-5 already
beats 2e-5 on PA (+0.013, 10/12 subjects, p = 0.003), so PA responds to more training. d3
separates "more training" from specialisation.

**The pre-registered rule.** A per-encoding model goes on to 5 folds only if:
- on PA, its median paired gain over a3 is at least +0.03, with at least 9 of 12 subjects
  better;
- for d2, it also beats d3 on PA by the same margin.

Otherwise the per-encoding question is closed for median labels. AP is reported, but it does not
decide anything.

### Stage 2c results (leave one movie out; fold 0, seed 0; 2026-12-07)

Each model is R at lr 6e-5, trained and early-stopped on three movies' runs (434–446 training
runs, against about 590 for the in-movie model). It then predicts the fourth movie for fold 0's
16 outer test subjects (40 GOOD runs). Scorer: `scripts/score_gm_lomo.py`. Per-run scores:
`data/generated/gm_cv/scores/lomo_runs_A_all_R_lr6e-5_seed0_fold0.tsv`.

| Movie | Unseen movie (lomo) | Seen movie (in-movie) | Fold median (null) |
|---|---|---|---|
| MOVIE1 (AP) | 0.691 | 0.753 | 0.692 |
| MOVIE2 (PA) | 0.607 | 0.635 | 0.705 |
| MOVIE3 (PA) | 0.589 | 0.641 | 0.711 |
| MOVIE4 (AP) | 0.712 | 0.738 | 0.706 |
| AP / PA | 0.699 / 0.596 | 0.747 / 0.638 | 0.697 / 0.708 |
| Per subject (median) | 0.656 | 0.699 | 0.684 |

Paired over the 16 subjects:
- lomo vs in-movie: −0.048 (16/16 subjects lower, p = 3e-5);
- lomo vs the null: −0.042 (p = 0.011);
- in-movie vs the null: −0.010 (p = 0.63; this matches 2b's fold-0 clean estimate).

What this shows:
- **The decoder transfers to a movie it never saw.** It does not collapse, as a decoder that had
  learned the movies' timelines would. r on the unseen movie is 0.59–0.71, against 0.06–0.19 for
  pretrained.
- **About 0.05 of in-movie accuracy does not transfer.** This is 7 % of r, and it holds in every
  subject and every movie.
- **Two causes are possible, and this design cannot separate them:**
  - a movie-specific component, such as the movie's gaze statistics or stimulus-locked brain
    states;
  - 25 % less training data.
  A data-matched control would decide it: train on a random 75 % of runs from all four movies, at
  about 1 GPU-hour. This has not been run.
- **For rest data, the unseen-movie figure is the realistic expectation:** about 0.70 on AP and
  0.60 on PA.

### Stage 2b seed 1 and the two-seed ensemble (2026-12-07)

**Seed 1 replicates seed 0.** It uses a different 5-fold split of the same 76 subjects:
- R vs the null: +0.002 (p = 0.57). Seed 0 gave +0.001.
- R vs pretrained: +0.56.
- Release gate against production fails: AP −0.021, PA −0.044, all −0.026.

`score_gm_cv.py` now averages the two seeds per subject.

**The ensemble barely moves the verdict** (`scripts/score_gm_ensemble.py`;
`data/generated/gm_cv/scores/ensemble_A_all_R_lr6e-5_seeds01.tsv`). Each subject's two held-out
predictions are averaged, one from each seed's model that never trained on them. The null is the
mean of the two fold medians.

| | All | AP | PA |
|---|---|---|---|
| seed 0 / seed 1 | 0.695 / 0.710 | 0.779 / 0.779 | 0.640 / 0.646 |
| ensemble | 0.710 | 0.789 | 0.649 |
| null | 0.700 | 0.697 | 0.712 |
| ensemble vs null | +0.009 (p = 0.92) | +0.084 (51/61) | −0.053 (12/71) |
| ensemble vs the mean of single seeds | +0.007 (76/76) | +0.006 | +0.008 |

Ensembling helps every subject, but only by about 0.007. It does not change the verdict. PA's
shortfall is not model variance.

### Stage 2d results (per-encoding check; fold 0, inner split; 2026-12-07)

The 12 inner-validation PA subjects, paired with a3's saved best-checkpoint predictions
(`scripts/compare_gm_val.py`; `data/generated/gm_cv/scores/stage2d_seed0_fold0_*.tsv`).
Curves: `dash_gm_stage2a.html` and `dash_gm_loss.html`.

| Arm | PA r (median subject) | Paired Δ PA vs a3 | Better | p | AP Δ (8 subjects) | Rule |
|---|---|---|---|---|---|---|
| a3 (pooled reference) | 0.618 | — | — | — | — | — |
| d1 PA runs only, 20k | 0.650 | +0.005 | 8/12 | 0.18 | −0.331 | fail |
| d2 a3 + 6k on PA runs | 0.651 | +0.019 | 10/12 | 0.002 | −0.063 | fail |
| d3 a3 + 6k on all runs (control) | 0.631 | +0.009 | 9/12 | 0.08 | −0.001 | fail |
| d2 vs d3 (specialisation alone) | | +0.013 | 10/12 | 0.009 | | fail |

The rule needed a gain of at least +0.03 with at least 9 of 12 subjects better.

What this shows:
- **The per-encoding question is closed for median labels.** No arm reaches the +0.03 threshold.
  This agrees with July and August, when own-gaze labels showed the same.
- **Specialising on PA has a real effect, but it is small:** +0.013 over its control in 10 of 12
  subjects.
  - It costs AP 0.06, so using it would mean a second model that handles PA runs only.
  - Even then it would recover about 0.02 of PA's 0.06–0.09 shortfall against the null.
- **More training on all runs helps very slightly** (d3: +0.006 overall, 10/12). The loss curves
  agree: training loss is still falling at 20k steps (2.75 → about 2.4), while inner-validation r
  has nearly flattened.
- **PA-only training from the pretrained start (d1) loses AP entirely** (0.37), and its PA is no
  better than the pooled model's.

**Where stage 2 leaves the decoder:**
- It reads the eyes, transfers to unseen movies with a loss of about 0.05, and beats the null
  clearly on AP (+0.08).
- On PA it falls short of the null. The cause is the eyeball signal in PA, which is noisier for
  subjects whose field compresses the eyes. Neither training nor box placement can fix that.

### Stage 2b on the realigned + topup boxes (seed 0; 2026-12-10)

Every result above was obtained on boxes cut from the raw EPIs (decisions_to_review ★★26). The
same recipe (R, lr 6e-5, frozen folds) on boxes cut after mcflirt + topup
(`stageB_all_mcsdc`, `gm_cv_mcsdc`; pipeline and full tables in `docs/preproc7t.md`), paired
on the 191 runs both box sets score:

| r with own gaze, median | raw boxes | realigned + topup | paired Δ | subjects better |
|---|---|---|---|---|
| all (76) | 0.695 | 0.720 | +0.022 (p 1e-6) | 59 |
| AP (61) | 0.779 | 0.781 | +0.004 (p 0.08) | 33 |
| PA (70) | 0.641 | 0.672 | +0.032 (p 6e-7) | 54 |

Gain over the median null: all +0.030 (p 0.057; raw +0.001), AP +0.082, PA −0.032 (raw −0.059).

- The last sentence of the previous section was wrong in one respect: **preprocessing** could fix
  part of PA, about half of its deficit against the null. The remainder matches the PA eye-signal
  loss that topup cannot undo.
- The rule against the null (p < 0.05) is missed narrowly.

**Seed 1 (2026-12-10) replicates it.** New vs raw boxes: PA +0.020 (48/70, p 0.0004), AP −0.004
(n.s.). The pre-registered primary, both seeds averaged per subject, gives **+0.034 over the null
[+0.003, +0.044], p = 0.057: a miss** (the same p as seed 0 because the rank sums coincide,
W = 1095). Release gate vs production: all −0.025 (p 0.04), AP −0.017, PA −0.024. Exploratory:
the two-seed ensemble beats the null, +0.037 (48/76, p = 0.026), AP +0.086, PA −0.027
(`ensemble_A_all_R_lr6e-5_mcsdc_seeds01.tsv`). Full tables: `docs/preproc7t.md` § Results.

### Stage 2d on the realigned + topup boxes (fold 0, inner split, seed 0; 2026-12-10)

The three arms of stage 2d, run against 2b's fold-0 model on the new boxes
(`A_all_R_lr6e-5_mcsdc`), plus an AP-only arm d4, so that each encoding gets a model of its own.
Sources: `stageB_gm_pipeline.sh stage2d_mcsdc`;
`data/generated/gm_cv_mcsdc/scores/stage2d_seed0_fold0_*.tsv`; curves in `dash_gm_loss.html`.

- **The split:** the inner validation has 12 PA subjects and 7 AP subjects. That is one AP subject
  fewer than on the raw boxes, because the placement gate passes different runs.
- **The rule** is unchanged.
- **The reference is stronger than a3 was:** inner r is 0.663 on PA (a3: 0.618) and 0.756 on AP
  (a3: 0.728).

| Arm | PA Δ vs 2b (12) | Better | p | AP Δ vs 2b (7) | Better | Rule | Raw boxes, PA Δ |
|---|---|---|---|---|---|---|---|
| d1 PA runs only, 20k | +0.018 | 10/12 | 0.034 | −0.260 | 0/7 | fail | +0.005 (8/12) |
| d2 2b + 6k on PA runs | +0.020 | 12/12 | 0.0005 | −0.052 | 0/7 | fail | +0.019 (10/12) |
| d3 2b + 6k on all runs (control) | −0.003 | 4/12 | 0.20 | +0.005 | 6/7 | fail | +0.009 (9/12) |
| d2 vs d3 (specialisation alone) | **+0.034** | **12/12** | 0.0005 | | | pass | +0.013 (10/12) |
| d4 AP runs only, 20k (new) | −0.276 | 0/12 | 0.0005 | +0.029 | 6/7 | AP: not ruled | — |

What this shows:
- **Under the pre-registered rule, per-encoding training still fails.** d2 needed +0.03 over the
  pooled model on PA, and also over its control. It beats the control (+0.034, 12/12 subjects)
  but gains only +0.020 over 2b.
- **Specialising now helps both encodings more clearly:**
  - on PA, d2 beats its control in every subject; on the raw boxes it added +0.013;
  - on AP, the AP-only model beats the pooled model in 6 of 7 subjects, by +0.029.
- **More pooled training no longer helps.** d3 changes PA by −0.003 and AP by +0.005, so the pooled
  model is near its plateau. d2's gain therefore comes from specialising, not from extra steps.
- **The fine-tune and the AP-only model end in different places:**
  - d2's PA curve is still rising at 6k steps: 0.663, 0.678, 0.685 and 0.691 at 0, 2, 4 and 6k.
    A longer fine-tune might reach +0.03, but that would be a new, post-hoc arm.
  - d4's AP curve has flattened at about 0.80.
- **Models trained on one encoding still fail on the other:**
  - PA-only reaches 0.45 on AP, and AP-only reaches 0.37 on PA.
  - Topup now matches the two encodings' geometry (0.29 mm residual).
  - So what differs between AP and PA eyes is the signal itself. This fits PA's 30 % lower eye
    intensity.
- **A two-model decoder would gain about +0.02 on PA and +0.03 on AP,** on one fold and one seed.
  - That is below the bar set in advance, but about the size of the whole realign + topup gain.
  - A 5-fold test would settle it: pooled 2b, then a 6k-step fine-tune for each encoding (an AP
    fine-tune is untested), about 4 GPU-hours. It has not been queued (decisions ★★25).

### PI decision: two separate pipelines (2026-12-10)
The PI decided to train AP and PA as two separate pipelines, despite the pre-registered rule
(decisions ★★27). From here on each encoding has its own model, training run, scores and verdict.
The next step is a per-encoding training-regime plan: a higher peak learning rate annealed over a
longer run, and the epoching. It is agreed with the PI before anything runs. It is still open
whether a pipeline may start from a pooled checkpoint, as d2 did, or must start from the public
pretrained weights.
