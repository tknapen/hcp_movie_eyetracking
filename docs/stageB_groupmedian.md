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

Still open: the screen edge against the full 1024×768 vs the movie frame (Q6), the 68 ×
500 Hz `HTARGET` runs that the parser rejects (Q7), and centring (median vs detrend, Q3,
now a sweep arm).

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
# another baseline, e.g. after the PI picks a setting:
just gm-clean 24 --set dmz_ms=250 --out data/generated/gm_dmz250
just gm-reference --gm data/generated/gm_dmz250 --html results/dashboard/dash_gm_gaze_dmz250.html
```

## Phase 1 results

_Filled in when the 2026-12-04 runs finish._

## Phase 2

_Not started; waits for the PI's sign-off on Phase 1._
