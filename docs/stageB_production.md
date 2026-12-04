# Stage B production — scale-up, the AP/PA split, salvage deployment, topup

Covers the 2026-07-01 → 07-08 production phase (after `stageB_gonogo2.md`). Written
2026-08-20 when the project restarted after a pause; every number below is from the
July runs (logs in `logs/`, dashboards in `results/dashboard/`).

> **RESOLVED & RELEASED (2026-08-22) — read §5c (cause) and §5d (release).** The PA deficit was a **registration failure**:
> deepMReye's default linear registration clipped the orbit in 68% of PA runs. Re-extracting
> the cohort with `transforms=['Affine','Affine','SyNAggro']` lifted PA box placement from
> 32% to 94.5% and **PA held-out recovery from r=0.10 to r=0.70** — PA is now usable, and
> the AP/PA gap was an artefact, not a property of the data. AP salvage also improved
> (+0.343 → +0.535). §§1–5b are kept as the record of how we got there; their
> "PA is distortion-limited" framing is superseded.

**Bottom line (superseded by §5c — kept for the record):** deepMReye works at the paper benchmark on **AP-encoded runs**
(MOVIE1/4, held-out median r≈0.82 vs own EyeLink) and the AP salvage recipe is
**deployed**: 295 of the 298 no-EyeLink AP runs predicted, **233 trusted runs across
163 subjects** (trusted median r vs C̄ = 0.53), traces in
`data/generated/salvage_ap/traces/`. **PA (MOVIE2/3): topup correction was tested at full
cohort scale and does NOT rescue it (§5b, resolved 2026-08-21).** PA recovery is unstable
per run rather than uniformly distortion-limited; a strict confidence gate
(`euc ≤ 1.70`) can ship ~30% of PA runs at AP-comparable quality, pending an independent
validation of that threshold.

---

## 1 · Full-cohort preprocessing (`data/generated/stageB_all/`, 30 GB)

`scripts/stageB_run_all.py` (flock-guarded, resumable; launched via
`scripts/timer_stageB_all.sh`) extracted deepMReye eyeball boxes for **all 725 movie
EPIs** (184 subjects; MOVIE1_AP 184, MOVIE2_PA 183, MOVIE3_PA 179, MOVIE4_AP 179).
Finished 2026-07-04 00:53 (`FULL725.done`); `progress.csv` all-ok; ~2.7 min/run.
Known terminal QC-rejects (degenerate eyeball boxes, `nonzero_frac`≈0):
`680957_MOVIE1_AP`, `783462_MOVIE1_AP`, `901139_MOVIE4_AP`, `146937_MOVIE2_PA`.

## 2 · Multi-movie fine-tune (`stageB_mm`) — and the bimodal result

121 GOOD training runs pooled over all four movies, leave-subject-out
(`build_cohort_mm.py` → `stageB_production_mm.py`, fine-tune from OSF
`datasets_1to6.h5`). A mask-QC gate (`nonzero_frac ≥ 0.05`) was added after
empty boxes were found producing constant predictions (identical euc=3.5551).

Held-out vs own EyeLink (`validation_mm.csv`, 24 held-out runs): mean 0.54, median
0.73 — **bimodal by phase encoding**: **AP median 0.82** (n=11, range 0.59–0.89,
≈ the deepMReye-paper bar of ~0.84) vs **PA median 0.11** (n=10). The pooled mean
is a mixture artifact; always report AP and PA separately. `euc` (the model's own
predicted error) predicts accuracy at corr = −0.91 — the deployable confidence gate.
Note: `stageB_mm` saved **no weights** (only predictions); `stageB_ap`/`stageB_pa`
each saved `model_inference.weights.h5` (437 MB), and the deployed recipe needs
only the AP weights.

## 3 · Encoding split — PA is input-limited, not a pooling artifact

Fully separate AP-only (54 train runs) and PA-only (63) models, same held-out
subjects (`build_cohort_encoding.py`; `dash_encoding.html`):

| model | held-out r vs A+ |
|---|---|
| AP-only | **0.81** (pooled-AP 0.81) |
| PA-only | 0.24 (pooled-PA 0.25) |

Specialization does not fix PA. The input differs: **PA eyeball-box tSNR is half of
AP** (median 10.3 vs 18.9, Mann-Whitney p=3×10⁻⁶; `analysis_encoding_boxquality.py`),
and PA train loss floors at ~3.5 vs AP ~2.6 — consistent with susceptibility
distortion/dropout of the orbit under PA phase encoding.

## 4 · AP salvage deployment (the current deliverable)

`stageB_apply_ap.py` (predict-only, saved AP weights) applied to **all 298
no-EyeLink AP runs** (MOVIE1/4) on 2026-07-03:

- **295 runs predicted / 163 subjects** (3 skips = the degenerate-box QC-rejects; coverage is final);
- **233 trusted** at the `euc ≤ 1.6` gate (79%); trusted median r vs C̄ = **0.53**
  (reference: AP held-out vs C̄ = 0.61); **142/163 subjects** have ≥1 trusted run;
- per-TR traces: `data/generated/salvage_ap/traces/<subj>_<movie>.parquet`
  (`gaze_x_dva`, `gaze_y_dva`, `euc_conf`, `trusted`); manifest
  `salvage_ap/coverage.csv`; dashboard `dash_salvage_apply.html`.
- Disposition of the 62 untrusted runs is an open decision (release flagged vs `missing`).

## 5 · Topup test — confounded; the clean experiment is the open next step

Challenge (Tomas, 2026-07-08): the PA verdict used raw `unprocessed` EPIs with no
distortion correction, while SpinEchoFieldMap AP/PA pairs sit unused. Test:
`topup_pa.sh` (+`b02b0_nosub.cnf`; no subsampling because z=85 is odd; readout
0.0208 s) on 6 PA MOVIE2 runs → re-extract → predict with the **uncorrected-trained**
PA model (`topup_reextract_predict.py`, `topup_compare.py` → `dash_topup.html`).

Result: net +0.02 (0.27→0.29) despite eyeball tSNR 10.3→15.3. But the test is
**confounded by distribution shift** (train uncorrected / eval corrected): topup
rescued the worst subject (380036: 0.09→0.68) and broke the best (155938:
0.75→0.13). Also: **PA recovery is bimodal** — 155938 (0.75) and 671855 (0.67)
recover fine uncorrected — so PA must be gated per-run by `euc`, never blanket-
discarded. One unexplained case: 209228 corrected prediction all-NaN.

## 5b · RESOLVED (2026-08-21): topup does NOT rescue PA

`scripts/stageB_pa_corrected.sh` ran on node230 (the cluster mounts the old `/tank`
storage at `/research/FGB-CognitivePsychology-Knapen`): **88/88 cohort runs
topup-corrected, zero failures**, 88 corrected eyeball boxes, 64-run fine-tune with the
frozen stageB_pa recipe, both arms scored by the same scorer.

| held-out (paired, n=7) | uncorrected | topup-corrected |
|---|---|---|
| median r vs own EyeLink | **+0.100** | **+0.036** |
| mean r | +0.245 | +0.160 |

**Δ = −0.064 → no rescue. Option "adopt topup for PA" is ruled out.**

**The per-run pattern is the more important result.** Recovery churns between arms
(155938 MOVIE3 0.74→0.03; 671855 MOVIE2 0.67→0.00; 380036 MOVIE2 0.09→0.63; max swing
0.71), and *within* one arm a subject can have one run locked on and one lost (671855:
0.67 and 0.10 uncorrected). PA recovery is **unstable per run**, not uniformly
distortion-limited. Consequence for reading the number: the −0.064 delta sits inside that
churn, so this supports "correction does not rescue PA" but **not** "correction hurts".

**Deployability — the question that decides what customers get.** A trace is releasable
only if bad runs can be identified without ground truth:

- corr(euc, accuracy) on held-out runs: **AP −0.71**, PA uncorrected **−0.57**, PA
  corrected **−0.05**. Correction *destroys* the confidence gate — a second reason to reject it.
- But a **strict gate on the uncorrected arm works**: `euc ≤ 1.70` selects 3/10 held-out
  runs, worst-case r = **+0.67**, while the next run up (euc 1.76) is −0.13. Clean
  separation, ~30% yield at AP-comparable quality. **Caveat: threshold chosen post-hoc on
  those same 10 runs — needs an independent validation pass before release.**
- Oracle best-of-both median **+0.63**: most PA runs are recoverable by *some* training,
  so the ceiling is far above either single arm.

**Next steps, in order:** (1) validate the `euc ≤ 1.70` PA gate on runs that did not choose
it — this, not more topup, is what stands between us and shipping a PA subset; (2) **seed
ensemble** — retrain PA several times on the *existing* masks and test whether averaging
raises accuracy and widens the gate beyond 30% yield (cheap: no topup, no new
preprocessing); (3) then **harmonize one approach across both PE directions**. Interactive
evidence: `notebooks/02_pa_decision.py` → `results/dashboard/dash_pa_decision.html`.

## 5c · ROOT CAUSE (2026-08-21): the eyeball box is mis-placed — a registration failure

Tomas flagged mis-registered boxes in the eyeball dashboards. QA-ing all 813 extracted
boxes (`src/hcpet/regqa.py`, `scripts/analysis_regqa.py`,
`results/dashboard/dash_regqa.html`) found the cause of the PA deficit — and it is not PA.

**Mechanism.** deepMReye registers each run to its template with a linear `Similarity`
transform, then cuts a **fixed** box in template space. A slightly-off registration clips
the orbit: the box still holds bright tissue, still trains, still emits confident
predictions, and the only existing gate (`nonzero_frac ≥ 0.05`) never notices. `edge_frac`
— the share of eyeball-bright voxels touching the box boundary — measures it.

| | AP | PA |
|---|---|---|
| boxes well-placed (`edge_frac ≤ 0.05`) | **89%** (319/360) | **32%** (108/338) |
| median `edge_frac` | 0.002 | 0.110 |

**Causal, tested within AP alone so phase encoding cannot confound:** AP salvage runs with
a placed box score median r = **+0.531** vs the normative trace; clipped ones **+0.021**
(n=295, Mann-Whitney **p = 6×10⁻¹⁷**; corr(edge_frac, r) = −0.59).

**It explains the encoding gap.** PA runs *with* a placed box recover at median r = **+0.73**
(n=3), close to AP's +0.82 (n=11); PA runs with a clipped box give +0.09 (n=7).
corr(edge_frac, recovery) = −0.81 over the 21 labelled runs.

**It explains §5b.** Topup does not fix placement (median edge_frac 0.086 → 0.084; repaired
8 runs, broke 11). It only re-rolled marginal registrations — the churn that §5b read as
per-run instability. The topup verdict stands; its *interpretation* was wrong.

**The failure is systematic**: the eyeball mass spills over the **z_hi** face (0.149 of
bright voxels vs 0.004 when well-placed), i.e. a consistent offset, not random noise.

**Product impact: 10 of the 233 AP runs released as trusted have clipped boxes** and ~0
accuracy against C̄ — `euc` is blind to mis-placement. Adding `edge_frac ≤ 0.05` to the
release gate removes exactly those 10.

**The remedy was documented all along and never used.** Every extraction ran
`run_participant` with default `transforms=None`. deepMReye's own source comments:
*"If registration fails quality check, try ... transforms=['Affine', 'Affine', 'SyNAggro']"*.
`scripts/stageB_regfix_pilot.py` tests it on 7 mis-placed PA runs with known recovery,
writing to `data/generated/regfix_pilot/` so production masks are untouched.

### Pilot result (2026-08-21): the fix works, and it is safe

`scripts/stageB_regfix_pilot.py` re-extracted with `transforms=['Affine','Affine','SyNAggro']`;
scored by `scripts/analysis_regfix_pilot.py`:

| | before (Similarity) | after (Affine+SyNAggro) |
|---|---|---|
| well-placed, all 13 piloted runs | 4 / 13 | **13 / 13** |
| mis-placed PA runs repaired | — | **7 / 7** |
| already-good AP runs preserved | — | **4 / 4** (edge_frac stays 0.000) |
| median `edge_frac` | 0.128 | **0.000** |

It even rescues total extraction failures: **783462 MOVIE1** was degenerate
(`nonzero_frac` 0.000 — one of the 3 runs the salvage apply could not predict at all) and
comes back as a clean box (`nonzero_frac` 0.573, `edge_frac` 0.000, balance 0.87).
**412528 MOVIE4**, one of the 10 wrongly-shipped trusted runs, goes 0.066 → 0.000.

Visually decisive: the production boxes show no recognisable orbits; the re-extracted ones
show two compact symmetric eyeballs in every case. Cost ~250 s/run (vs ~160 s for
Similarity).

**Still unproven:** that a repaired box *recovers gaze*. The evidence predicts it strongly
(PA runs that happen to be well-placed already recover at r≈0.73), but confirming it needs
a retrain on re-extracted boxes — predicting with the current model would repeat the
distribution-shift mistake of §5b.

### Cohort re-extraction (2026-08-22): placement repaired at scale

`scripts/stageB_reextract_all.py` re-extracted **725/725 runs, zero failures** (~410 s/run,
12 workers, ~7 h, 38 GB). The manipulation check `scripts/analysis_regqa_gate.py` — which
the pipeline runs *before* any GPU time, so a bad re-extraction cannot be trained on —
returned **GATE PASS**:

| | old (Similarity) | new (Affine+SyNAggro) |
|---|---|---|
| AP well-placed | 88.6% (319/360) | **99.7%** (362/363) |
| PA well-placed | 32.0% (108/338) | **94.5%** (342/362) |
| AP median `edge_frac` | 0.0016 | 0.0000 |
| PA median `edge_frac` | 0.1099 | **0.0014** |

All **27 previously-degenerate boxes are gone** (0 degenerate, 0 unreadable in the new arm),
so the runs that could not be predicted at all are now usable. AP improved too — the 11% of
AP boxes that were clipped are essentially all repaired.

### Retraining result (2026-08-22): PA IS FIXED — held-out r 0.10 → 0.70

Both encodings retrained on the re-registered boxes with the identical frozen cohort, the
same seed, epochs and scorer (`scripts/stageB_syn_pipeline.sh`, compared by
`scripts/analysis_syn_compare.py`):

| held-out vs own EyeLink | old (Similarity) | new (Affine+SyNAggro) |
|---|---|---|
| **PA median r** | +0.100 (n=10) | **+0.704 (n=13)** |
| AP median r | +0.836 (n=11) | +0.832 (n=11) |
| PA salvage vs C̄ | +0.057 (n=7) | **+0.310 (n=8)** |
| **AP salvage vs C̄** | +0.343 (n=16) | **+0.535 (n=16)** |

**The prediction was quantitative and it landed.** §5c predicted that if mis-placement was
the cause, fixing it should take PA to the ~0.73 that already-well-placed PA runs achieved.
It reached **0.704**. Per-run, 6 of the 10 paired runs jumped between +0.43 and +0.77
(406836 MOVIE3 −0.130 → +0.636; 671855 MOVIE3 +0.097 → +0.787; 114823 MOVIE2 +0.053 →
+0.745), while the two runs that were *already* good stayed good (155938: 0.74 → 0.70,
0.75 → 0.71 — within noise). **11 of 13 PA held-out runs now clear r > 0.5; 7 clear 0.7.**

**Four runs were rescued from being unscorable at all** — 114823_MOVIE3, 185442_MOVIE3,
209228_MOVIE3 (held-out) and 146937_MOVIE2 (salvage) had degenerate boxes under Similarity.
The paired table above excludes them, so it *understates* the gain.

**AP did not regress** (0.836 → 0.832, well within run-to-run noise) — but **AP salvage
improved by more than half** (+0.343 → +0.535), because the ~11% of clipped AP boxes were
repaired too. That is the actual released product.

Caveats worth carrying: the `euc` confidence gate weakens on AP (−0.48 → −0.19) simply
because there is little bad left for it to predict — **placement, not `euc`, is now the
primary quality control**. And two salvage subjects (130518, 145834) also contribute
training runs, so their salvage scores are not subject-blind.

## 5d · RELEASED (2026-08-22): harmonized model, all encodings, BEP020 derivative

**Harmonized.** One pooled model on all four movies (121 training runs vs 54+67) matches the
per-encoding pair within tolerance — AP 0.832 → 0.815, PA 0.704 → 0.697
(`analysis_harmonize_compare.py`). **The AP/PA split is retired**; `stageB_mm_syn` is the
single production model, one registration, one convention.

**Applied everywhere.** `stageB_apply_all.py` predicted all 580 runs lacking a Stage-A GOOD
label, both encodings, from the re-registered boxes: 560 predicted, 20 refused by placement.

**Release gate changed, on evidence (decision ★★14).** `euc ≤ 1.6` was inherited from the old
AP model and does not transfer: the scale shifted (median 1.39 → 1.69 AP / 1.94 PA) and, with
registration fixed, `euc` stopped predicting quality (corr with r-vs-C̄ = +0.007 AP / +0.013
PA, was −0.34; median quality flat from 0.520 at ≤1.6 to 0.528 at ≤2.6). It would have
discarded ~75% of runs for nothing. **The gate is placement alone** — the signal validated
against ground truth — with `euc` published as an advisory per-TR channel.

**The derivative** (`data/derivatives/hcpet-gaze`, 40 MB, 709 physio pairs):

| source | AP | PA | total |
|---|---|---|---|
| `eyelink_inscanner` (Tier 1) | 65 | 80 | **145** |
| `deepmreye` (Tier 2) | 297 | 263 | **560** |
| `missing` (withheld) | 1 | 19 | **20** |

**705 runs released across 184 subjects; 165 subjects have all four movies.** Coverage is
denominated against every run that *has* a box, so a rejected run appears as `missing` with
its reason instead of vanishing. C̄ ships under `reference/` as a stimulus-level derivative,
never as a per-subject fill-in.

**Next steps:**
1. Stage D can start — the derivative is the handoff (`docs/data_access_plan.md` phase 2:
   build `hcpet.access` over it).
2. Graded Tier-1 confidence: the released EyeLink confidence is binary (valid/invalid per
   TR) because it comes from a cached median trace; plumb the per-TR valid fraction through
   from Stage A.
3. Revisit the flicker-cleaner thresholds (★2) — they still cap the Tier-1 pool at 58
   subjects, and a change there would regrow labels and justify a retrain.

## 6 · Side findings (July QC interlude)

- **Validation-clip test-retest** (`analysis_testretest.py`, offline cohort):
  the four repeats are **not interchangeable** — ISC 0.61→0.54→0.45→0.42
  (slope −0.068/step, p=1.3×10⁻⁷; 1st-vs-4th Wilcoxon p=9.5×10⁻⁷), dispersion
  +0.31 dva/step. Gaze individuates with exposure; repeats are not noise-only
  replications. (Fixed order confounds repetition with time-on-task.) In-scanner
  EyeLink + deepMReye layers still to fold in.
- **Registration QC** (`dash_registration.py`): worst-first eyeball-box review;
  now stale (predates the full-725 run) — regenerate if needed.

## 7 · Open items (updated 2026-12-03)

Closed since August: AP/PA harmonization (§5d, one pooled model), the BEP020 export
(§5d, `data/derivatives/hcpet-gaze`), the 62 untrusted salvage runs (`euc` retired as a
gate, ★★14), and the `euc ≤ 1.70` PA gate / seed-ensemble ideas (moot once placement was
fixed). Status overview: `just dashboards` → `results/dashboard/status/index.html`.

1. **Stage D / `hcpet.access`** — phase 2 of `docs/data_access_plan.md`, over the derivative.
2. **Flicker ★2** (`decisions_to_review.md`): still the main training-pool limiter
   (58 subjects); a threshold change regrows labels → retrain → rescore.
3. **Graded Tier-1 confidence**: plumb the per-TR valid fraction through from Stage A.
4. **Salvage validation is not fully subject-blind**: 130518 and 145834 contribute
   training runs.
5. `209228` topup NaN unexplained; `stageB_mm` has no saved weights;
   `dash_registration` and `dash_topup` are superseded July artefacts.
6. **Group-median training** (PI spec + decisions, 2026-12-04): Phase 1 = conservative gaze reference from the GOOD runs' .asc (>50%-valid TRs, ≥150 ms dead zone, every parameter swept); Phase 2 = deepMReye 0.5.0 fine-tune on the median after the PI's sign-off. See docs/stageB_groupmedian.md.
