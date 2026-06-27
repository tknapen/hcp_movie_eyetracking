# Stage A + C progress — geometry, flicker cleaning, two direct datasets

**Date:** 2026-06-27 · **Branch:** `feat/stage-a-c-gaze-pipeline` (not pushed)

This note records the work after Gate-0: the HCP screen-geometry decision, a new
biomechanical-flicker gaze cleaner, real implementations of Stage A (in-scanner HCP
EyeLink) and Stage C (offline binocular replication), and a first cross-cohort comparison
of the two **direct** eye-tracking datasets. All of `just check` (ruff + ty + pytest +
marimo) is green; the heavy real-data validation runs via `scripts/validate_stages.py`
(needs the lab data roots, excluded from `just check`).

## 1. HCP screen geometry — Gate-0 #3 unblocked (working assumption)

Per the PI: the HCP 7T projected screen is taken as **16° tall** over its 768-px height,
i.e. **48 px/deg with square pixels** (width = 16 × 1024/768 ≈ 21.33°). Because this is
given as an *angular extent* (not physical cm/distance), `ScreenGeometry` gained a
**linear angular model** (`dva = (px − centre) · deg_per_px`) selected when `height_deg`
is set; the offline rig keeps its **physical tangent model** (measured 1920×1080 @ 165 cm,
~81 px/deg). `configs/geometry/hcp.yaml` now carries `height_deg: 16.0`; the round-trip and
sign tests pass for both cohorts. This is provisional — fill in measured projector
geometry when available (switching to `width_cm/height_cm/distance_cm` transparently
re-selects the tangent model). The PLAN's "reject legacy 48 px/deg" caveat was about the
*offline* rig only; 48 px/deg is the intended **HCP** value.

## 2. Biomechanical flicker cleaning (`src/hcpet/quality.py`)

fMRI EyeLink emits "valid" samples that flicker with biomechanically impossible dynamics —
**not** flagged as data loss by the tracker, and **worse on the vertical axis**. The new
detector flags two signatures, in **dva** units, axis-aware (vertical thresholds tightened
by `vertical_factor = 0.6`):

1. **impossible kinematics** — velocity or acceleration above a physiological ceiling
   (1000 °/s, 100 000 °/s²) — catches single dropout spikes.
2. **oscillatory flicker** — a window that is simultaneously **fast** (windowed RMS
   velocity > 50 °/s) and **tortuous** (straightness = |net displacement| / path length
   < 0.5). This pairing is the crux: a *saccade* is fast but straight (passes), fixational
   *drift* is tortuous but slow (passes), and only genuine flicker is both. An earlier
   reversal-count design over-flagged fixation 4×, because at 1 kHz sensor noise flips the
   velocity sign almost every sample — straightness is noise-robust where a reversal
   counter is not.

Thresholds live in `configs/qa.yaml` (`flicker:`) and are easy to tune. Validated on a
clean fixation (≈0 % flagged), a realistic 10° saccade (not flagged), 80 Hz flicker
(flagged both axes), and a moderate 30 Hz/0.3° oscillation that is flagged **vertically
but not horizontally** — the required asymmetry (8 tests in `tests/test_quality.py`).

On a real high-quality HCP run (100610 MOVIE1, summary eyefrac 0.95) the per-axis flicker
flag is **x ≈ 3 %, y ≈ 11 %** — vertical ≈ 3.5× horizontal, matching the PI's expectation
that the artefact is real, prevalent, and worse vertically.

## 3. Stage A — in-scanner HCP EyeLink (`src/hcpet/eyelink.py`, `io.py`)

`io.read_asc` wraps pymovements (samples + EyeLink blink/saccade events; the `TRIALID`
marker is lifted into a per-sample TR column; binocular pixels are kept for Stage C). The
pipeline: `parse_and_align` (TRIALID → 0-based movie TR, with a clock sanity gate) →
`clean` (px→dva, then the shared `quality.clean_dva_trace`: blink ∪ loss ∪ flicker →
short-gap interpolation → per-run median recentre) → `to_tr_grid` (1 Hz aggregate) →
`compute_qa`. On 100610 MOVIE1: 921/921 TRIALID markers, median spacing 1000.00 ms,
valid-fraction 0.84 after flicker removal (vs 0.95 raw eyefrac, the difference being the
flicker the tracker did not flag).

## 4. Stage C — offline binocular replication (`src/hcpet/offline.py`)

Located the dataset at `/tank/shared/2025/K3/data/bids` (21 subjects × 4 runs, binocular
HV13, 1920×1080 @ 165 cm). `parse_offline` handles the binocular stream (eye policy
left / right / cyclopean-mean), aligns to the movie via the exptools2
`start_type-stim_trial-1_phase-1` onset MSG, reuses the **same** `clean_dva_trace`, and
clips to the movie window. The run→movie map is **read from each run's `events.tsv`
`movie_file`**, not assumed (e.g. `run-1` showed `7T_MOVIE2_HO1`, the Pre version, 918 s —
matching MOVIE2's 918 TRs). `build_normative` makes the per-movie group-median trace C̄ +
dispersion; `stimulus_drivenness_ceiling` gives the leave-one-subject-out ceiling;
`alignment_lag_test` is the cross-cohort lag gate. Cyclopean averaging lowers the flicker
flag (≈0.16 vs 0.20 left-eye) as expected.

## 5. Comparing the two direct datasets (`scripts/validate_stages.py`)

`validate.cross_method_metrics` scores two traces on the shared 1 Hz grid (per-TR Pearson
r_x/r_y **separately**, median Euclidean error, 2D gaze-density CC). Smoke comparison on
**MOVIE2_HO1**: offline C̄ from 12 subjects (leave-one-subject-out **ceiling r_x = 0.68,
r_y = 0.64**) vs high-eyefrac HCP A+ subjects.

| HCP subj | valid | flicker | r_x @lag0 | r_y @lag0 | best lag (TR) | **r_x @lag** | **r_y @lag** |
|----------|-------|---------|-----------|-----------|---------------|--------------|--------------|
| 155938   | 0.98  | 0.08    | −0.02     | 0.03      | **25**        | **0.71**     | **0.68**     |
| 130114   | 0.96  | 0.16    | −0.04     | 0.00      | **25**        | **0.71**     | **0.71**     |

**Headline:** at the naive lag 0 the two cohorts look uncorrelated (r ≈ 0), but a wide lag
search finds a **single, subject-consistent offset of 25 TR ≈ 25 s**, and at that offset
HCP-vs-C̄ reaches **r ≈ 0.68–0.71 — i.e. the offline stimulus ceiling itself**. The
in-scanner HCP reconstruction and the offline normative therefore measure the *same* gaze
signal: this validates Stage A (geometry + flicker + clean) and Stage C end to end.

The 25 s offset is a clock zero-point difference, not a coordinate error: the offline trace
is referenced to the `start_type-stim_trial-1_phase-1` marker, which precedes the movie
content by the offline **24 s start fixation** (`expsettings.yml design.start_duration`).
Fold that constant into the Stage-C onset (or key the post-fixation marker) and lag → 0;
this is exactly what the PLAN's validation-lag gate is for, and it should be re-confirmed
per movie once `segments.py` (the cut list) restricts the comparison to movie-content TRs.
Run `scripts/validate_stages.py --max-lag 120` to reproduce.

## What is committed vs deferred

**Done + tested + validated on real data:** angular geometry; flicker cleaner; Stage A
parse/align/clean/QA; Stage C parse/normative/ceiling/lag; cross-method metrics; the
cross-cohort smoke script. `just check` green (41 tests, all synthetic/data-free).

**Deferred (clear TODOs):** segment/cut-list annotation (`segments.py` needs the published
HCP cut list) → so traces are intermediate frames, not yet the canonical BIDS `GazeTrace`;
`hedfpy` pupil bandpass (heavy env); the full usability table + 3-tier GOOD label (needs
`corr_to_normative` against C̄); BIDS BEP020 export; Stage B/D. Pre-vs-Post movie-version
confirmation across cohorts is what the lag test guards.
