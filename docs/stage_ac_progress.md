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
**MOVIE2_HO1**: offline C̄ from 12 subjects (leave-one-subject-out **ceiling r_x ≈ 0.68,
r_y ≈ 0.62**) vs high-eyefrac HCP A+ subjects, at the **naive lag 0** (no fudge):

| HCP subj | valid | flicker | **r_x** | **r_y** | median Euclid err (dva) | lag (TR) |
|----------|-------|---------|---------|---------|--------------------------|----------|
| 155938   | 0.98  | 0.08    | **0.71**| **0.67**| **0.92**                 | 0        |
| 130114   | 0.96  | 0.16    | **0.71**| **0.70**| **1.04**                 | 0        |
| 467351   | 0.27  | 0.80    | 0.63    | 0.64    | 2.52                     | 0        |

**Headline:** the two **direct** datasets agree **at the offline stimulus ceiling**
(r ≈ 0.68–0.71) with **~1 dva median error, at lag 0** — even the deliberately-bad subject
(valid 0.27, 80 % flicker) still recovers the gross gaze signal (r ≈ 0.63). This validates
Stage A (16°/48 px-deg geometry + flicker + clean) and Stage C end to end: the in-scanner
HCP reconstruction and the offline normative measure the *same* gaze.

Getting to lag 0 required keying the offline clock to the **movie-content** marker
(`start_type-stim_trial-0_phase-1`), not the **start-fixation** marker — they differ by a
constant **25 s** (24 s `start_duration` + 1 s `fix_movie_interval`), confirmed by the
movie-end (`phase-2`) marker landing exactly `movie_duration` later. An earlier keying on
the fixation marker showed r ≈ 0 at lag 0 and a 25-TR best lag; `movie_onset_ms` now keys
the movie marker (with a span sanity-check), so the validation-lag gate passes natively.
Reproduce: `uv run python scripts/validate_stages.py --movie MOVIE2_HO1`. Re-confirm per
movie once `segments.py` (the cut list) restricts the comparison to movie-content TRs.

## 6. `segments.py` — movie cut list (Stage 0c, done)

Cut the clip/REST/validation timeline **straight from the stimulus mp4s** (ground truth,
`/tank/shared/2020/hcp_movie/movies/`) via ffmpeg frame-luminance: REST = sustained
near-black ("REST" white-on-black, ~20 s), clips = everything between, the final ~83 s
clip = the repeated validation montage. Committed per movie to
`configs/movie_segments/MOVIE{1..4}.tsv` (`scripts/build_segments.py`); `build_segment_table`
expands to the per-TR `{clip_k, rest, validation_clip}` table; `content_tr_mask` restricts
QA/metrics to movie-content TRs. Pre/Post versions differ only by a ≤1 TR shift of the
validation onset (negligible at 1 Hz). Detected structure: MOVIE1 4 clips, MOVIE2 3, MOVIE3
4, MOVIE4 3, each + an 82.2–82.5 s validation clip.

`verify_boundaries` confirms the cut against the offline C̄: the discriminator is **group-
median gaze speed** (clips move ~4.5× faster than REST on MOVIE2; the C̄ tracks stimulus
motion in clips, sits still on the blank REST). Note: cross-subject *dispersion* does **not**
separate (REST pins everyone to centre → low dispersion), and single-subject speed doesn't
either — only the group-median speed inverts cleanly at the boundaries.

## What is committed vs deferred

**Done + tested + validated on real data:** angular geometry; flicker cleaner; Stage A
parse/align/clean/QA; Stage C parse/normative/ceiling/lag; cross-method metrics; the
cross-cohort smoke script; **`segments.py` + the committed cut lists**. `just check` green
(46 tests, all synthetic/data-free).

**Deferred (clear TODOs):** the full usability table + 3-tier GOOD label (now unblocked —
needs `corr_to_normative` vs C̄ on content TRs); canonical BIDS `GazeTrace`/BEP020 export;
`hedfpy` pupil bandpass (heavy env); **Stage B (deepMReye)** — development plan now written
in [`docs/stageB_plan.md`](stageB_plan.md); Stage D. The Pre/Post version difference is
confirmed sub-TR (validation onset only) and dismissable for gaze.
