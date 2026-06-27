# Data dictionary — canonical gaze representation

The **single** authoritative spec for a reconstructed gaze trace. Stages A/B/C/D
**import** these definitions from `src/hcpet/gaze.py`; they never redefine them.
(Avoiding four divergent schemas is the project's top correctness safeguard — see
`docs/PLAN.md`, "the one thing to get right".)

## Coordinate & unit contract

- **Units:** degrees of visual angle (**dva**). Pixels are an intermediate only.
- **Origin:** screen / movie centre = `(0, 0)`.
- **Sign:** `+x = right`, **`+y = up`** (vision/math convention). EyeLink raw is
  `+y = down`; the flip is applied once, in `geometry.py`, and tested.
- **Per-cohort geometry:** dva is computed from each cohort's *own* screen geometry
  (`configs/geometry/{offline,hcp}.yaml`). Cohorts do **not** share a pixel grid
  (offline 1920×1080 binocular; HCP in-scanner ~1024×768 monocular).

## `GazeTrace` — one object per subject × run

Two temporal resolutions share the schema below:

- **native** — 1 kHz (EyeLink) / acquisition rate; carries events (saccade/blink).
- **tr** — 1 Hz, aligned to fMRI volume centres (length = `n_tr`); the Stage-D input.

### Columns

| Column | Type | Units | Notes |
|---|---|---|---|
| `tr` | int | — | volume index (tr grid); `-1`/NaN for pre/post-scan native samples |
| `time_s` | float | s | time from first movie frame on the canonical movie clock |
| `gaze_x_dva` | float | dva | +right; NaN where invalid |
| `gaze_y_dva` | float | dva | +up; NaN where invalid |
| `confidence` | float | 0–1 | per-sample/per-TR quality; source-specific (see below) |
| `source` | enum | — | `eyelink_inscanner` \| `deepmreye` \| `offline` \| `hybrid` \| `normative_prior` |
| `eye` | enum | — | `left` \| `right` \| `mono` \| `cyclopean` |
| `segment` | enum | — | `clip_<k>` \| `rest` \| `validation_clip` |
| `version` | enum | — | movie version: `pre` \| `post` |
| `pupil` | float | a.u. | optional; arbitrary, only within-run z-scorable (absent for `deepmreye`) |
| `is_blink` | bool | — | native only; absent for `deepmreye` |
| `is_saccade` | bool | — | native only; absent for `deepmreye` |
| `is_interpolated` | bool | — | filled across a short gap |

### Confidence semantics by source

- `eyelink_inscanner` / `offline`: from sample validity + within-TR dispersion
  (+ drift-fit residual when `drift_corrected`).
- `deepmreye`: the model's per-TR predicted error (PE), conditioned on eyeball-coverage
  class; lower PE → higher confidence.
- `hybrid`: per-TR max/blend of the contributing sources.

## Released BIDS derivative (BEP020)

Per HCP subject × run, the fused trace is released as:

- `sub-<id>_task-movie_run-<i>_recording-<eye>_physio.tsv.gz` + `.json`
  (`Columns:[timestamp, x_coordinate, y_coordinate, ...]`, `SamplingFrequency`,
  `StartTime`, `RecordedEye`, screen geometry, `Sources`).
- `sub-<id>_task-movie_run-<i>_recording-<eye>_physioevents.tsv.gz` + `.json`
  (saccades/blinks/messages; absent for `deepmreye`-only runs).
- `sub-<id>_task-movie_run-<i>_desc-gaze1Hz_regressors.tsv` — the 1 Hz TR-aligned
  matrix (drop-in for nilearn/prfpy design matrices).

Each file carries the per-TR `source`, `confidence`, and `segment` channels and a
sidecar documenting pipeline version, deepMReye model hash, and QA thresholds, so the
three-source provenance is auditable. Offline `C̄` is released as a separate reference
derivative — it is a stimulus property, never a per-subject HCP fill-in.

## Source-selection cascade (released trace)

Tier 1 `eylink_inscanner` (A+) → Tier 2 `deepmreye` (B) → Tier 3 `hybrid`/`drift_corrected`
→ else `missing` (silent `normative_prior` fallback is forbidden). See `src/hcpet/validate.py`.
