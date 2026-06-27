# Gate-0 feasibility report

**Date:** 2026-06-27 · **Repo:** `hcpet` @ `77fed33` · **Data root:** `/tank/shared/2021/visual/HCP_movie_unprocessed`
**Checks run:** `just gate0-summary`, `just gate0-fov` (defaults → configured `HCPET_HCP_RAW_ROOT`).

Gate-0 sequences three cheap go/no-go checks *before* the heavy scaffold (docs/PLAN.md §0a). The two
automated tools cover checks **#1 (eyeball-FOV)** and **#2 (EyeLink usability triage)**; check **#3 (HCP 7T
screen geometry)** is a documentation fact-find that neither command can settle and is **still open**.

## Verdict

| Gate | Check | Criterion (PLAN / qa.yaml) | Result | Decision |
|------|-------|-----------------------------|--------|----------|
| **#1** | deepMReye eyeball-FOV pre-filter | ≥ ~60 % of EPIs plausibly cover the orbits | **all 725 runs (1450/1450 files) pass** | **GO** on FOV (pending Stage-B registration QC; dva *labels* still gated by #3) |
| **#2** | HCP `eyetrack_summary.csv` triage | training pool ≥ 15 subjects (`min_training_subjects`); GO/NO-GO #2 smoke floor ~5 GOOD subjects | **147 subjects** with ≥1 high-`eyefrac` run; **458/652 runs** at `eyefrac` ≥ 70 % | **GO** (large margin) |
| **#3** | HCP 7T screen geometry fact-find | projector distance/size known → HCP dva | **Not addressed by these tools** — `configs/geometry/hcp.yaml` still `distance_cm: null` | **OPEN / BLOCKING** for HCP dva + deepMReye labels |

**Bottom line:** both automated Gate-0 checks pass comfortably. The dataset is feasible for the full
A (EyeLink) + B (deepMReye) strategy. The only remaining Gate-0 blocker is the HCP 7T screen geometry
(check #3), which gates every HCP `pix→dva` conversion downstream.

## Dataset inventory (as scanned)

- **184** subjects with extracted `unprocessed/` imaging; **725** movie runs (725 VOLUME EPIs + 725 `_SBRef`).
- **652** EyeLink `*_eyetrack_summary.csv` across **165** subjects.
- **19** imaged subjects have **no** ET summary at all; **73** runs (725 − 652) lack a summary → no in-scanner
  EyeLink recorded. These are Stage-B (deepMReye) / unusable candidates from the outset.

## Gate #1 — eyeball-FOV pre-filter (`just gate0-fov`)

Ran the `nibabel`-only RAS bounding-box screen over **1450** NIfTIs = **725 movie runs × {VOLUME EPI, SBRef}**
(~75 s wall). The pre-filter (`FovBox.likely_covers_orbits`) requires the acquired slab to reach
`y_mm ≥ 120` **and** `z_mm ≤ −60`.

- **1450 / 1450 files pass — i.e. all 725 runs (100 %).** The SBRef shares its parent EPI's FOV, so these are
  725 independent acquisitions each counted twice; no truncated or atypical FOVs anywhere in the release.
- Geometry is uniform: **1.6 mm isotropic** voxels throughout. Typical (median) extent `y_max ≈ 152 mm` and
  `z_min ≈ −115 mm`; and even the **tightest** run clears both gates with room to spare — min `y_max ≈ 135 mm`
  (+15 mm over the `y ≥ 120` gate) and least-negative `z_min ≈ −77 mm` (17 mm past the `z ≤ −60` gate).
- 100 % >> the ~60 % descope threshold ⇒ **no reason to descope Stage B** on FOV grounds.

> **Caveat (carried from the tool's own NOTE):** this is a coarse, geometry-only screen calibrated to one
> example subject (102816). It confirms the *acquired slab* reaches where orbits typically sit; it does **not**
> confirm eyeball voxels carry usable signal. The authoritative check is the deepMReye registration QC
> (`plot_subject_report`) on ~10 EPIs spanning subjects and AP/PA — **still to run** as the Stage-B smoke test
> (GO/NO-GO #2 in PLAN §Stage B).

## Gate #2 — EyeLink usability triage (`just gate0-summary`)

Tabulated all 652 summaries → `data/generated/gate0_summary.tsv` (18 columns incl. `eyefrac`, `trcount`,
`trfrac`, `durfrac`, `srate`).

### ⚠️ `eyefrac` is a percentage (0–100), so the CLI's headline line is mis-scaled

The tool printed `eyefrac >= 0.7: 630/652 runs`, but `eyefrac` in the HCP CSVs is on a **0–100** scale
(values run 0 → 99.4; mean 72.5, median 82.2). The default `--eyefrac-min 0.70` therefore tests "≥ 0.7 %",
which nearly everything passes — it is **not** the `valid_fraction_min: 0.70` gate in `configs/qa.yaml`.
The meaningful threshold is **`eyefrac ≥ 70`**.

> **Action:** either change the CLI default to `--eyefrac-min 70.0`, or normalise `eyefrac` to [0,1] on read,
> and document the unit in `manifest.py`. Recomputed yields below use the corrected (percent) threshold.

### A+ / training-pool yield (corrected, `eyefrac` as %)

| Threshold | Runs passing | % of 652 |
|-----------|--------------|----------|
| ≥ 50 % | 535 | 82.1 % |
| ≥ 60 % | 495 | 75.9 % |
| **≥ 70 %** (qa.yaml `valid_fraction_min`) | **458** | **70.2 %** |
| ≥ 80 % | 362 | 55.5 % |
| ≥ 90 % | 195 | 29.9 % |

Per-movie GOOD (`eyefrac ≥ 70 %`) is even — no movie is systematically worse:
MOVIE1 112/164 · MOVIE2 107/163 · MOVIE3 122/162 · MOVIE4 117/163.

**Subject-level pool** (the unit for leave-subjects-out), at `eyefrac ≥ 70 %`:

| ≥ N GOOD runs | Subjects |
|---------------|----------|
| ≥ 1 | **147** |
| ≥ 2 | 130 |
| ≥ 3 | 104 |
| = 4 (all movies) | 77 |

147 subjects ≫ the `min_training_subjects: 15` floor and ≫ the ~5-subject GO/NO-GO #2 smoke floor — the
EyeLink-good pool is ample for leave-subjects-out training, with room to spare even after the stricter
Stage-A GOOD label is applied.

> `eyefrac` is only a *prior*. The real Stage-A GOOD label additionally requires `corr_to_normative ≥ 0.5`
> (vs the Stage-C C̄, x/y separately) plus the on-screen / interpolated / clock-fit gates (qa.yaml). So **458
> runs / 147 subjects is an upper bound** on the A+ pool from the free triage; expect attrition once those
> are computed. Even so the margin is robust: tightening the prior to `eyefrac ≥ 90 %` still leaves **75
> subjects** with ≥1 such run (`≥ 80 %` → 126) — 5× the `min_training_subjects = 15` floor — so GO #2 survives
> heavy attrition from the `corr_to_normative` / on-screen / clock gates.

### Independent cross-checks from the same CSVs

- **TRIALID / clock alignment looks clean.** `trfrac` (found vs expected TR markers) averages **99.46 %**, with
  **646/652** runs in [99, 101] %; `trcount` max = 921 matches the MOVIE1 expected `n_tr` (configs/project.yaml).
  Only **5** runs sit below 95 % `trfrac` — flag, don't worry, the Theil-Sen clock fit (Stage A) is designed for this.
- **No-signal runs:** **26** runs (across **13** subjects) have `eyefrac < 1 %` (eye lost the whole run) despite a
  summary being present → Stage-B fill-in or unusable.
- **Heterogeneity to handle in the parser:** sampling rate is **1000 Hz** for 584 runs but **500 Hz** for 68;
  `failsafe = 1` on 4 runs. Both must be auto-detected per file (already anticipated in PLAN Stage A).

## Recommended next actions

1. **Unblock Gate-0 #3** — fill `width_cm` / `height_cm` / `distance_cm` in `configs/geometry/hcp.yaml` from the
   HCP 7T reference manual. This is the only hard Gate-0 blocker and gates all HCP dva / deepMReye labels.
2. **Fix the `eyefrac` scale** in `hcpet.cli` / `manifest.py` (default `70.0`, or normalise + document).
3. **Run the Stage-B smoke test** — deepMReye `get_masks` + `run_participant` + `plot_subject_report` on ~10
   EPIs (mix of subjects, AP/PA) to convert the 100 % geometric pass into a verified eyeball-signal GO.
4. Proceed with the **MVP path** (PLAN): minimal Stage A on a high-`eyefrac` subset (the 77 four-movie subjects
   are the natural seed) → Stage C C̄ → Stage B small leave-subjects-out.

## Reproduce

```bash
just gate0-summary            # → data/generated/gate0_summary.tsv  (652 rows)
just gate0-fov                # → 1450/1450 likely covered
```
