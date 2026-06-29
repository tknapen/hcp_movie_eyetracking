# Stage A usability table — A+ yield (the deepMReye LSO contract)

**Date:** 2026-06-29 · **Table:** `data/generated/usability_table.tsv` (650 runs) ·
**Built by:** `scripts/build_usability_table.py` (Stage A × `eyelink.compute_qa`, content TRs
only, vs the cached offline C̄ per movie).

Each HCP movie run is parsed + aligned + cleaned (Stage A), scored on **movie-content TRs
only** (`segments.content_tr_mask`), and given the 3-tier label (`configs/qa.yaml`): **GOOD**
needs the basic gates (`valid_fraction≥0.70`, `on_screen≥0.85`, `interpolated≤0.30`,
clock-fit ok) **and** `corr_to_normative≥0.50` on **both** axes vs the offline C̄;
**usable-with-care** needs the basic gates and corr ≥0.30; else **unusable**.

## Result

| tier | runs |
|---|---|
| GOOD | **145** |
| usable-with-care | 14 |
| unusable | 491 |

**GOOD = 145 runs across 58 distinct subjects.** LSO pool depth:

| ≥ N GOOD runs | subjects |
|---|---|
| ≥1 | **58** |
| ≥2 | 44 |
| ≥3 | 28 |
| =4 (all movies) | 15 |

Per movie: MOVIE1 36 · MOVIE2 34 · MOVIE3 46 · MOVIE4 29 GOOD runs (even).

**58 GOOD subjects ≫ the `min_training_subjects = 15` floor**, and ≫ the ~5-subject
GO/NO-GO #2 smoke floor → the deepMReye training pool is ample. **GO.**

## What the gates actually do (quantified)

- **161 runs** pass the basic gates. Of those, **99 %** clear `corr_x≥0.5`, **90 %** clear
  `corr_y≥0.5`, **90 %** both → 145 GOOD. So `corr_to_normative` is a *light* additional
  filter; the **basic gates are the main discriminator**.
- **Vertical is the limiter** (as expected — vertical flicker): median `corr_x = 0.67` vs
  `corr_y = 0.63`, and **all 14** usable-with-care runs are `x≥0.5 but y<0.5` (zero the other
  way). If a bigger pool were ever needed, relaxing the **y** corr threshold (not x) is the
  lever — but 58 subjects is already ample, so the strict 0.50/both stands.
- The pool is smaller than the Gate-0 eyefrac-only upper bound (147 subjects at eyefrac≥70 %)
  mainly because the **biomechanical flicker cleaning** lowers `valid_fraction` (it removes
  the high-frequency dropout the tracker did *not* flag) and the on-screen/content-TR gates
  bite — i.e. the strict pool is the *trustworthy-gaze* subset, which is the point.
- **69 runs** had no usable eyetracking (missing/unreadable `.asc`) → correctly unusable;
  these (and the low-`valid` runs) are exactly what **Stage B (deepMReye)** fills in.
