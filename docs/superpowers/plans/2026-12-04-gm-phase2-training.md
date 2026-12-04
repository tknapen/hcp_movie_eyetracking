# Group-Median Training, Phase 2: deepMReye Fine-Tuning on the Gaze Reference

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Prerequisite: Phase 1 is done and signed off by the PI.** Phase 1 is `docs/superpowers/plans/2026-12-04-gm-phase1-gaze-reference.md`; its sign-off is Task 13 there. This plan reads Phase 1's outputs and never changes them:
- `data/generated/gm/reference/runs.tsv`, `gm/reference/median/`
- `gm/conservative/<MOVIE>/<subject>.parquet`
- `src/hcpet/conservative.py`, `ConservativeParams`

**Goal:** Fine-tune deepMReye 0.5.0 on leave-subjects-out group-median gaze paths, following the Nau et al. 2025 Sherlock recipe. Then test each model against every held-out subject's own Phase-1 ground-truth path.

**Architecture:**
- `src/hcpet/gmeval.py` holds the fold assignment and the scoring.
- `build_group_median.py` (analysis env) turns the Phase-1 reference into 5 leave-subjects-out folds plus a release fold. Each fold gets its medians, deepMReye labels and run lists as csv/npy.
- A deepmreye-env trainer (deepMReye 0.5.0, Keras 3, boxes cut by 0.5.0) fine-tunes one fold per call on the GPU.
- An analysis-env scorer compares the new predictions, production's predictions and pretrained-only predictions on the same held-out runs.

**Tech Stack:** numpy, scipy (`wilcoxon`), polars, matplotlib, pytest, ruff, ty; pixi `deepmreye` env = deepMReye 0.5.0 / TensorFlow 2.21 / Keras 3.15; `just`.

**Spec:**
1. The PI's spec, verbatim below.
2. Nau et al. 2025, *Nature Communications* 16:7865, Methods "Decoding gaze position using DeepMReye" (p. 11–12).
3. Appendix A.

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

The 50 % rule is implemented as "a TR keeps its value only if ≥ 50 % of its nominal samples are valid" (the paper's wording; the spec's literal wording would keep mostly-empty TRs). This is Phase 1's open question Q1, and the threshold is one config key.

**Where this plan departs from the paper, on purpose:**
- **Test reference.** Nau et al. scored each participant's decoded path against the *group median*, in sample: every MRI subject was in the fine-tuning set. The spec says to test against the *individual* gaze paths. So the primary metric here is r(decoded, own conservative path), on subjects held out of both the median and the training MRI. r(decoded, out-of-sample fold median) is reported alongside it (`r_med`), as the leakage-free analogue of the paper's number. The release fit (Task 23) also reports the paper's in-sample version, so the two papers' numbers can be set side by side.
- **Boxes.** The boxes are those cut by deepMReye 0.5.0 (`data/generated/stageB_all_v050`). That is the same release as the trainer, and the one the PI asked for. They are not the deepMReye 0.3 boxes in `stageB_all_syn` that production used.

## Global Constraints

- Never write to `data/raw/` (deny rule); the cleaner only reads the raw `.asc`.
- Do not commit anything under `data/`, `results/` or `logs/`; commits happen only after the user approves execution, and each commit message ends with the attribution trailer your session's instructions specify.
- Analysis env = `uv run …` (imports `hcpet`, polars, numpy ≥ 2). deepmreye env = `pixi run -e deepmreye …` (deepMReye 0.5.0, Keras 3; `PATH="$HOME/.pixi/bin:$PATH"`); it never imports `hcpet` or polars and reads only csv/npy/pickle.
- TR = 1.0 s; n_TR = MOVIE1 921, MOVIE2 918, MOVIE3 915, MOVIE4 901; encodings MOVIE1/4 = AP, MOVIE2/3 = PA.
- Gaze is dva, screen-centred, +x right, +y up (`ScreenGeometry.pix2dva`, linear model, 48 px/deg); edges are tested in raw pixels.
- Lab style: pure, typed (jaxtyping), tested functions in `src/hcpet/`; plot functions only in `src/hcpet/viz.py` (take data + `ax`, return Axes, never save); scripts compose; tests are synthetic only and mirror `src/`.
- Quality gate per task: `uv run ruff check --fix && uv run ruff format`, `uv run ty check src`, `uv run pytest <file> -q`; the full suite (`uv run pytest -q`) before every commit. `pyproject.toml` sets `filterwarnings = ["error"]`, so new code must not emit warnings.
- Every threshold lives in the `conservative:` block of `configs/qa.yaml` and is read through `hcpet.config.load_conservative_config` (all keys required).
- GPU node: one Tesla T4 (15 GB), 80 cores, 754 GB RAM; `/tank` is not mounted on node230, so long commands export `HCPET_HCP_RAW_ROOT=/research/FGB-CognitivePsychology-Knapen/shared/2021/visual/HCP_movie_unprocessed` (the committed `.env` still points at `/tank`).
- Long jobs (cleaning all runs, any GPU fit) run in the background with a log under `logs/`; do not poll them.
- The released BEP020 derivative (`data/derivatives/hcpet-gaze`) is not touched by this plan.
- **Boxes and the placement gate come from deepMReye 0.5.0.** Boxes are `data/generated/stageB_all_v050/mask_*.p`. The gate is `placed` in `data/generated/regqa/boxes.parquet` with `arm == "v050"`, read directly by the analysis-env script in Task 12. **Never overwrite `data/generated/regqa/placement.csv`:** it holds the `reregistered` arm, and production's `stageB_apply_all.py` and `build_bids_derivative.py` read it.

## Facts verified on 2026-12-04 (this plan depends on them)

- **The `deepmreye` pixi env is now deepMReye 0.5.0** (Python 3.11, TF 2.21, Keras 3.15, numpy 2.4); it was switched today at the PI's request, to use the newest release (uncommitted `pyproject.toml`/`pixi.lock`; CLAUDE.md documents it). The legacy 0.3 env is `deepmreye03` and is not installed. In 0.5.0 the generator yields `((X, y),)`, `train_model` ignores `workers`/`use_multiprocessing`, and `load_weights` has no `by_name`. A CPU check showed `datasets_1to6.h5` loads **strictly** into the 0.5.0 inference model (all 67 weight layers change from their random init), and a 2-step CPU fit of the trainer below on three real boxes ran end to end.
- `parse_and_align` drops every sample before TRIALID 1 (`src/hcpet/eyelink.py`), so the new cleaner reads the file itself with `read_asc(path, trialid=True)` and masks the whole recording first.
- A prototype of `clean_conservative_run` (the code in Phase 1 Tasks 2–7) on 100610 MOVIE1 removed 23.5 % of in-TR samples and kept 74.5 % of TRs (design record: 23.4 %, 75 %); on MOVIE2: 10.3 % and 89.8 %. Per-run wall time 12–60 s.
- A synthetic `.asc` parses through pymovements without warnings only if it carries the real HCP header lines (`** VERSION`, `** DATE`, `RECCFG`, `ELCLCFG`, `GAZE_COORDS`) and messages interleaved in time order (Phase 1 Task 7 fixture).
- An 11-ms Savitzky–Golay derivative attenuates a lone 1-sample spike to ≈ 45·A °/s and a 1-ms step to ≈ 136·A °/s: at 1000 °/s it flags teleports ≥ ~7.3° but not isolated single-sample spikes < ~22°. A 1-s TR median ignores single samples, so this is pinned in a test and raised as Phase 1's Q2.
- One deepMReye npz is ~91 MB per 921-TR run and takes ~5 s to build; a fold's training set (~630 runs) is ~57 GB. Disk free: 9.1 TB.
- **deepMReye 0.5.0 boxes:** `scripts/stageB_reextract_all.py --out data/generated/stageB_all_v050` is re-cutting all 725 runs; 502 were done when this plan was revised, with 0 failures. In the first 50 runs, the time-averaged box correlates 0.991 (median) with the 0.3 box, and 48/50 runs keep their placement verdict. Two runs go from placed to failing (102816 MOVIE1 AP and MOVIE3 PA), so the placed count will differ slightly from the 0.3 arm's 704.
- **"decay = 0.03" has no deepMReye counterpart.** Every release from 0.1.1 to 0.5.0 compiles a plain `Adam(lr)`, with no decay option. The only schedule deepMReye ships, `util.step_decay_schedule`, acts per *epoch*, so it does nothing in a 1-epoch fit. A constant 2e-6 is therefore the faithful reading.
- `regqa/boxes.parquet`, arm `reregistered` (deepMReye 0.3): 725 runs, 704 `placed=true`, 184 subjects. `run_table.csv`: 650 runs with an `.asc`; 69 failed to parse before (68 × 500 Hz HTARGET, 1 without TRIALID); 33 fail `clock_ok`. `stageB_mm_syn/cohort.csv`: 50 train subjects, 8 `heldout_good`. Production predictions: `stageB_mm_syn/pred/` (held-out + salvage, 48 runs) and `salvage_syn/pred/` (560 non-GOOD runs).

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `src/hcpet/gmeval.py` | Create | Test-run gate, fold assignment, per-run metrics, subject bootstrap, paired Wilcoxon |
| `src/hcpet/viz.py` | Modify | `plot_paired_scores` |
| `tests/test_gmeval.py` | Create | Gates, folds, metrics |
| `tests/test_viz.py` | Modify | `plot_paired_scores` |
| `tests/test_stageB_gm_train.py` | Create | Pins the paper's arm-A settings in the trainer |
| `scripts/build_group_median.py` | Create | Analysis env: folds, fold medians, labels, run lists |
| `scripts/stageB_gm_train.py` | Create | deepmreye env: build npz, fine-tune one arm × fold, predict its test runs |
| `scripts/stageB_gm_validate.py` | Create | Analysis env: scores, summary, release gate, `dash_gm.html`; `--paper-insample` |
| `scripts/stageB_gm_pipeline.sh` | Create | Orchestration: GPU pick, fingerprint done-markers, logs |
| `justfile`, `scripts/build_status_site.py` | Modify | `gm-median`, `gm-train`, `gm-validate`, `gm`; dashboard link |
| `docs/stageB_groupmedian.md`, `docs/decisions_to_review.md` | Modify | Phase-2 results; decision ★★16 |

Outputs (not committed): `data/generated/gm/` (runs, folds, medians, labels, run lists, fold support), `data/generated/stageB_gm/<arm>/fold<k>/` (weights, predictions, `TRAIN.done`), `results/dashboard/dash_gm.html`, `logs/stageB_gm_*.log`.

---

## Task 0: Pre-flight — Phase 1 signed off, 0.5.0 boxes scanned, env checked (no code)

**Files:** none. **Interfaces:** none.

- [ ] **Step 1: Phase 1 is signed off.** `docs/stageB_groupmedian.md` records the PI's sign-off of the gaze reference, and `data/generated/gm/reference/runs.tsv` and `gm/reference/median/` exist. If any `conservative:` key changed after the sign-off, rerun Phase 1 Tasks 12–13 first.
- [ ] **Step 1b: Wait for the 0.5.0 boxes, then scan them.** The re-extraction must have finished (`grep -c " -> ok" logs/reextract_v050.log` → 725, or 725 minus a reported failure list). Then run:

```bash
uv run python scripts/analysis_regqa.py
uv run python -c "
import polars as pl
b = pl.read_parquet('data/generated/regqa/boxes.parquet').filter(pl.col('arm') == 'v050')
print(b.height, int(b['placed'].sum()), b['subject'].n_unique())
"
```

Expected: `725 ≈704 184`. Record the placed count: it replaces "704" in Tasks 8 and 14. Stop and report if fewer than 690 are placed.
- [ ] **Step 2: Confirm the env** the trainer targets:

```bash
cd /net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking
export PATH="$HOME/.pixi/bin:$PATH"
pixi run -e deepmreye python -c "import deepmreye, keras; print(deepmreye.__version__, keras.__version__)"
```

Expected: `0.5.0 3.15.1` (or a later 3.x). If it prints `0.3`, stop: the trainer in Task 5 is written for 0.5.0. Also check PyPI for a newer `deepmreye` release: if there is one, ask the PI before going on, because the boxes would have to be re-cut too.

- [ ] **Step 3: Branch and baseline.** Work continues on `feat/group-median-training`, where Phase 1 was committed: `git status --short` should be empty, and `uv run pytest -q` should pass.

---

## Task 1: Scoring and fold assignment (`gmeval`, part 1)

**Files:**
- Create: `src/hcpet/gmeval.py`
- Test: `tests/test_gmeval.py` (create)

**Interfaces:**
- Consumes: numpy, `scipy.stats.wilcoxon`, `hcpet.conservative.pearson_finite` (Phase 1 Task 8; re-exported here)
- Produces: `assign_folds(subjects, strata, *, k=5, seed=0) -> dict[str, int]`; `centred_euclidean_error(pred[n,2], ref[n,2], mask, *, min_n) -> float`; `partial_r(pred, own, control, mask, *, min_n) -> float`; `score_run(pred, own, fold_median, cbar, mask, *, min_n) -> dict` with keys `r_own_x, r_own_y, r_own, euc_own, r_med, euc_med, r_cbar, ceiling_med_own, partial_r_own_given_med, n_scored`; `subject_bootstrap_ci(per_subject, *, n_boot=2000, seed=0, level=0.95) -> (lo, hi)`; `paired_wilcoxon(new, old) -> {"n", "median_diff", "p"}`

- [ ] **Step 1: Write the failing tests** — create `tests/test_gmeval.py`:

```python
"""Folds and scoring for group-median training (src/hcpet/gmeval.py). Synthetic only."""

import numpy as np
import pytest

from hcpet.gmeval import (
    assign_folds,
    centred_euclidean_error,
    paired_wilcoxon,
    partial_r,
    pearson_finite,
    score_run,
    subject_bootstrap_ci,
)


def test_assign_folds_is_deterministic_balanced_and_stratified():
    subjects = [f"s{i:03d}" for i in range(23)]
    strata = ["AP+PA" if i % 3 else "AP" for i in range(23)]
    a = assign_folds(subjects, strata, k=5, seed=0)
    b = assign_folds(list(reversed(subjects)), list(reversed(strata)), k=5, seed=0)
    assert a == b  # input order does not matter
    sizes = np.bincount(list(a.values()), minlength=5)
    assert sizes.max() - sizes.min() <= 1
    for st in set(strata):
        per = np.bincount(
            [a[s] for s, t in zip(subjects, strata, strict=True) if t == st], minlength=5
        )
        assert per.max() - per.min() <= 1
    assert assign_folds(subjects, strata, k=5, seed=1) != a


def test_assign_folds_rejects_duplicates():
    with pytest.raises(ValueError, match="unique"):
        assign_folds(["a", "a"], ["x", "x"])


def test_pearson_finite_requires_min_n_and_ignores_nan():
    a = np.arange(10, dtype=float)
    b = 2 * a + 1
    b[3] = np.nan
    m = np.ones(10, bool)
    assert pearson_finite(a, b, m, min_n=9) == pytest.approx(1.0)
    assert np.isnan(pearson_finite(a, b, m, min_n=10))


def test_centred_euclidean_error_ignores_constant_offsets():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(200, 2))
    pred = ref + np.array([3.0, -2.0])
    assert centred_euclidean_error(pred, ref, np.ones(200, bool), min_n=100) == pytest.approx(0.0)


def test_partial_r_is_zero_when_pred_only_tracks_the_median():
    rng = np.random.default_rng(1)
    med = rng.normal(size=500)
    own = med + rng.normal(size=500)
    pred_shared = med + 0.01 * rng.normal(size=500)
    pred_indiv = own + 0.01 * rng.normal(size=500)
    m = np.ones(500, bool)
    assert abs(partial_r(pred_shared, own, med, m, min_n=100)) < 0.15
    assert partial_r(pred_indiv, own, med, m, min_n=100) > 0.9


def test_score_run_reports_every_metric_and_respects_the_mask():
    rng = np.random.default_rng(2)
    own = rng.normal(size=(300, 2))
    mask = np.ones(300, bool)
    mask[:250] = False  # only 50 TRs left -> below min_n
    out = score_run(own, own, own, own, mask, min_n=100)
    assert set(out) == {
        "r_own_x",
        "r_own_y",
        "r_own",
        "euc_own",
        "r_med",
        "euc_med",
        "r_cbar",
        "ceiling_med_own",
        "partial_r_own_given_med",
        "n_scored",
    }
    assert np.isnan(out["r_own"])
    assert out["n_scored"] == 50
    full = score_run(own, own, own, own, np.ones(300, bool), min_n=100)
    assert full["r_own"] == pytest.approx(1.0)
    assert full["euc_own"] == pytest.approx(0.0)


def test_subject_bootstrap_ci_brackets_the_median():
    vals = {f"s{i}": float(v) for i, v in enumerate(np.linspace(0.2, 0.8, 30))}
    lo, hi = subject_bootstrap_ci(vals, n_boot=500, seed=0)
    assert lo < 0.5 < hi


def test_paired_wilcoxon_uses_only_shared_finite_subjects():
    new = {"a": 0.9, "b": 0.8, "c": 0.7, "d": float("nan"), "e": 0.6}
    old = {"a": 0.5, "b": 0.4, "c": 0.3, "d": 0.2, "f": 0.1}
    res = paired_wilcoxon(new, old)
    assert res["n"] == 3.0
    assert res["median_diff"] == pytest.approx(0.4)
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_gmeval.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'hcpet.gmeval'`.

- [ ] **Step 3: Implement** — create `src/hcpet/gmeval.py`:

```python
"""Leave-subjects-out folds and per-run scoring for group-median deepMReye training.

Pure functions only (docs/stageB_groupmedian.md §5). The fold assignment is frozen in
``data/generated/gm/folds.csv`` by ``scripts/build_group_median.py``; the scores are
computed by ``scripts/stageB_gm_validate.py``.
"""

import numpy as np
from jaxtyping import Bool, Float
from numpy import ndarray as Array
from scipy.stats import wilcoxon

from hcpet.conservative import pearson_finite  # Phase 1; re-exported for the scorers


def assign_folds(
    subjects: list[str], strata: list[str], *, k: int = 5, seed: int = 0
) -> dict[str, int]:
    """Deterministic stratified assignment of subjects to ``k`` folds.

    Within each stratum (sorted by name) the sorted subjects are shuffled with a seeded
    generator and dealt round-robin, continuing the deal across strata so fold sizes
    differ by at most one overall.
    """
    if len(subjects) != len(strata):
        raise ValueError("subjects and strata must have the same length")
    if len(set(subjects)) != len(subjects):
        raise ValueError("subjects must be unique")
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[str]] = {}
    for subj, st in zip(subjects, strata, strict=True):
        by_stratum.setdefault(st, []).append(subj)
    out: dict[str, int] = {}
    deal = 0
    for st in sorted(by_stratum):
        members = sorted(by_stratum[st])
        for subj in rng.permutation(members):
            out[str(subj)] = deal % k
            deal += 1
    return out


def _both_finite(a: Float[Array, " n"], b: Float[Array, " n"], mask: Bool[Array, " n"]):
    return mask & np.isfinite(a) & np.isfinite(b)


def centred_euclidean_error(
    pred: Float[Array, "n 2"], ref: Float[Array, "n 2"], mask: Bool[Array, " n"], *, min_n: int
) -> float:
    """Median over common TRs of ||(pred - med pred) - (ref - med ref)|| (dva)."""
    ok = mask & np.all(np.isfinite(pred), axis=1) & np.all(np.isfinite(ref), axis=1)
    if ok.sum() < min_n:
        return float("nan")
    p = pred[ok] - np.median(pred[ok], axis=0)
    r = ref[ok] - np.median(ref[ok], axis=0)
    return float(np.median(np.hypot(*(p - r).T)))


def partial_r(
    pred: Float[Array, " n"],
    own: Float[Array, " n"],
    control: Float[Array, " n"],
    mask: Bool[Array, " n"],
    *,
    min_n: int,
) -> float:
    """r(pred, own | control): correlate the residuals of both after regressing on control."""
    ok = mask & np.isfinite(pred) & np.isfinite(own) & np.isfinite(control)
    if ok.sum() < min_n:
        return float("nan")
    design = np.column_stack([np.ones(ok.sum()), control[ok]])

    def resid(v: np.ndarray) -> np.ndarray:
        beta, *_ = np.linalg.lstsq(design, v, rcond=None)
        return v - design @ beta

    return pearson_finite(resid(pred[ok]), resid(own[ok]), np.ones(ok.sum(), bool), min_n=min_n)


def score_run(
    pred: Float[Array, "n 2"],
    own: Float[Array, "n 2"],
    fold_median: Float[Array, "n 2"],
    cbar: Float[Array, "n 2"],
    mask: Bool[Array, " n"],
    *,
    min_n: int,
) -> dict[str, float]:
    """All §5.4 metrics for one run on ``mask`` TRs (each metric NaN below ``min_n``)."""

    def r2(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        rx = pearson_finite(a[:, 0], b[:, 0], mask, min_n=min_n)
        ry = pearson_finite(a[:, 1], b[:, 1], mask, min_n=min_n)
        return rx, ry, float(np.mean([rx, ry]))

    r_own_x, r_own_y, r_own = r2(pred, own)
    _, _, r_med = r2(pred, fold_median)
    _, _, r_cbar = r2(pred, cbar)
    _, _, ceiling = r2(fold_median, own)
    pr = [partial_r(pred[:, a], own[:, a], fold_median[:, a], mask, min_n=min_n) for a in (0, 1)]
    n_scored = int((mask & np.all(np.isfinite(pred), 1) & np.all(np.isfinite(own), 1)).sum())
    return {
        "r_own_x": r_own_x,
        "r_own_y": r_own_y,
        "r_own": r_own,
        "euc_own": centred_euclidean_error(pred, own, mask, min_n=min_n),
        "r_med": r_med,
        "euc_med": centred_euclidean_error(pred, fold_median, mask, min_n=min_n),
        "r_cbar": r_cbar,
        "ceiling_med_own": ceiling,
        "partial_r_own_given_med": float(np.mean(pr)),
        "n_scored": n_scored,
    }


def subject_bootstrap_ci(
    per_subject: dict[str, float], *, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile CI of the median across subjects, resampling subjects with replacement."""
    v = np.array([x for x in per_subject.values() if np.isfinite(x)], dtype=np.float64)
    if v.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.median(rng.choice(v, size=(n_boot, v.size), replace=True), axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def paired_wilcoxon(new: dict[str, float], old: dict[str, float]) -> dict[str, float]:
    """Paired Wilcoxon signed-rank over subjects present and finite in both."""
    keys = sorted(k for k in new.keys() & old.keys() if np.isfinite(new[k]) and np.isfinite(old[k]))
    if len(keys) < 2:
        return {"n": float(len(keys)), "median_diff": float("nan"), "p": float("nan")}
    a = np.array([new[k] for k in keys])
    b = np.array([old[k] for k in keys])
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"n": float(len(keys)), "median_diff": float(np.median(a - b)), "p": float(res.pvalue)}
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_gmeval.py -q && uv run ty check src`
Expected: `8 passed` (the `pearson_finite` test checks the re-export); ty clean.

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/gmeval.py tests/test_gmeval.py
git commit -m "feat(gmeval): stratified subject folds and per-run scoring vs own gaze"
```

---

## Task 2: Test-run gate and the fold table (`gmeval`, part 2)

**Files:**
- Modify: `src/hcpet/gmeval.py` (imports, constant, 2 functions)
- Test: `tests/test_gmeval.py` (imports, 2 tests)

**Interfaces:**
- Consumes: `ConservativeParams` (`test_min_content_frac`), `assign_folds`, Phase 1's `reference/runs.tsv` columns `truth`, `content_frac`
- Produces: `PROD_LEAKY_SUBJECTS = frozenset({"130518", "145834"})`; `classify_runs(runs, placement, *, params) -> pl.DataFrame` (adds `placed`, `test_run`; `truth`/`contributor` come from Phase 1); `fold_table(runs, all_subjects, prod_train, *, k=5, seed=0) -> pl.DataFrame` (`subject, fold, test_eligible, n_test_runs, stratum, in_prod_train`; `fold = -1` when not test-eligible)

- [ ] **Step 1: Write the failing tests.** Replace the import block of `tests/test_gmeval.py` with

```python
import numpy as np
import polars as pl
import pytest

from hcpet.config import ConservativeParams
from hcpet.gmeval import (
    assign_folds,
    centred_euclidean_error,
    classify_runs,
    fold_table,
    paired_wilcoxon,
    partial_r,
    pearson_finite,
    score_run,
    subject_bootstrap_ci,
)
```

and append:

```python
def _qa():
    """Phase-1 reference rows: b is not ground truth (failed a gate), c failed to parse."""
    return pl.DataFrame(
        {
            "subject": ["a", "a", "b", "c", "d"],
            "movie": ["MOVIE1", "MOVIE2", "MOVIE1", "MOVIE1", "MOVIE1"],
            "encoding": ["AP", "PA", "AP", "AP", "AP"],
            "truth": [True, True, False, False, True],
            "content_frac": [0.7, 0.4, 0.9, None, 0.6],
        }
    )


def test_classify_runs_applies_every_gate():
    placement = pl.DataFrame(
        {
            "subject": ["a", "a", "b", "d"],
            "movie": ["MOVIE1", "MOVIE2", "MOVIE1", "MOVIE1"],
            "placed": [True, True, True, False],
        }
    )
    out = classify_runs(_qa(), placement, params=ConservativeParams()).sort("subject", "movie")
    assert out["test_run"].to_list() == [True, False, False, False, False]
    assert out["placed"].to_list() == [True, True, True, False, False]


def test_fold_table_marks_ineligible_subjects_minus_one():
    placement = pl.DataFrame(
        {
            "subject": ["a", "a", "b", "d"],
            "movie": ["MOVIE1", "MOVIE2", "MOVIE1", "MOVIE1"],
            "placed": [True, True, True, False],
        }
    )
    runs = classify_runs(_qa(), placement, params=ConservativeParams())
    ft = fold_table(runs, {"a", "b", "d", "z"}, {"b"}, k=5, seed=0)
    assert ft["subject"].to_list() == ["a", "b", "c", "d", "z"]
    assert ft.filter(pl.col("subject") == "a")["test_eligible"].item() is True
    assert ft.filter(~pl.col("test_eligible"))["fold"].to_list() == [-1, -1, -1, -1]
    assert ft.filter(pl.col("subject") == "a")["stratum"].item() == "AP|1"
    assert ft.filter(pl.col("subject") == "b")["in_prod_train"].item() is True
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_gmeval.py -q`
Expected: collection error, `ImportError: cannot import name 'classify_runs' from 'hcpet.gmeval'`.

- [ ] **Step 3: Implement.** The import block of `src/hcpet/gmeval.py` becomes

```python
import numpy as np
import polars as pl
from jaxtyping import Bool, Float
from numpy import ndarray as Array
from scipy.stats import wilcoxon

from hcpet.config import ConservativeParams
```

then add, above `assign_folds`:

```python
#: Subjects whose salvage runs also contributed production training runs (stageB §7.4):
#: production is not out-of-sample for them, so they never enter the fair comparison.
PROD_LEAKY_SUBJECTS = frozenset({"130518", "145834"})


def classify_runs(
    runs: pl.DataFrame, placement: pl.DataFrame, *, params: ConservativeParams
) -> pl.DataFrame:
    """Add ``placed`` and ``test_run`` to the Phase-1 run table.

    ``runs`` needs ``subject, movie, truth, content_frac`` (data/generated/gm/reference/
    runs.tsv); ``placement`` needs ``subject, movie, placed``. A run is a *test run* if it is
    ground truth, has a placed eyeball box and kept at least ``test_min_content_frac`` of
    its movie-content TRs. Which runs feed the median (``contributor``) is Phase 1's call.
    """
    return (
        runs.join(
            placement.select("subject", "movie", pl.col("placed").cast(pl.Boolean)),
            on=["subject", "movie"],
            how="left",
        )
        .with_columns(pl.col("placed").fill_null(False))
        .with_columns(
            (
                pl.col("truth").fill_null(False)
                & pl.col("placed")
                & (pl.col("content_frac").fill_null(0.0) >= params.test_min_content_frac)
            ).alias("test_run")
        )
    )


def fold_table(
    runs: pl.DataFrame,
    all_subjects: set[str],
    prod_train: set[str],
    *,
    k: int = 5,
    seed: int = 0,
) -> pl.DataFrame:
    """One row per subject: ``fold`` (-1 if not test-eligible), eligibility and provenance.

    A subject is test-eligible if any of its runs is a ``test_run``; eligible subjects are
    stratified by the encodings and the number of their test runs.
    """
    tests = runs.filter(pl.col("test_run"))
    per = tests.group_by("subject").agg(
        pl.col("encoding").unique().sort().str.join("+").alias("encodings"),
        pl.len().alias("n_test_runs"),
    )
    strata = {
        s: f"{e}|{n}" for s, e, n in per.select("subject", "encodings", "n_test_runs").iter_rows()
    }
    folds = assign_folds(list(strata), list(strata.values()), k=k, seed=seed)
    subjects = sorted(all_subjects | set(runs["subject"]))
    n_test = dict(per.select("subject", "n_test_runs").iter_rows())
    return pl.DataFrame(
        {
            "subject": subjects,
            "fold": [folds.get(s, -1) for s in subjects],
            "test_eligible": [s in folds for s in subjects],
            "n_test_runs": [int(n_test.get(s, 0)) for s in subjects],
            "stratum": [strata.get(s, "") for s in subjects],
            "in_prod_train": [s in prod_train for s in subjects],
        },
        schema_overrides={"fold": pl.Int64, "n_test_runs": pl.Int64},
    )
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_gmeval.py -q && uv run ty check src`
Expected: `10 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/gmeval.py tests/test_gmeval.py
git commit -m "feat(gmeval): test-run gate and frozen leave-subjects-out fold table"
```

---

## Task 3: `plot_paired_scores`

**Files:**
- Modify: `src/hcpet/viz.py` (append 1 function), `tests/test_viz.py` (import + 1 test)

**Interfaces:**
- Produces: `plot_paired_scores(new: dict[str, float], old: dict[str, float], *, ax=None, label_new="new", label_old="production", title="") -> Axes`

- [ ] **Step 1: Write the failing test.** Add `plot_paired_scores` to the `hcpet.viz` import of `tests/test_viz.py` and append:

```python
def test_plot_paired_scores_uses_shared_subjects_only():
    ax = plot_paired_scores({"a": 0.8, "b": 0.6, "c": 0.5}, {"a": 0.7, "b": 0.65}, title="AP")
    assert ax.get_title() == "AP (n = 2)"
    assert ax.collections[0].get_offsets().shape == (2, 2)
    plt.close("all")
```

- [ ] **Step 2: Run it to see it fail:** `uv run pytest tests/test_viz.py -q` → `ImportError: cannot import name 'plot_paired_scores'`.
- [ ] **Step 3: Implement** — append to `src/hcpet/viz.py`:

```python
def plot_paired_scores(
    new: dict[str, float],
    old: dict[str, float],
    *,
    ax: plt.Axes | None = None,
    label_new: str = "new",
    label_old: str = "production",
    title: str = "",
) -> plt.Axes:
    """Per-subject scatter of two models' scores on shared subjects, with the identity line."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
    keys = sorted(set(new) & set(old))
    x = np.array([old[k] for k in keys])
    y = np.array([new[k] for k in keys])
    ax.plot([-1, 1], [-1, 1], color="0.6", lw=0.6)
    ax.scatter(x, y, s=14, color="C0")
    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(-0.2, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{label_old}: r vs own gaze")
    ax.set_ylabel(f"{label_new}: r vs own gaze")
    ax.set_title(f"{title} (n = {len(keys)})")
    return ax
```

- [ ] **Step 4: Run the tests:** `uv run pytest tests/test_viz.py -q && uv run ty check src` → `5 passed`.
- [ ] **Step 5: Commit**

```bash
git add src/hcpet/viz.py tests/test_viz.py
git commit -m "feat(viz): paired per-subject score plot"
```

---

## Task 4: `scripts/build_group_median.py`: folds, fold medians, labels, run lists (analysis env)

**Files:**
- Create: `scripts/build_group_median.py`

**Interfaces:**
- Consumes:
  - Phase 1 `gm/reference/runs.tsv` (`truth`, `contributor`, `content_frac`) and `gm/reference/median/<MOVIE>.npy`
  - Phase 1 `gm/conservative/<MOVIE>/<subject>.parquet`
  - `regqa/boxes.parquet` rows with `arm == "v050"` (`subject, movie, encoding, edge_frac, placed`; Task 0)
  - boxes `stageB_all_v050/mask_*.p`
  - `stageB_mm_syn/cohort.csv` (`role == "train"`)
  - `classify_runs`, `fold_table`, `group_median_path`, `center_run`, `replicate_label`
- Produces under `data/generated/gm/`:
  - `runs.tsv`
  - `folds.csv`
  - `median/fold{0,1,2,3,4,all}/<MOVIE>{,_n,_mad}.npy` (72 files)
  - `labels/fold{…}/<MOVIE>.npy` (24 files, `[n_TR, 10, 2]` float32)
  - `train_runs/fold{…}.csv` and `test_runs/fold{…}.csv`: columns `subject, movie, encoding, box, label`, absolute paths, `label` empty in the test lists
  - `fold_support.tsv`

- [ ] **Step 1: Create the script:**

```python
"""Phase 2: leave-subjects-out folds, fold medians, deepMReye labels, run lists (analysis env).

Starts from the Phase-1 gaze reference (scripts/build_gaze_reference.py): its runs.tsv
says which runs are ground truth (``truth``) and which feed the median (``contributor``).
Writes, under data/generated/gm/:

  runs.tsv                      reference runs + placed + test_run
  folds.csv                     per subject: fold (-1 = never tested), stratum, in_prod_train
  median/fold{0-4,all}/<MOVIE>.npy, _n.npy, _mad.npy   centred median path, support, MAD
  labels/fold{0-4,all}/<MOVIE>.npy                     [n_TR, 10, 2] float32 label
  train_runs/fold{0-4,all}.csv  placed runs whose subject is not held out in that fold
  test_runs/fold{0-4,all}.csv   the held-out subjects' placed runs ("all": every placed run)
  fold_support.tsv              per fold and movie: contributors, min support, labelled TRs

Fold k's median never sees a fold-k subject (any movie), and fold k's training runs never
include a fold-k subject's MRI. Subjects that are never tested train in every fold. The
fold-"all" median must equal the Phase-1 reference median (checked).

    uv run python scripts/build_group_median.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.config import load_conservative_config
from hcpet.conservative import center_run, group_median_path, replicate_label
from hcpet.gmeval import classify_runs, fold_table

GEN = Path("data/generated")
GM = GEN / "gm"
# deepMReye 0.5.0 boxes, the same release as the trainer. The placement gate is read from
# the QA scan directly; regqa/placement.csv is production's (arm reregistered): never write it.
BOX_ARM = "v050"
BOXES = GEN / "stageB_all_v050"
REGQA = GEN / "regqa" / "boxes.parquet"
COHORT = GEN / "stageB_mm_syn" / "cohort.csv"
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
FOLDS = ["0", "1", "2", "3", "4", "all"]
SUBJ = {"subject": pl.String}


def load_placement() -> pl.DataFrame:
    """The 0.5.0 arm's placement gate: one row per run (``subject, movie, encoding, placed``)."""
    table = (
        pl.read_parquet(REGQA)
        .filter(pl.col("arm") == BOX_ARM)
        .select("subject", "movie", "encoding", "edge_frac", "placed")
        .sort("subject", "movie")
    )
    if table.is_empty():
        raise SystemExit(f"no arm={BOX_ARM!r} rows in {REGQA}: run scripts/analysis_regqa.py")
    return table


def stack(gm: Path, movie: str, subjects: list[str]) -> np.ndarray:
    """``[n_sub, n_TR, 2]`` run-centred conservative paths (Phase 1)."""
    paths = [
        pl.read_parquet(gm / "conservative" / movie / f"{s}.parquet")
        .select("gaze_x_dva_c", "gaze_y_dva_c")
        .to_numpy()
        .astype(np.float64)
        for s in subjects
    ]
    return np.stack(paths) if paths else np.full((0, NTR[movie], 2), np.nan)


def run_list(
    placed: pl.DataFrame, subjects: set[str], *, keep: bool, label_dir: Path | None
) -> pl.DataFrame:
    """Placed runs whose subject is (keep=True) or is not (keep=False) in ``subjects``."""
    sel = pl.col("subject").is_in(sorted(subjects))
    rows = placed.filter(sel if keep else ~sel).sort("subject", "movie")
    boxes = [
        str((BOXES / f"mask_{s}_7T_tfMRI_{m}_{e}.p").resolve())
        for s, m, e in rows.select("subject", "movie", "encoding").iter_rows()
    ]
    if missing := [b for b in boxes if not Path(b).is_file()]:
        raise SystemExit(f"{len(missing)} placed boxes missing, e.g. {missing[0]}")
    labels = (
        [str((label_dir / f"{m}.npy").resolve()) for m in rows["movie"]]
        if label_dir is not None
        else [""] * rows.height
    )
    return rows.select("subject", "movie", "encoding").with_columns(
        pl.Series("box", boxes, dtype=pl.String), pl.Series("label", labels, dtype=pl.String)
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gm", type=Path, default=GM)
    args = ap.parse_args(argv)
    gm: Path = args.gm
    params = load_conservative_config()

    ref_runs = pl.read_csv(gm / "reference" / "runs.tsv", separator="\t", schema_overrides=SUBJ)
    placement = load_placement()
    runs = classify_runs(ref_runs, placement, params=params)
    runs.write_csv(gm / "runs.tsv", separator="\t")

    cohort = pl.read_csv(COHORT, schema_overrides=SUBJ)
    prod_train = set(cohort.filter(pl.col("role") == "train")["subject"])
    folds = fold_table(runs, set(placement["subject"]), prod_train, k=5, seed=0)
    folds.write_csv(gm / "folds.csv")
    held = {f: set(folds.filter(pl.col("fold") == int(f))["subject"]) for f in FOLDS[:5]}
    held["all"] = set()
    placed = placement.filter(pl.col("placed"))

    support = []
    for f in FOLDS:
        mdir, ldir = gm / "median" / f"fold{f}", gm / "labels" / f"fold{f}"
        mdir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        for mv in NTR:
            contrib = sorted(
                runs.filter(
                    (pl.col("movie") == mv)
                    & pl.col("contributor")
                    & ~pl.col("subject").is_in(sorted(held[f]))
                )["subject"]
            )
            med = group_median_path(stack(gm, mv, contrib), min_contrib=params.min_contrib)
            centred, _ = center_run(med.median)
            ref_med = gm / "reference" / "median" / f"{mv}.npy"
            if (
                f == "all"
                and ref_med.is_file()
                and not np.allclose(centred, np.load(ref_med), equal_nan=True)
            ):
                raise SystemExit(f"fold-all median of {mv} differs from the Phase-1 reference")
            np.save(mdir / f"{mv}.npy", centred)
            np.save(mdir / f"{mv}_n.npy", med.n_contrib)
            np.save(mdir / f"{mv}_mad.npy", med.mad)
            np.save(ldir / f"{mv}.npy", replicate_label(centred))
            frac = float(np.all(np.isfinite(centred), axis=1).mean())
            support.append(
                {
                    "fold": f,
                    "movie": mv,
                    "n_contrib_runs": len(contrib),
                    "n_per_tr_min": int(med.n_contrib.min()),
                    "frac_tr_label": frac,
                }
            )
            if frac < 0.9:
                print(f"LOW SUPPORT fold {f} {mv}: {frac:.0%} of TRs labelled", flush=True)

        train = run_list(placed, held[f], keep=False, label_dir=ldir)
        test = run_list(placed, held[f] if f != "all" else set(), keep=f != "all", label_dir=None)
        (gm / "train_runs").mkdir(exist_ok=True)
        (gm / "test_runs").mkdir(exist_ok=True)
        train.write_csv(gm / "train_runs" / f"fold{f}.csv")
        test.write_csv(gm / "test_runs" / f"fold{f}.csv")
        print(
            f"fold {f}: held-out subjects {len(held[f])}, train runs {train.height}, "
            f"test runs {test.height}",
            flush=True,
        )

    sup = pl.DataFrame(support)
    sup.write_csv(gm / "fold_support.tsv", separator="\t")
    print(sup)
    elig = folds.filter(pl.col("test_eligible"))
    print(
        f"test-eligible subjects: {elig.height}; "
        f"per fold {elig['fold'].value_counts().sort('fold').rows()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Lint, and smoke-test the logic on synthetic inputs.** Real inputs arrive in Task 8. The fake writes Phase-1-shaped files and no reference median, so the equality check is skipped.

```bash
uv run ruff check --fix scripts/build_group_median.py && uv run ruff format scripts/build_group_median.py
uv run python - <<'EOF'
import numpy as np, polars as pl
from pathlib import Path
G = Path("/tmp/gm_fake"); rng = np.random.default_rng(0)
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
subs = sorted(set(pl.read_parquet("data/generated/regqa/boxes.parquet").filter(pl.col("arm") == "v050")["subject"]))[:45]
rows = []
for mv, n in NTR.items():
    common = np.cumsum(rng.normal(scale=0.3, size=(n, 2)), axis=0)
    (G / "conservative" / mv).mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(subs):
        p = common + rng.normal(size=(n, 2)); bad = rng.random(n) < (0.2 if i % 5 else 0.8); p[bad] = np.nan
        pl.DataFrame({"tr": np.arange(n), "gaze_x_dva_c": p[:, 0], "gaze_y_dva_c": p[:, 1]},
                     schema_overrides={"tr": pl.Int32}).write_parquet(G / "conservative" / mv / f"{s}.parquet")
        rows.append({"subject": s, "movie": mv, "encoding": ENC[mv], "truth": True,
                     "contributor": bool((~bad).mean() >= 0.25), "content_frac": float((~bad).mean())})
(G / "reference").mkdir(parents=True, exist_ok=True)
pl.DataFrame(rows).write_csv(G / "reference" / "runs.tsv", separator="\t")
EOF
uv run python scripts/build_group_median.py --gm /tmp/gm_fake
```

Expected (≈ 10 s):
- six `fold …` lines, including `fold all: held-out subjects 0, train runs N, test runs N` (N = the v050 placed count from Task 0);
- a 24-row support table;
- `test-eligible subjects: 36`, split 8/7/7/7/7.

Then `rm -r /tmp/gm_fake`.

- [ ] **Step 3: Commit**

```bash
git add scripts/build_group_median.py
git commit -m "feat(scripts): leave-subjects-out fold medians, labels and run lists from the gaze reference"
```

---
## Task 5: `scripts/stageB_gm_train.py` (deepmreye env, deepMReye 0.5.0)

**Files:**
- Create: `scripts/stageB_gm_train.py`
- Test: `tests/test_stageB_gm_train.py` (create; runs in the analysis env because the script imports TensorFlow only inside `main`)

**Interfaces:**
- Consumes: `gm/train_runs/fold<k>.csv`, `gm/test_runs/fold<k>.csv`, `gm/labels/fold<k>/<MOVIE>.npy`, `data/generated/stageB_all_v050/mask_*.p` (box paths come in the run lists), `data/generated/deepmreye_weights/datasets_1to6.h5`; deepMReye 0.5.0 `preprocess.normalize_img`, `preprocess.save_data(..., center_labels=False)`, `util.data_generator.data_generator(file_list, 8, training=True, mixed_batches=True, augment_list=…)` (yields `((X, y),)`), `util.data_generator.get_all_subject_data`, `architecture.create_standard_model(input_shape, opts)`, `util.model_opts.get_opts()`, `util.util.step_decay_schedule`, `keras.utils.set_random_seed`
- Produces: `ARMS`, `BATCH`, `load_runs(path) -> list[dict]`, `build_one`, `build`, `snapshot`, `unchanged_layers`, `logged`, `main(argv)`; outputs `data/generated/stageB_gm/<arm>[_<tag>]/fold<k>/{model_inference.weights.h5, pred/pred_<subj>_<MOVIE>.npy (n_TR, 2), pred/euc_<subj>_<MOVIE>.npy (n_TR,), batches.log}`

Design notes (§4): no holdout split (all listed runs train), no validation data, no callbacks in arm A (constant lr: no deepMReye release has a decay option, and its per-epoch schedule is a no-op at 1 epoch, so this is the paper's setting), strict weight loading with a check that every weight layer changed, npz built in a process pool **before** TensorFlow is imported (forking after TF starts its threads can deadlock), labels pre-centred so `center_labels=False`.

- [ ] **Step 1: Write the failing tests** — create `tests/test_stageB_gm_train.py`:

```python
"""Pure parts of scripts/stageB_gm_train.py (the deepmreye-env trainer).

The script imports TensorFlow/deepMReye only inside main(), so its module level loads in
the analysis env and the paper's settings can be pinned here.
"""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "stageB_gm_train", Path(__file__).resolve().parents[1] / "scripts" / "stageB_gm_train.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
train = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train)


def test_arm_a_is_the_nau_2025_recipe():
    a = train.ARMS["A"]
    assert (a["epochs"], a["steps"], a["lr"], a["dropout_rate"]) == (1, 5000, 2e-6, 0.0)
    assert a["augment"] == [[5, 5, 5], 5, 0.2]  # rotation must be a length-3 sequence
    assert a["decay"] is False
    assert train.BATCH == 8


def test_pretrained_arm_never_fits():
    assert train.ARMS["pretrained"]["steps"] == 0


def test_load_runs_rejects_missing_columns(tmp_path):
    p = tmp_path / "runs.csv"
    p.write_text("subject,movie,encoding,box\n100610,MOVIE1,AP,/x.p\n")
    with pytest.raises(SystemExit, match="missing columns"):
        train.load_runs(p)
    p.write_text("subject,movie,encoding,box,label\n")
    with pytest.raises(SystemExit, match="no runs"):
        train.load_runs(p)
    p.write_text("subject,movie,encoding,box,label\n100610,MOVIE1,AP,/x.p,/y.npy\n")
    assert train.load_runs(p)[0]["label"] == "/y.npy"
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_stageB_gm_train.py -q`
Expected: collection error, `FileNotFoundError: … scripts/stageB_gm_train.py`.

- [ ] **Step 3: Create the trainer:**

```python
"""Group-median deepMReye fine-tune for one fold, then predict its test runs (deepmreye env).

Runs in the pixi ``deepmreye`` env (deepMReye 0.5.0, Keras 3) and never imports hcpet:
everything it reads was written as csv/npy by scripts/build_group_median.py.

    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm A --fold 0
    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm A --fold all --steps 200 --tag smoke

Arms (docs/stageB_groupmedian.md §4):
  A           Nau et al. 2025: 1 x 5000 steps, lr 2e-6 constant, no dropout, no noise,
              augmentation rotation 5 deg / shift 5 vox / zoom 0.2, batch 8, mixed batches
  B           production schedule: 10 x 1500 steps, lr 2e-5 poly decay, dropout 0.1, same
              augmentation (run only if A loses to production on the fair set)
  pretrained  no fine-tuning: datasets_1to6.h5 as is (prediction-only baseline)

Writes data/generated/stageB_gm/<arm>[_<tag>]/fold<k>/: model_inference.weights.h5,
pred/pred_<subj>_<MOVIE>.npy (n_TR, 2 dva), pred/euc_<subj>_<MOVIE>.npy (n_TR,), batches.log.
dataset_train/ and dataset_eval/ (~91 MB per run) are deleted at the end unless
--keep-dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

GM = Path("data/generated/gm")
OUT_ROOT = Path("data/generated/stageB_gm")
WEIGHTS = Path("data/generated/deepmreye_weights/datasets_1to6.h5")
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
SEED = 0
BATCH = 8
ARMS: dict[str, dict] = {
    "A": {
        "epochs": 1,
        "steps": 5000,
        "lr": 2e-6,
        "dropout_rate": 0.0,
        "decay": False,
        "augment": [[5, 5, 5], 5, 0.2],
    },
    "B": {
        "epochs": 10,
        "steps": 1500,
        "lr": 2e-5,
        "dropout_rate": 0.1,
        "decay": True,
        "augment": [[5, 5, 5], 5, 0.2],
    },
    "pretrained": {
        "epochs": 0,
        "steps": 0,
        "lr": 2e-6,
        "dropout_rate": 0.0,
        "decay": False,
        "augment": [0, 0, 0],
    },
}
RUN_COLUMNS = {"subject", "movie", "encoding", "box", "label"}


def load_runs(path: Path) -> list[dict[str, str]]:
    """Rows of a train_runs/test_runs csv; refuses an empty file or missing columns."""
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no runs")
    missing = RUN_COLUMNS - set(rows[0])
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)}")
    return rows


def build_one(row: dict[str, str], dsdir: str, dummy_label: bool) -> str | None:
    """Write one deepMReye npz (normalized box + label); returns the run id or None."""
    from deepmreye import preprocess

    rid = f"{row['subject']}_{row['movie']}"
    dst = Path(dsdir) / f"{rid}.npz"
    if dst.is_file():
        return rid
    with Path(row["box"]).open("rb") as fh:
        box = pickle.load(fh)
    nz = float((box != 0).mean())
    if nz < 0.05 or float(np.nanstd(box)) == 0.0:
        print(f"  QC-REJECT {rid}: degenerate box (nonzero_frac={nz:.3f})", flush=True)
        return None
    if dummy_label:
        label = np.full((box.shape[-1], 10, 2), np.nan, dtype=np.float32)
    else:
        label = np.load(row["label"])
    nt = min(box.shape[-1], label.shape[0], NTR[row["movie"]])
    img = preprocess.normalize_img(box[..., :nt])
    tmp = f"_tmp_{rid}"  # atomic: a killed worker never leaves a half-written <rid>.npz
    ids = np.array([[rid] * nt])
    # Labels are already centred on the movie's median path (build_group_median.py), so
    # every run of a movie keeps the identical label: center_labels=False.
    preprocess.save_data(tmp, [img], [label[:nt]], [ids], dsdir, center_labels=False)
    (Path(dsdir) / f"{tmp}.npz").rename(dst)
    return rid


def build(rows: list[dict[str, str]], dsdir: Path, *, dummy_label: bool, jobs: int) -> list[Path]:
    """Build every run's npz in parallel (resumable); returns the files that passed QC."""
    dsdir.mkdir(parents=True, exist_ok=True)
    for stale in dsdir.glob("_tmp_*.npz"):
        stale.unlink()
    n = len(rows)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        rids = list(ex.map(build_one, rows, [str(dsdir)] * n, [dummy_label] * n))
    return [dsdir / f"{r}.npz" for r in rids if r is not None]


def snapshot(model) -> dict[str, list[np.ndarray]]:
    """Copy of every weight-bearing layer's weights, keyed by layer name."""
    return {
        layer.name: [w.copy() for w in layer.get_weights()]
        for layer in model.layers
        if layer.get_weights()
    }


def unchanged_layers(model, before: dict[str, list[np.ndarray]]) -> list[str]:
    """Layers whose weights are bit-identical to ``before`` (i.e. never loaded)."""
    return [
        name
        for name, ws in before.items()
        if all(
            np.array_equal(a, b)
            for a, b in zip(ws, model.get_layer(name).get_weights(), strict=True)
        )
    ]


def logged(gen: Iterator, log_path: Path, every: int = 500) -> Iterator:
    """Pass batches through, logging a hash of X for the first 3 and every ``every``-th."""
    with log_path.open("w") as log:
        for i, batch in enumerate(gen):
            if i < 3 or i % every == 0:
                ((x, y),) = batch
                digest = hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]
                log.write(f"{i}\t{digest}\tnan_labels={int(np.isnan(y).sum())}\n")
                log.flush()
            yield batch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--fold", required=True, help="0..4 or all")
    ap.add_argument("--steps", type=int, default=None, help="override steps/epoch (smoke)")
    ap.add_argument("--tag", default="", help="output-dir suffix, e.g. smoke")
    ap.add_argument("--jobs", type=int, default=16, help="parallel npz builders")
    ap.add_argument("--keep-dataset", action="store_true")
    ap.add_argument("--gm-dir", type=Path, default=GM)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args(argv)
    arm = dict(ARMS[args.arm])
    if args.steps is not None:
        arm["steps"] = args.steps
    name = args.arm + (f"_{args.tag}" if args.tag else "")
    out = args.out_root / name / f"fold{args.fold}"
    out.mkdir(parents=True, exist_ok=True)

    # Build every npz BEFORE TensorFlow is imported: forking worker processes after TF has
    # started its thread pools can deadlock.
    test_rows = load_runs(args.gm_dir / "test_runs" / f"fold{args.fold}.csv")
    eval_files = build(test_rows, out / "dataset_eval", dummy_label=True, jobs=args.jobs)
    train_files: list[Path] = []
    if arm["steps"] > 0:
        train_rows = load_runs(args.gm_dir / "train_runs" / f"fold{args.fold}.csv")
        train_files = build(train_rows, out / "dataset_train", dummy_label=False, jobs=args.jobs)
        print(f"training runs: {len(train_files)} of {len(train_rows)}", flush=True)

    import keras
    from deepmreye import architecture
    from deepmreye.util import data_generator, model_opts, util

    keras.utils.set_random_seed(SEED)  # python, numpy (global: the generators use it), backend
    print(f"arm={args.arm} fold={args.fold} {arm} seed={SEED} -> {out}", flush=True)
    x0, _ = data_generator.get_all_subject_data(str(eval_files[0]))
    input_shape = x0.shape[1:]

    opts = model_opts.get_opts()
    opts.update(
        lr=arm["lr"],
        dropout_rate=arm["dropout_rate"],
        gaussian_noise=0,
        inner_timesteps=10,  # the pretrained heads are sized for 10 sub-TR slots
        epochs=max(arm["epochs"], 1),
        steps_per_epoch=max(arm["steps"], 1),
    )
    model, model_inference = architecture.create_standard_model(input_shape, opts)
    before = snapshot(model_inference)
    model_inference.load_weights(str(WEIGHTS))  # strict: Keras 3 has no by_name/skip
    if stale := unchanged_layers(model_inference, before):
        raise SystemExit(f"pretrained weights did not load into {stale}")
    print(f"loaded {WEIGHTS.name} into all {len(before)} weight layers", flush=True)

    if arm["steps"] > 0:
        loaded = snapshot(model_inference)
        gen = data_generator.data_generator(
            [str(p) for p in train_files],
            BATCH,
            training=True,
            mixed_batches=True,
            augment_list=arm["augment"],
        )
        callbacks = []
        if arm["decay"]:
            callbacks.append(
                util.step_decay_schedule(
                    initial_lr=arm["lr"], decay_factor=0.9, num_epochs=arm["epochs"]
                )
            )
        t0 = time.time()
        model.fit(
            logged(gen, out / "batches.log"),
            steps_per_epoch=arm["steps"],
            epochs=arm["epochs"],
            callbacks=callbacks,
            verbose=2,
        )
        dt = time.time() - t0
        print(f"fit: {dt:.0f} s, {dt / (arm['steps'] * arm['epochs']):.3f} s/step", flush=True)
        if frozen := unchanged_layers(model_inference, loaded):
            print(f"WARNING: fine-tuning left {len(frozen)} layers unchanged: {frozen}", flush=True)
    model_inference.save_weights(str(out / "model_inference.weights.h5"))

    pred_dir = out / "pred"
    pred_dir.mkdir(exist_ok=True)
    for f in eval_files:
        x, _ = data_generator.get_all_subject_data(str(f))
        pred, euc = model_inference.predict(x, batch_size=16, verbose=0)
        np.save(pred_dir / f"pred_{f.stem}.npy", np.nanmedian(pred, axis=1))  # (n_TR, 2)
        np.save(pred_dir / f"euc_{f.stem}.npy", np.nanmedian(euc, axis=1))  # (n_TR,)
    print(f"predicted {len(eval_files)} runs -> {pred_dir}", flush=True)
    if not args.keep_dataset:
        for d in ("dataset_train", "dataset_eval"):
            shutil.rmtree(out / d, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run the tests and lint**

Run: `uv run pytest tests/test_stageB_gm_train.py -q && uv run ruff check --fix scripts/stageB_gm_train.py && uv run ruff format scripts/stageB_gm_train.py`
Expected: `3 passed`.

- [ ] **Step 5: CPU micro-smoke in the deepmreye env** (2 steps, 3 runs, scratch dirs; ~2 min, no GPU):

```bash
export PATH="$HOME/.pixi/bin:$PATH"; S=/tmp/gm_trainsmoke; mkdir -p $S/gm/train_runs $S/gm/test_runs $S/gm/labels
uv run python - <<'EOF'
import csv, numpy as np
S = "/tmp/gm_trainsmoke"; lab = np.repeat(np.random.default_rng(0).normal(size=(921, 1, 2)), 10, axis=1).astype(np.float32); lab[:50] = np.nan
np.save(f"{S}/gm/labels/MOVIE1.npy", lab)
box = lambda s: f"{__import__('os').getcwd()}/data/generated/stageB_all_v050/mask_{s}_7T_tfMRI_MOVIE1_AP.p"
for split, subs in (("train_runs", ["100610", "102311"]), ("test_runs", ["102816"])):
    with open(f"{S}/gm/{split}/foldall.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["subject", "movie", "encoding", "box", "label"])
        for s in subs: w.writerow([s, "MOVIE1", "AP", box(s), f"{S}/gm/labels/MOVIE1.npy" if split == "train_runs" else ""])
EOF
CUDA_VISIBLE_DEVICES="" pixi run -e deepmreye python scripts/stageB_gm_train.py \
  --arm A --fold all --steps 2 --tag smoke --jobs 2 --gm-dir $S/gm --out-root $S/out
```

Expected: `training runs: 2 of 2`, `loaded datasets_1to6.h5 into all 67 weight layers`, `2/2 … loss: <finite>`, `predicted 1 runs`, and `$S/out/A_smoke/foldall/batches.log` with 3 distinct hashes. Then `rm -r /tmp/gm_trainsmoke`.

- [ ] **Step 6: Commit**

```bash
git add scripts/stageB_gm_train.py tests/test_stageB_gm_train.py
git commit -m "feat(stage-b): group-median fine-tune trainer for deepMReye 0.5.0 (arms A/B/pretrained)"
```

---

## Task 6: `scripts/stageB_gm_validate.py` (analysis env)

**Files:**
- Create: `scripts/stageB_gm_validate.py`

**Interfaces:**
- Consumes: `gm/runs.tsv`, `gm/folds.csv`, `gm/median/fold<k>/<MOVIE>.npy`, `gm/conservative/<MOVIE>/<subj>.parquet`, `cbar/<MOVIE>.parquet`, `stageB_gm/<arm>/fold<k>/pred/pred_*.npy`, production `stageB_mm_syn/pred/` then `salvage_syn/pred/`; `score_run`, `subject_bootstrap_ci`, `paired_wilcoxon`, `PROD_LEAKY_SUBJECTS`, `plot_paired_scores` (Task 3). The median paths, removal reasons and run checks are on Phase 1's `dash_gm_gaze.html`, so this dashboard links there instead of repeating them
- Produces: `data/generated/stageB_gm/validation_gm.csv` (per run × model × scope), `gm_paper_insample.tsv` (with `--paper-insample`: the paper's in-sample metric for the release fit), `gm_summary.tsv` (per model × scope × encoding × fair: subject-level medians + bootstrap CI), `gm_gate.tsv` (per arm × encoding on the fair set, content TRs: `n, median_diff, p, median_new, median_prod, pass`), `results/dashboard/dash_gm.html`

- [ ] **Step 1: Create the script:**

```python
"""Score group-median deepMReye models against each test subject's OWN gaze (analysis env).

For fold k = 0..4, every test run (runs.tsv ``test_run``) of a fold-k subject is scored:
prediction (stageB_gm/<arm>/fold<k>/pred) vs (i) the subject's own conservative path
(primary), (ii) the fold's out-of-sample median, (iii) the offline C̄ — on content TRs
(primary) and all TRs. Production (stageB_mm_syn/pred, else salvage_syn/pred) is scored
on the same runs. ``fair`` marks subjects production never trained on.

    uv run python scripts/stageB_gm_validate.py --arm A --arm pretrained

Writes data/generated/stageB_gm/validation_gm.csv, gm_summary.tsv, gm_gate.tsv and
results/dashboard/dash_gm.html. With --paper-insample it instead scores the fold-all
release fit against the fold-all median, in sample, as Nau et al. 2025 did
(gm_paper_insample.tsv).
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import segments
from hcpet.config import load_conservative_config
from hcpet.gmeval import (
    PROD_LEAKY_SUBJECTS,
    centred_euclidean_error,
    paired_wilcoxon,
    pearson_finite,
    score_run,
    subject_bootstrap_ci,
)
from hcpet.viz import plot_paired_scores

plt.switch_backend("Agg")

GEN = Path("data/generated")
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
PROD_DIRS = [GEN / "stageB_mm_syn" / "pred", GEN / "salvage_syn" / "pred"]
SUBJ = {"subject": pl.String}


def load_pred(path: Path, n: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    p = np.load(path)
    out = np.full((n, 2), np.nan)
    k = min(n, p.shape[0])
    out[:k] = p[:k]
    return out


def prod_pred(subject: str, movie: str) -> np.ndarray | None:
    for d in PROD_DIRS:
        p = load_pred(d / f"pred_{subject}_{movie}.npy", NTR[movie])
        if p is not None:
            return p
    return None


def paper_insample(
    arms: list[str], gm: Path, root: Path, content: dict[str, np.ndarray], min_n: int
) -> int:
    """Nau et al. 2025's metric: each run's decoded path vs the fold-all median, IN SAMPLE.

    Only for setting our numbers next to the paper's; the CV scores are the result.
    """
    rows = []
    for arm in arms:
        for f in sorted((root / arm / "foldall" / "pred").glob("pred_*.npy")):
            subj, mv = f.stem.removeprefix("pred_").rsplit("_", 1)
            pred = load_pred(f, NTR[mv])
            med = np.load(gm / "median" / "foldall" / f"{mv}.npy")
            m = content[mv]
            rx = pearson_finite(pred[:, 0], med[:, 0], m, min_n=min_n)
            ry = pearson_finite(pred[:, 1], med[:, 1], m, min_n=min_n)
            rows.append(
                {
                    "arm": arm,
                    "subject": subj,
                    "encoding": ENC[mv],
                    "r": float(np.mean([rx, ry])),
                    "euc": centred_euclidean_error(pred, med, m, min_n=min_n),
                }
            )
    if not rows:
        raise SystemExit("no fold-all predictions: run the release fit (Task 14) first")
    per = pl.DataFrame(rows).group_by("arm", "encoding", "subject").agg(pl.col("r", "euc").mean())
    out = (
        per.group_by("arm", "encoding")
        .agg(
            pl.len().alias("n_subjects"),
            pl.col("r").median().alias("median_r"),
            pl.col("euc").median().alias("median_euc"),
        )
        .sort("arm", "encoding")
    )
    out.write_csv(root / "gm_paper_insample.tsv", separator="\t")
    print("IN SAMPLE — decoded vs fold-all group median (Nau et al. 2025's metric):")
    print(out)
    return 0


def fig_html(fig: plt.Figure) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img style="max-width:100%" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"/>'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", required=True, help="arm dir under stageB_gm")
    ap.add_argument("--gm", type=Path, default=GEN / "gm")
    ap.add_argument("--root", type=Path, default=GEN / "stageB_gm")
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm.html"))
    ap.add_argument(
        "--paper-insample",
        action="store_true",
        help="only score the fold-all release fit vs the fold-all median (in sample)",
    )
    args = ap.parse_args(argv)
    params = load_conservative_config()
    gm, root = args.gm, args.root

    runs = pl.read_csv(gm / "runs.tsv", separator="\t", schema_overrides=SUBJ)
    folds = pl.read_csv(gm / "folds.csv", schema_overrides=SUBJ)
    fold_of = dict(folds.select("subject", "fold").iter_rows())
    prod_train = set(folds.filter(pl.col("in_prod_train"))["subject"])
    content = {
        m: segments.content_tr_mask(segments.build_segment_table(m, n)).to_numpy()
        for m, n in NTR.items()
    }
    if args.paper_insample:
        return paper_insample(args.arm, gm, root, content, params.min_scored_trs)
    cbar = {
        m: pl.read_parquet(GEN / "cbar" / f"{m}.parquet")
        .select("gaze_x_dva", "gaze_y_dva")
        .to_numpy()
        for m in NTR
    }

    rows = []
    tests = runs.filter(pl.col("test_run")).select("subject", "movie", "encoding").iter_rows()
    for subj, mv, enc in tests:
        k = fold_of[subj]
        own = (
            pl.read_parquet(gm / "conservative" / mv / f"{subj}.parquet")
            .select("gaze_x_dva_c", "gaze_y_dva_c")
            .to_numpy()
            .astype(np.float64)
        )
        med = np.load(gm / "median" / f"fold{k}" / f"{mv}.npy")
        models = {
            a: load_pred(root / a / f"fold{k}" / "pred" / f"pred_{subj}_{mv}.npy", NTR[mv])
            for a in args.arm
        }
        models["production"] = prod_pred(subj, mv)
        for model, pred in models.items():
            if pred is None:
                continue
            for scope, mask in (("content", content[mv]), ("all", np.ones(NTR[mv], bool))):
                rows.append(
                    {
                        "subject": subj,
                        "movie": mv,
                        "encoding": enc,
                        "fold": k,
                        "model": model,
                        "scope": scope,
                        "in_prod_train": subj in prod_train,
                        "fair": subj not in prod_train and subj not in PROD_LEAKY_SUBJECTS,
                        **score_run(pred, own, med, cbar[mv], mask, min_n=params.min_scored_trs),
                    }
                )
    val = pl.DataFrame(rows)
    root.mkdir(parents=True, exist_ok=True)
    val.write_csv(root / "validation_gm.csv")

    # subject-level summary (runs averaged within subject first)
    subj_level = val.group_by("model", "scope", "encoding", "fair", "subject").agg(
        pl.col(
            "r_own", "euc_own", "r_med", "r_cbar", "partial_r_own_given_med", "ceiling_med_own"
        ).mean()
    )
    summ = []
    for (model, scope, enc, fair), g in subj_level.group_by(
        "model", "scope", "encoding", "fair", maintain_order=True
    ):
        per = dict(g.select("subject", "r_own").iter_rows())
        lo, hi = subject_bootstrap_ci(per)
        summ.append(
            {
                "model": model,
                "scope": scope,
                "encoding": enc,
                "fair": fair,
                "n_subjects": g.height,
                "median_r_own": float(g["r_own"].median()),
                "ci_lo": lo,
                "ci_hi": hi,
                "median_euc_own": float(g["euc_own"].median()),
                "median_r_med": float(g["r_med"].median()),
                "median_r_cbar": float(g["r_cbar"].median()),
                "median_partial_r": float(g["partial_r_own_given_med"].median()),
                "median_ceiling": float(g["ceiling_med_own"].median()),
            }
        )
    summary = pl.DataFrame(summ).sort("scope", "encoding", "fair", "model")
    summary.write_csv(root / "gm_summary.tsv", separator="\t")

    gate = []
    fair = subj_level.filter(pl.col("fair") & (pl.col("scope") == "content"))
    for arm in args.arm:
        for enc in ("AP", "PA"):
            sel = fair.filter(pl.col("encoding") == enc)
            new = dict(sel.filter(pl.col("model") == arm).select("subject", "r_own").iter_rows())
            old = dict(
                sel.filter(pl.col("model") == "production").select("subject", "r_own").iter_rows()
            )
            w = paired_wilcoxon(new, old)
            keys = sorted(set(new) & set(old))
            med_new = float(np.median([new[s] for s in keys])) if keys else float("nan")
            med_old = float(np.median([old[s] for s in keys])) if keys else float("nan")
            gate.append(
                {
                    "arm": arm,
                    "encoding": enc,
                    **w,
                    "median_new": med_new,
                    "median_prod": med_old,
                    "pass": bool(keys) and med_new >= med_old,
                }
            )
    gate_df = pl.DataFrame(gate)
    gate_df.write_csv(root / "gm_gate.tsv", separator="\t")
    print(summary.filter(pl.col("scope") == "content"))
    print(gate_df)

    # dashboard: paired fair-set scores and tables (gaze checks live on dash_gm_gaze.html)
    parts = [
        "<html><head><meta charset='utf-8'><title>Group-median deepMReye</title></head><body>",
        "<h1>Group-median deepMReye training (Phase 2)</h1>",
        "<p>The gaze reference, its cleaning and its checks: "
        "<a href='dash_gm_gaze.html'>dash_gm_gaze.html</a> (Phase 1).</p>",
    ]
    parts.append("<h2>Fair set: new vs production, r vs own gaze (content TRs)</h2>")
    for arm in args.arm:
        fig, axs = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
        for ax, enc in zip(axs, ("AP", "PA"), strict=True):
            sel = fair.filter(pl.col("encoding") == enc)
            new = dict(sel.filter(pl.col("model") == arm).select("subject", "r_own").iter_rows())
            old = dict(
                sel.filter(pl.col("model") == "production").select("subject", "r_own").iter_rows()
            )
            plot_paired_scores(new, old, ax=ax, label_new=arm, label_old="production", title=enc)
        parts.append(fig_html(fig))
    parts += [
        "<h2>Summary</h2>",
        summary.to_pandas().to_html(index=False, float_format="%.3f"),
        "<h2>Release gate</h2>",
        gate_df.to_pandas().to_html(index=False, float_format="%.3f"),
        "</body></html>",
    ]
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("\n".join(parts))
    print(f"-> {root / 'validation_gm.csv'}, {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Lint.** `uv run ruff check --fix scripts/stageB_gm_validate.py && uv run ruff format scripts/stageB_gm_validate.py`. Its first real run is Task 12; the prototype ran end to end on synthetic medians and predictions.

- [ ] **Step 3: Commit**

```bash
git add scripts/stageB_gm_validate.py
git commit -m "feat(stage-b): score group-median models vs own gaze, fair-set gate, dashboard"
```

---

## Task 7: Orchestration — `scripts/stageB_gm_pipeline.sh` and `just` recipes

**Files:**
- Create: `scripts/stageB_gm_pipeline.sh`
- Modify: `justfile` (append), `scripts/build_status_site.py` (one list entry)

**Interfaces:**
- Consumes: Tasks 4–6 (and Phase 1's `just gm-clean` / `gm-reference`); `pick_gpu` logic copied from `scripts/stageB_syn_pipeline.sh`
- Produces: `bash scripts/stageB_gm_pipeline.sh {median | train ARM FOLD [STEPS] [TAG] | validate ARM…}`; `TRAIN.done` fingerprint `arm= fold= steps= seed=0 labels=<cksum> train=<cksum> test=<cksum> weights=datasets_1to6.h5`; recipes `gm-median`, `gm-train`, `gm-validate`, `gm`

- [ ] **Step 1: Create the shell script:**

```bash
#!/usr/bin/env bash
# =============================================================================
# scripts/stageB_gm_pipeline.sh — group-median deepMReye training (docs/stageB_groupmedian.md)
#
#   (Phase 1 first: just gm-clean && just gm-reference)
#   bash scripts/stageB_gm_pipeline.sh median                folds, medians, labels, run lists (CPU)
#   bash scripts/stageB_gm_pipeline.sh train ARM FOLD [STEPS] [TAG]
#        ARM  = A | B | pretrained     FOLD = 0..4 | all | cv (= 0 1 2 3 4 all)
#   bash scripts/stageB_gm_pipeline.sh validate ARM [ARM ...]
#
# Idempotent: a fold is retrained only when its fingerprint (labels, run lists, arm,
# steps, seed, weights) differs from the one recorded in its TRAIN.done.
# Tunables: HCPET_GPU_MIN_FREE_MB [10000], HCPET_GPU_WAIT_MIN [120],
#           HCPET_HCP_RAW_ROOT (raw HCP tree; node230 has no /tank — see .env).
# =============================================================================
set -uo pipefail

PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJ" || exit 1
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"

GM=data/generated/gm
OUT=data/generated/stageB_gm
WEIGHTS=data/generated/deepmreye_weights/datasets_1to6.h5
GPU_MIN_FREE_MB=${HCPET_GPU_MIN_FREE_MB:-10000}
GPU_WAIT_MIN=${HCPET_GPU_WAIT_MIN:-120}

mkdir -p logs
LOG="logs/stageB_gm_${1:-none}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== stageB_gm_pipeline $* — $(date) (log: $LOG) =="

# Same GPU picker as scripts/stageB_syn_pipeline.sh: emptiest GPU, wait for capacity.
pick_gpu() {
  local gpu free waited=0
  while :; do
    gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
            sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")
    [ "${free:-0}" -ge "$GPU_MIN_FREE_MB" ] && break
    if [ "$waited" -ge "$GPU_WAIT_MIN" ]; then
      echo "   WARNING: best GPU $gpu has only ${free} MiB free after ${waited} min — trying anyway" >&2
      break
    fi
    echo "   waiting for GPU: best is GPU $gpu, ${free} MiB free (need $GPU_MIN_FREE_MB)" >&2
    sleep 180
    waited=$((waited + 3))
  done
  echo "$gpu"
}

fingerprint() {  # arm fold steps
  local arm=$1 fold=$2 steps=$3 labels
  labels=$(cat "$GM"/labels/fold"$fold"/*.npy 2>/dev/null | cksum | cut -d' ' -f1)
  printf 'arm=%s fold=%s steps=%s seed=0 labels=%s train=%s test=%s weights=%s' \
    "$arm" "$fold" "${steps:-default}" "$labels" \
    "$(cksum < "$GM/train_runs/fold$fold.csv" | cut -d' ' -f1)" \
    "$(cksum < "$GM/test_runs/fold$fold.csv" | cut -d' ' -f1)" \
    "$(basename "$WEIGHTS")"
}

train_one() {  # arm fold [steps] [tag]
  local arm=$1 fold=$2 steps=${3:-} tag=${4:-} dir fp gpu rc
  dir="$OUT/$arm${tag:+_$tag}/fold$fold"
  [ -f "$GM/test_runs/fold$fold.csv" ] || { echo "FATAL: run 'median' first"; return 1; }
  fp=$(fingerprint "$arm" "$fold" "$steps")
  if [ -f "$dir/TRAIN.done" ] && [ "$(cat "$dir/TRAIN.done")" = "$fp" ] \
     && [ -n "$(ls "$dir"/pred/pred_*.npy 2>/dev/null | head -1)" ]; then
    echo "-- $arm fold $fold: already done on these inputs — skipping"
    return 0
  fi
  gpu=$(pick_gpu)
  # An empty index would set CUDA_VISIBLE_DEVICES="" and silently train on CPU for days.
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "FATAL: no usable GPU ('$gpu')"; return 1; }
  echo "-- $arm fold $fold on GPU $gpu (steps=${steps:-arm default}) --"
  CUDA_VISIBLE_DEVICES="$gpu" pixi run -e deepmreye python scripts/stageB_gm_train.py \
    --arm "$arm" --fold "$fold" ${steps:+--steps "$steps"} ${tag:+--tag "$tag"}
  rc=$?
  [ "$rc" -eq 0 ] || { echo "   $arm fold $fold FAILED (rc=$rc)"; return 1; }
  printf '%s' "$fp" > "$dir/TRAIN.done"
}

case "${1:-}" in
  median)   uv run python scripts/build_group_median.py ;;
  train)
    arm=${2:?arm}; fold=${3:?fold}; steps=${4:-}; tag=${5:-}
    if [ "$fold" = cv ]; then folds="0 1 2 3 4 all"; else folds=$fold; fi
    for f in $folds; do train_one "$arm" "$f" "$steps" "$tag" || exit 1; done ;;
  validate)
    shift; args=(); for a in "$@"; do args+=(--arm "$a"); done
    uv run python scripts/stageB_gm_validate.py "${args[@]}" ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
```

- [ ] **Step 2: Append to `justfile`:**

```just
# --- group-median deepMReye training, Phase 2 (docs/stageB_groupmedian.md) --

# Folds, leave-subjects-out medians, labels and run lists (CPU, ~2 min)
gm-median:
    bash scripts/stageB_gm_pipeline.sh median

# Fine-tune one arm x fold on the GPU (fold: 0..4 | all | cv). Hours: run in the background.
gm-train arm="A" fold="all" steps="" tag="":
    bash scripts/stageB_gm_pipeline.sh train "{{arm}}" "{{fold}}" "{{steps}}" "{{tag}}"

# Score arms vs own gaze + production; writes results/dashboard/dash_gm.html
gm-validate +arms="A pretrained":
    bash scripts/stageB_gm_pipeline.sh validate {{arms}}

# Phase-2 chain (after Phase 1's sign-off): median -> pretrained + arm A on folds 0-4 -> validate
gm: gm-median
    for f in 0 1 2 3 4; do bash scripts/stageB_gm_pipeline.sh train pretrained $f; done
    for f in 0 1 2 3 4; do bash scripts/stageB_gm_pipeline.sh train A $f; done
    bash scripts/stageB_gm_pipeline.sh validate A pretrained
```

- [ ] **Step 3: Link the dashboard.** In `scripts/build_status_site.py`, add directly below Phase 1's `dash_gm_gaze.html` entry in `DASHBOARDS["current"]`:

```python
        ("dash_gm.html", "Group-median deepMReye training (conservative cleaner, CV vs own gaze)"),
```

- [ ] **Step 4: Check**

Run: `bash -n scripts/stageB_gm_pipeline.sh && just --list | grep gm- && bash scripts/stageB_gm_pipeline.sh`
Expected: no syntax error; the four recipes listed; the usage header printed with exit code 2.

- [ ] **Step 5: Full gate and commit**

```bash
just lint && just typecheck && uv run pytest -q
git add scripts/stageB_gm_pipeline.sh justfile scripts/build_status_site.py
git commit -m "feat(stage-b): gm pipeline driver, just recipes, status-site link"
```

---

## Task 8: Compute — folds, medians, labels (CPU, ~2 min)

**Files:** none. **Interfaces:** Task 4.

- [ ] **Step 1: Run** `just gm-median 2>&1 | tee logs/gm_median.log`
- [ ] **Step 2: Check**

```bash
ls data/generated/gm/median/*/*.npy | wc -l     # expected 72
ls data/generated/gm/labels/*/*.npy | wc -l     # expected 24
wc -l data/generated/gm/train_runs/*.csv data/generated/gm/test_runs/*.csv
cat data/generated/gm/fold_support.tsv
```

**Expected:**
- `train_runs/foldall.csv` has N + 1 lines: N is the v050 placed count from Task 0 (≈ 704), plus the header.
- Each `train_runs/fold<k>.csv` has ≈ 560–650 runs.
- Test-eligible subjects: about the 58 GOOD subjects with a placed box, about one fifth per fold.
- No `LOW SUPPORT` line. With the GOOD pool, MOVIE4 has only 29 runs, so a fold leaves ~23. **If a fold falls under 90 % labelled TRs, stop and ask the PI** (lower `min_contrib` for the folds, or use the usable pool) before any GPU time is spent.

---

## Task 9: Compute — GPU smoke (≈ 15 min)

**Files:** none. **Interfaces:** Tasks 5, 7.

- [ ] **Step 1: Run** `nohup just gm-train A 0 200 smoke > logs/gm_smoke_nohup.log 2>&1 &`
- [ ] **Step 2: Check when it exits**

```bash
grep -E "training runs|loaded datasets|fit:|predicted" logs/stageB_gm_train_*.log | tail -5
cut -f2 data/generated/stageB_gm/A_smoke/fold0/batches.log | sort | uniq -d     # expected: no output
nvidia-smi --query-gpu=memory.used --format=csv
```

Expected: all 67 layers loaded; `fit: … s/step` — record it: arm A ≈ 5000 × that. Production ran 0.19 s/step without augmentation; CPU augmentation may make it 2–4× slower. If > 1.5 s/step, stop and report (CPU-bound augmentation; Q4). Delete the smoke output: `rm -r data/generated/stageB_gm/A_smoke`.

---

## Task 10: Compute — pretrained-only baseline on folds 0–4 (≈ 1 h, GPU)

- [ ] **Step 1: Run** `nohup bash -c 'for f in 0 1 2 3 4; do just gm-train pretrained $f; done' > logs/gm_pre_nohup.log 2>&1 &`
- [ ] **Step 2: Check** `ls data/generated/stageB_gm/pretrained/fold*/pred/pred_*.npy | wc -l` equals the summed row count of `data/generated/gm/test_runs/fold{0..4}.csv` (QC rejects aside), and each `fold<k>/TRAIN.done` exists.

## Task 11: Compute — arm A cross-validation (5 fits, ≈ 3–6 GPU-h)

- [ ] **Step 1: Run** `nohup bash -c 'for f in 0 1 2 3 4; do just gm-train A $f; done' > logs/gm_A_nohup.log 2>&1 &`
- [ ] **Step 2: Check per fold:** `data/generated/stageB_gm/A/fold<k>/{TRAIN.done, model_inference.weights.h5}`, predictions for every test run, `fit:` line present, no `WARNING: fine-tuning left … unchanged` line, and `dataset_train/` deleted (disk back to baseline: `du -sh data/generated/stageB_gm`).

## Task 12: Compute — score and decide

- [ ] **Step 1: Run** `just gm-validate A pretrained 2>&1 | tee logs/gm_validate.log`
- [ ] **Step 2: Read** `data/generated/stageB_gm/gm_summary.tsv` (content scope) and `gm_gate.tsv`. Expected shape: production rows split `fair=true` / `false` (false = in-sample, optimistic); `median_ceiling` (fold median vs own) bounds how well any shared-label model can track individual gaze; `median_partial_r` > 0 means MRI decoding carries individual signal beyond the median. `median_r_med` (decoded vs the out-of-sample fold median) is the leakage-free analogue of the paper's metric.
- [ ] **Step 3: Decide.**
  - Gate passes for both AP and PA → Task 14 (release fit), after the PI approves (Q2).
  - Gate fails for an encoding → Task 13 (arm B), then rerun this task with `just gm-validate A B pretrained`.

## Task 13: Compute (conditional) — arm B cross-validation (≈ 5 × 1.5–3 h)

- [ ] **Step 1: Run** `nohup bash -c 'for f in 0 1 2 3 4; do just gm-train B $f; done' > logs/gm_B_nohup.log 2>&1 &`
- [ ] **Step 2: Check** as Task 11 with `B/`; then Task 12 again with arms `A B pretrained`.

## Task 14: Compute (after PI approval) — release fit on all N placed runs

- [ ] **Step 1: Run the winning arm** (`A` shown): `nohup just gm-train A all > logs/gm_A_all_nohup.log 2>&1 &` (median from every contributor, training on all N placed v050 runs, predictions for all N; ≈ 1–2 h fit + ≈ 1 h npz/predict; transient ≈ 128 GB).
- [ ] **Step 2: Check** `ls data/generated/stageB_gm/A/foldall/pred/pred_*.npy | wc -l` → N (minus QC rejects, printed by the trainer).
- [ ] **Step 3: Paper-comparable number.** For the release fit, score every run with eye tracking against the `foldall` median. This is in sample, exactly as Nau et al. report it (r and Euclidean error, decoded vs group median, per subject):

```bash
uv run python scripts/stageB_gm_validate.py --arm A --paper-insample
```

The validator writes `gm_paper_insample.tsv` (per encoding: median r, median Euclidean error, n subjects). Label it in sample wherever it is shown; the CV numbers from Task 12 remain the result.

Swapping these into the BEP020 derivative is a separate plan (out of scope).

---

---

## Task 15: Documentation (Phase 2)

**Files:**
- Modify: `docs/stageB_groupmedian.md`, `docs/decisions_to_review.md`, `CLAUDE.md`

- [ ] **Step 1: Fill the "Phase 2" section of `docs/stageB_groupmedian.md`** with:
  - "How to run": the four `just gm-*` recipes, with the runtimes from Tasks 8–14.
  - The tables printed by the command below.
  - The in-sample `gm_paper_insample.tsv`, labelled as in sample.
  - One paragraph stating the gate outcome per encoding and the seconds per step measured in Task 9.

```bash
uv run python -c "
import polars as pl
pl.Config.set_tbl_formatting('MARKDOWN'); pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(20)
print(pl.read_csv('data/generated/gm/fold_support.tsv', separator='\t'))
s = pl.read_csv('data/generated/stageB_gm/gm_summary.tsv', separator='\t')
print(s.filter(pl.col('scope') == 'content'))
print(pl.read_csv('data/generated/stageB_gm/gm_gate.tsv', separator='\t'))
"
```

- [ ] **Step 2: Decision ★★16.** In `docs/decisions_to_review.md`, insert directly above `## ★★15.`:

```markdown
## ★★16. Group-median deepMReye training: 0.5.0, leave-subjects-out CV vs own gaze (2026-12-XX)
Phase 2 of ★★15: deepMReye 0.5.0 (boxes re-cut by 0.5.0) fine-tuned from datasets_1to6.h5 on
the leave-subjects-out GOOD-subject median (arm A = Nau et al. 2025: 1 x 5000 steps, lr 2e-6
constant, batch 8, no dropout/noise, rot 5 / shift 5 / zoom 0.2), all placed runs' MRI, tested
against each held-out subject's own Phase-1 path; paired vs production on the fair set.
Results: docs/stageB_groupmedian.md. **Reflect:** the release gate (Q2) and the weights (Q1).
```

- [ ] **Step 3: CLAUDE.md.** Extend the Phase-1 bullet with: `Phase 2: deepMReye 0.5.0 fine-tuned on leave-subjects-out medians, CV vs own gaze — results in the same doc.`
- [ ] **Step 4: Commit**

```bash
git add docs/stageB_groupmedian.md docs/decisions_to_review.md CLAUDE.md
git commit -m "docs(stage-b): group-median training results (Phase 2) and decision ★★16"
```

---

## Open questions for the PI (Phase 2)

1. **Weights.** Fine-tune from `datasets_1to6.h5` (on disk, the production lineage; as implemented), or download the paper's `datasets_1to5.h5` (osf.io/mrhk9)?
2. **Release gate.** Is "paired median r vs own gaze ≥ production's, per encoding, on subjects production never trained on" the gate you want?
3. **"decay = 0.03"** (resolved, for information). No deepMReye release has a decay option; every one compiles a plain `Adam(lr)`. Its only schedule is per epoch, and the fit is a single epoch. So a constant 2e-6 is the paper's setting. If you know Matthias's code added a per-step decay, say so: it would cut the learning rate ~150× by step 5000.
4. **Augmentation throughput.** If the Task 9 smoke shows CPU-bound augmentation (> 1.5 s/step), is a `keras.utils.PyDataset` with parallel workers acceptable, or should arm A run without augmentation?
5. **deepMReye version.** Boxes and trainer both use 0.5.0, the newest release, as you asked. Production was trained in 0.3. The comparisons use saved predictions, so they stay fair, but the new model is the first 0.5.0 model. DeepMReye 2.0 (an unsupervised method on a separate branch) is not used.

## Self-review

| Spec bullet / requirement | Where |
|---|---|
| The median gaze path becomes the training set | Task 4 (fold medians from Phase 1's contributors → `[n_TR,10,2]` labels); Task 5 (npz; every placed deepMReye 0.5.0 box, ≈ 704 runs, incl. no-EyeLink subjects) |
| Testing on the individual gaze paths | Tasks 1, 2, 6: `score_run` vs each held-out subject's own Phase-1 path (plus fold median, C̄, partial r); Tasks 10–12 |
| Follows Nau et al. 2025 | Arm A = 1 × 5000 steps, lr 2e-6, batch 8, no dropout/noise, rot 5 / shift 5 / zoom 0.2 (Task 5 test); median label; MRI of all placed subjects; in-sample paper metric (Task 14 Step 3) |
| Only after Phase 1 | Task 0 Step 1 |

**Type and name consistency:**
- Phase 1's `reference/runs.tsv` columns (`truth`, `contributor`, `content_frac`) are read by `classify_runs` (Task 2) and `build_group_median.py` (Task 4).
- The run-list columns (`subject, movie, encoding, box, label`) are written in Task 4 and required by `load_runs` in Task 5.
- Prediction names `pred_<subject>_<MOVIE>.npy` match production's and are read in Task 6.

**Known limits:**
- The leave-subjects-out medians lose about one fifth of the GOOD contributors per fold, so support is checked in Task 8.
- Production comparisons on production's own training subjects are in sample, and are reported separately.

---

## Appendix A — Design record (decisions and reasons)

Sections 1–3 (cleaner, TR resampling, group median) are in the Phase-1 plan.

### 4. Training

| # | Decision | Reason |
|---|---|---|
| 4.1 | Train on all `placed=true` runs of the deepMReye 0.5.0 arm (≈ 704 runs, 184 subjects, incl. no-EyeLink subjects), boxes only from `stageB_all_v050` (same release as the trainer; the PI asked for the newest deepMReye); label = the fold's median for the run's movie; trim to `min(box_T, n_TR)`; `normalize_img`. | The paper trained on all 16 MRI subjects; 121 → ~700 runs; production trained without the placement gate and with a `MASK_DIRS` trap. [paper][code][data] |
| 4.2 | **Arm A** (paper): 1 × 5000 steps, batch 8, mixed batches, lr 2e-6 constant, dropout 0, noise 0, augmentation `[[5,5,5], 5, 0.2]`, `loss_euclidean = 1`, `loss_confidence = 0.1`, `inner_timesteps = 10`. | Paper's settings, all reachable via opts and `augment_list`. [paper][code] |
| 4.3 | "decay = 0.03" not applied: lr is constant at 2e-6. | No deepMReye release (0.1.1–0.5.0) exposes a decay; all compile plain `Adam(lr)`, and `step_decay_schedule` is per epoch, so it is a no-op at E = 1. An inverse-time decay of 0.03 per step would shrink lr ~150× by step 5000, which would leave an already tiny update nearly zero. [code] |
| 4.4 | **Arm B** (production schedule: 10 × 1500, lr 2e-5 poly decay, dropout 0.1, + augmentation) only if A loses on the fair set. | A's total update is ~30× smaller than production's (held-out r 0.815 AP / 0.697 PA). [code] |
| 4.5 | New trainer on deepMReye's own `data_generator`, `model.fit(gen, steps, epochs)` with no validation data, single process, seed 0. | Avoids the silent 15 % holdout and the mandatory test list; deepMReye 0.5.0 ignores workers anyway. [code] |
| 4.6 | Weights `datasets_1to6.h5`, loaded strictly; fail if any weight layer is unchanged. | Production lineage, on disk; verified to load into 0.5.0; 1to5 optional (Q1). [code] |
| 4.7 | Native npz per run per fold (~91 MB/run, ~57 GB/fold), deleted after the fold. | Keeps deepMReye's NaN-dropping and augmentation semantics; 9.1 TB free. [data] |

### 5. Testing without leakage

| # | Decision | Reason |
|---|---|---|
| 5.1 | Test-eligible subject: ≥ 1 ground-truth run (Phase 1) with a placed 0.5.0 box and ≥ 50 % of content TRs valid. | Needs own ground-truth gaze and MRI; with the GOOD pool this is ≈ the 58 GOOD subjects. [spec][data] |
| 5.2 | 5 leave-subjects-out folds, stratified by encodings and number of test runs, frozen in `folds.csv`; fold k's median and training both exclude fold-k subjects; never-tested subjects train in every fold; then a release fit on everything. | Closes both leakage routes (label and MRI); ~80 % of eligible subjects stay in each median. [spec][paper] |
| 5.3 | Arm A ≈ 5000 steps/fit; measure s/step in a 200-step smoke first. | Production ran 0.19 s/step on the T4 without augmentation. [code] |
| 5.4 | Per run, content TRs (primary) and all TRs; ≥ 100 TRs finite in both; prediction per TR = sub-TR median. References: own path (primary), fold median, C̄. Measures: r_x, r_y, mean; centred Euclidean error; ceiling r(fold median, own); partial r(pred, own \| median); subject-level bootstrap CIs. | The production metric needed only > 3 TRs; centring removes offset dependence; the partial r shows individual signal beyond the shared median. [spec][paper][code] |
| 5.5 | Compare with production (`stageB_mm_syn`, `salvage_syn`) and pretrained-only on the same runs; fair set = subjects production never trained on, minus 130518 and 145834; paired Wilcoxon over subjects; release only if paired median r ≥ production per encoding. | Production is out of sample only for subjects it never trained on; the gate is the PI's call (Q2). [code] |

### 6. Environments and outputs

The analysis env writes csv/npy; the deepmreye env (0.5.0) reads only those and the boxes. Outputs live under `data/generated/gm/` and `data/generated/stageB_gm/`; the dashboard is `results/dashboard/dash_gm.html`, linked from the private status site. The released derivative is unchanged until the gate passes and the PI approves.
