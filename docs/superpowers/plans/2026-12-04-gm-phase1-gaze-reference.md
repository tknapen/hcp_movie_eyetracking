# Group-Median Training, Phase 1: the Ground-Truth Gaze Reference

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Revision, 2026-12-04 (PI decisions, second round), executed on `feat/group-median-training`.**
> The PI answered Q1, Q2/Q6 (by making them variable), Q4, Q5 and Q8:
> *"only those trs with over 50% signal should be let into the analysis. Also, the intervals before and after artefacts such as blinks or missing data should be set to 150ms at least. Only get the signal from good-only runs but let's make this - and the other parameters - things we can set to vary and test what the best specific settings are. Fair to use flicker as a diagnostic and take it timepoint by timepoint. Ok to commit and push all earlier work."*
>
> What changed against the task text below. The committed code is authoritative where it differs, and `docs/stageB_groupmedian.md` holds the record.
> - **Rule 2.2:** a TR is kept iff `n_valid > min_valid_fraction × nominal`, strictly; exactly 50 % is now dropped. The boundary test is 499 F / 500 F / 501 T.
> - **Rule 1.6:** the default dead zone is **150 ms**, and `ConservativeParams` enforces `dmz_ms ≥ 150` and `min_valid_fraction ≥ 0.5`. Every expected value of the Task 4/5/7 tests was recomputed for 150 ms; the 250 ms fixture is kept as a second test.
> - **Rule 1.8:** `flicker_mask: bool` became `flicker_mode: diagnostic | tr | sample` plus `flicker_tr_max_fraction`. The per-TR flicker fraction is analysed timepoint by timepoint in `build_gaze_reference.py` (`flicker.tsv`, `flicker_bins.tsv`).
> - **Rule 2.4:** centring is a parameter (`centring: median | detrend`).
> - **Variable parameters:**
>   - `conservative_variant` and `parse_overrides` (`--set key=value`), plus `CLEAN_LEVEL_KEYS` / `REFERENCE_LEVEL_KEYS` in `hcpet.config`.
>   - Task 7 was split into `load_run_samples` (parse once) and `clean_run_samples` (clean under any params).
>   - The traces script records `params.json`, and the reference script reads it.
> - **New: the parameter sweep:**
>   - `configs/gm_sweep.yaml` and `src/hcpet/gmsweep.py` (expansion and `reference_metrics`: C̄ on common TRs, split-half, leave-one-out r, coverage);
>   - `scripts/sweep_conservative.py` and `scripts/report_sweep.py`;
>   - `dash_gm_sweep.html`;
>   - `just gm-sweep` / `gm-sweep-report`.
> - **Tasks:** Tasks 0–11 are done (commits `c6e9f07`…`5db24a2`). Tasks 12–13 run with the sweep added. The PI checkpoint (Task 13 step 4) now also shows the sweep. Q3, Q6 and Q7 stay open.

**Goal:** From the in-scanner EyeLink `.asc` files alone, build the ground-truth gaze paths of the GOOD subjects. Validate and check them, apply the PI's conservative sample rejection, resample to TRs, and take the per-TR median across subjects. The PI reviews the result before any training (Phase 2) starts.

**Architecture:**
- A new pure module, `src/hcpet/conservative.py`, cleans each whole EyeLink recording: missing ∪ edge ∪ speed ∪ blink, with a ±250 ms dead zone and no interpolation. It then bins the recording to TRs with a ≥ 50 %-of-nominal rule, centres each run, decides which runs are ground truth, and takes the per-axis nanmedian across subjects.
- Two analysis-env scripts do the work:
  - `build_conservative_traces.py` cleans every `.asc` into a per-TR table plus QA.
  - `build_gaze_reference.py` writes the ground-truth paths, the median, the checks and a review dashboard, `dash_gm_gaze.html`.
- There is no MRI, no deepMReye and no GPU in this phase.

**Phases:**
- **Phase 1 (this plan):** gaze only. It ends at the PI checkpoint in Task 13.
- **Phase 2:** `docs/superpowers/plans/2026-12-04-gm-phase2-training.md`. It covers the folds, labels and deepMReye 0.5.0 fine-tuning, and the scoring against each held-out subject's own Phase-1 path. It starts only after the PI signs off Phase 1, and it consumes `data/generated/gm/reference/` unchanged.

**Tech Stack:** numpy, scipy (`savgol_filter`, `binary_dilation`), polars, pydantic, jaxtyping, matplotlib, pymovements (via `hcpet.io.read_asc`), pytest, ruff, ty; `just`.

**Spec:**
1. The PI's spec, quoted verbatim in the next section, and the PI's phasing note of 2026-12-04: *"one based on the .asc files, which gives us the ground truth gaze paths for all of the 'good' subjects and performs validations and checks on those eye tracking data, its sample rejection, subsampling to the TR and median across subjects, and only after that focus on the training."*
2. Nau et al. 2025, *Nature Communications* 16:7865, Methods "Camera-based eye tracking > Preprocessing" (p. 9) and "Decoding gaze position using DeepMReye" (p. 11–12).
3. The design record in Appendix A.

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

The 50 % rule is implemented as "a TR keeps its value only if ≥ 50 % of its nominal samples are valid" (the paper's wording; the spec's literal wording would keep mostly-empty TRs). This is open question Q1, and the threshold is one config key.

**Where this plan departs from the paper, on purpose:**
- **Contributors.** The paper took the median over all participants with eye tracking (13). This plan uses the GOOD-tier runs: the PI asked for the ground truth of the 'good' subjects (`truth_pool: good`). Every other usable run is reported as a sensitivity check.
- **No 2×MAD position rule, no 100 ms smoothing** (Appendix A 1.9). Instead it uses the PI's conservative rules with a ±250 ms dead zone.

## Global Constraints

- Analysis env only: `uv run …` (imports `hcpet`, polars, numpy ≥ 2). Phase 1 never imports deepMReye or touches MRI data.
- `/tank` is not mounted on node230, so long commands export `HCPET_HCP_RAW_ROOT=/research/FGB-CognitivePsychology-Knapen/shared/2021/visual/HCP_movie_unprocessed` (the committed `.env` still points at `/tank`).
- Never write to `data/raw/` (deny rule); the cleaner only reads the raw `.asc`.
- Do not commit anything under `data/`, `results/` or `logs/`; commits happen only after the user approves execution, and each commit message ends with the attribution trailer your session's instructions specify.
- TR = 1.0 s; n_TR = MOVIE1 921, MOVIE2 918, MOVIE3 915, MOVIE4 901; encodings MOVIE1/4 = AP, MOVIE2/3 = PA.
- Gaze is dva, screen-centred, +x right, +y up (`ScreenGeometry.pix2dva`, linear model, 48 px/deg); edges are tested in raw pixels.
- Lab style: pure, typed (jaxtyping), tested functions in `src/hcpet/`; plot functions only in `src/hcpet/viz.py` (take data + `ax`, return Axes, never save); scripts compose; tests are synthetic only and mirror `src/`.
- Quality gate per task: `uv run ruff check --fix && uv run ruff format`, `uv run ty check src`, `uv run pytest <file> -q`; the full suite (`uv run pytest -q`) before every commit. `pyproject.toml` sets `filterwarnings = ["error"]`, so new code must not emit warnings.
- Every threshold lives in the `conservative:` block of `configs/qa.yaml` and is read through `hcpet.config.load_conservative_config` (all keys required).
- Long jobs (cleaning all runs, any GPU fit) run in the background with a log under `logs/`; do not poll them.

## Facts verified on 2026-12-04 (this plan depends on them)

- `parse_and_align` drops every sample before TRIALID 1 (`src/hcpet/eyelink.py`), so the new cleaner reads the file itself with `read_asc(path, trialid=True)` and masks the whole recording first.
- A prototype of `clean_conservative_run` (the code in Tasks 2–7) on 100610 MOVIE1 removed 23.5 % of in-TR samples and kept 74.5 % of TRs (design record: 23.4 %, 75 %); on MOVIE2: 10.3 % and 89.8 %. Per-run wall time 12–60 s.
- A synthetic `.asc` parses through pymovements without warnings only if it carries the real HCP header lines (`** VERSION`, `** DATE`, `RECCFG`, `ELCLCFG`, `GAZE_COORDS`) and messages interleaved in time order (Task 7 fixture).
- An 11-ms Savitzky–Golay derivative attenuates a lone 1-sample spike to ≈ 45·A °/s and a 1-ms step to ≈ 136·A °/s: at 1000 °/s it flags teleports ≥ ~7.3° but not isolated single-sample spikes < ~22°. A 1-s TR median ignores single samples, so this is pinned in a test and raised as Q2.
- `regqa/boxes.parquet`, arm `reregistered` (deepMReye 0.3): 725 runs, 704 `placed=true`, 184 subjects. `run_table.csv`: 650 runs with an `.asc`; 69 failed to parse before (68 × 500 Hz HTARGET, 1 without TRIALID); 33 fail `clock_ok`. `run_table.csv` tiers: 145 GOOD runs (58 subjects; MOVIE1–4: 36 / 34 / 46 / 29), 14 usable-with-care, 491 unusable.

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `configs/qa.yaml` | Modify | New `conservative:` block: every threshold of both phases |
| `src/hcpet/config.py` | Modify | `ConservativeParams` (pydantic, frozen, extra=forbid) + `load_conservative_config` |
| `src/hcpet/conservative.py` | Create | Pure sample → TR → run → group-median functions; `classify_truth`, `pearson_finite` |
| `src/hcpet/eyelink.py` | Modify | `ConservativeRun`, `trialid_onsets`, `clean_conservative_run(asc_path, *, n_tr, params, tr_s)`: HCP I/O wrapper |
| `src/hcpet/viz.py` | Modify | `plot_median_path`, `plot_removal_breakdown`, `plot_run_validity`, `plot_loo_scores` |
| `tests/test_config.py` | Create | The `conservative:` block is read, complete and strict |
| `tests/test_conservative.py` | Create | Every cleaning, TR, run and median rule on synthetic arrays |
| `tests/conftest.py` | Modify | `synthetic_hcp_asc` fixture (a real-format 4-TR `.asc`) |
| `tests/test_io.py` | Modify | Pins `.` → NaN with pupil 0.0, `0.0 0.0` → zeros, TRIALID forward fill |
| `tests/test_eyelink.py` | Modify | End-to-end `clean_conservative_run` on the fixture |
| `tests/test_viz.py` | Create | Plot functions return Axes and draw their inputs |
| `scripts/build_conservative_traces.py` | Create | Clean every `.asc` → per-run per-TR parquet + QA tsv |
| `scripts/build_gaze_reference.py` | Create | Ground truth, group median, checks, `dash_gm_gaze.html` |
| `justfile`, `scripts/build_status_site.py` | Modify | `gm-clean`, `gm-reference`; dashboard link |
| `docs/stageB_groupmedian.md` | Create | Decision record + Phase-1 results |
| `docs/stageB_production.md`, `docs/decisions_to_review.md`, `CLAUDE.md` | Modify | Pointer, decision ★★15, one line |

Outputs (not committed): `data/generated/gm/conservative/` (per-run per-TR parquet + QA json), `gm/conservative_qa.tsv`, `gm/reference/` (runs, ground-truth stacks, median, checks, LOO), `results/dashboard/dash_gm_gaze.html`, `logs/gm_*.log`.

---

## Task 0: Pre-flight — clean working tree and branch (no code)

**Files:** none. **Interfaces:** none.

The working tree holds the uncommitted work from 2026-12-04 in files this plan also edits. That work is the status site, the box-review page, `hcpet.status` and the `viz.py` box tiles (`src/hcpet/viz.py`, `justfile`, `CLAUDE.md`, `docs/stageB_production.md`, untracked `scripts/build_status_site.py`), plus the 0.5.0 env switch (`pyproject.toml`, `pixi.lock`). Committing this plan's tasks on top of it would sweep those hunks into its commits.

- [ ] **Step 1: Ask the user for approval to commit that work first.** Commit it on `feat/stage-a-c-gaze-pipeline` as its own commits (status site + box review; deepMReye 0.5.0 env). Do not stash it, and do not commit without approval (Q8).
- [ ] **Step 2: Branch.**

```bash
git status --short   # expected: empty, or only files the user said to leave
git switch -c feat/group-median-training   # both phases live on this branch
uv run pytest -q     # baseline: all pass
```

---

## Task 1: The `conservative:` config block

**Files:**
- Modify: `configs/qa.yaml` (append block), `src/hcpet/config.py` (imports + 2 definitions at the end)
- Test: `tests/test_config.py` (create)

**Interfaces:**
- Consumes: `hcpet.config.DEFAULT_QA_YAML`, `hcpet.errors.ConfigError`
- Produces: `ConservativeParams` (pydantic `BaseModel`, frozen; fields `dmz_ms: float = 250.0`, `max_speed_deg_s: float = 1000.0`, `speed_window_ms: float = 11.0`, `min_valid_fraction: float = 0.5`, `min_contrib: int = 10`, `contrib_min_tr_frac: float = 0.25`, `test_min_content_frac: float = 0.5`, `min_scored_trs: int = 100`, `edge_inclusive: bool = True`, `flicker_mask: bool = False`, `clock_tol_ms: float = 5.0`, `truth_pool: Literal["good", "usable"] = "good"`); `load_conservative_config(path: Path | None = None) -> ConservativeParams`

- [ ] **Step 1: Write the failing test** — create `tests/test_config.py`:

```python
"""Config loading (src/hcpet/config.py): the conservative block must be read, not assumed."""

import pytest
import yaml

from hcpet.config import ConservativeParams, load_conservative_config
from hcpet.errors import ConfigError


def test_load_conservative_config_matches_committed_yaml():
    p = load_conservative_config()
    assert p == ConservativeParams(
        dmz_ms=250.0,
        max_speed_deg_s=1000.0,
        speed_window_ms=11.0,
        min_valid_fraction=0.5,
        min_contrib=10,
        contrib_min_tr_frac=0.25,
        test_min_content_frac=0.5,
        min_scored_trs=100,
        edge_inclusive=True,
        flicker_mask=False,
        clock_tol_ms=5.0,
        truth_pool="good",
    )


def test_load_conservative_config_rejects_missing_and_unknown_keys(tmp_path):
    bad = tmp_path / "qa.yaml"
    bad.write_text("conservative:\n  dmz_ms: 250\n")
    with pytest.raises(ConfigError, match="lacks keys"):
        load_conservative_config(bad)
    block = {**ConservativeParams().model_dump(), "typo_key": 1}
    bad.write_text(yaml.safe_dump({"conservative": block}))
    with pytest.raises(ConfigError, match="invalid"):
        load_conservative_config(bad)
    bad.write_text("thresholds: {}\n")
    with pytest.raises(ConfigError, match="no `conservative:` block"):
        load_conservative_config(bad)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest tests/test_config.py -q`
Expected: collection error, `ImportError: cannot import name 'ConservativeParams' from 'hcpet.config'`.

- [ ] **Step 3: Implement.** In `src/hcpet/config.py` change the pydantic import to

```python
from pydantic import BaseModel, ConfigDict, Field, ValidationError
```

add `from typing import Literal` to the standard-library imports, and append at the end of the file:

```python
class ConservativeParams(BaseModel):
    """Conservative cleaner + group-median parameters (``configs/qa.yaml`` ``conservative:``).

    The PI's group-median spec (docs/stageB_groupmedian.md), both phases: remove missing / on-or-beyond-
    edge / too-fast / blink samples, dilate the union by a DMZ, never interpolate, keep a TR
    only if at least ``min_valid_fraction`` of its *nominal* samples survive.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    dmz_ms: float = 250.0
    max_speed_deg_s: float = 1000.0
    speed_window_ms: float = 11.0
    min_valid_fraction: float = 0.5
    min_contrib: int = 10
    contrib_min_tr_frac: float = 0.25
    test_min_content_frac: float = 0.5
    min_scored_trs: int = 100
    edge_inclusive: bool = True
    flicker_mask: bool = False
    clock_tol_ms: float = 5.0
    truth_pool: Literal["good", "usable"] = "good"


def load_conservative_config(path: Path | None = None) -> ConservativeParams:
    """Load the ``conservative:`` block of ``configs/qa.yaml`` (every key is required).

    Raises
    ------
    ConfigError
        If the file or the block is missing, or a key is unknown / of the wrong type.
    """
    yaml_path = path or DEFAULT_QA_YAML
    if not yaml_path.is_file():
        raise ConfigError(f"qa config not found: {yaml_path}")
    try:
        raw = yaml.safe_load(yaml_path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {yaml_path}: {exc}") from exc
    block = (raw or {}).get("conservative")
    if block is None:
        raise ConfigError(f"no `conservative:` block in {yaml_path}")
    missing = set(ConservativeParams.model_fields) - set(block)
    if missing:
        raise ConfigError(f"`conservative:` in {yaml_path} lacks keys: {sorted(missing)}")
    try:
        return ConservativeParams(**block)
    except ValidationError as exc:
        raise ConfigError(f"invalid `conservative:` block in {yaml_path}: {exc}") from exc
```

Append to `configs/qa.yaml`:

```yaml
# Conservative cleaner for group-median deepMReye training (PI spec, 2026-12-04;
# docs/stageB_groupmedian.md). Loaded by hcpet.config.load_conservative_config — every
# key is required, so this block and the code cannot drift apart silently.
conservative:
  dmz_ms: 250.0               # +-250 ms dead zone around every removed sample
  max_speed_deg_s: 1000.0     # 2-D speed ceiling (Savitzky-Golay derivative)
  speed_window_ms: 11.0       # SG window: 11 samples at 1 kHz, 5 at 500 Hz
  min_valid_fraction: 0.5     # TR kept iff >= 50% of its NOMINAL samples survive
  min_contrib: 10             # group median needs >= 10 subjects at a TR
  contrib_min_tr_frac: 0.25   # a run contributes to the median iff >= 25% TRs valid
  test_min_content_frac: 0.5  # a run is testable iff >= 50% content TRs valid
  min_scored_trs: 100         # a run is scored iff >= 100 TRs finite in both series
  edge_inclusive: true        # x <= 0 or x >= W-1 (likewise y) counts as "on the edge"
  flicker_mask: false         # flicker detector is a diagnostic only (opt-in ablation)
  clock_tol_ms: 5.0           # |median TRIALID spacing - 1000 ms| must be <= this
  truth_pool: good            # ground truth = GOOD-tier runs (PI, 2026-12-04) | usable
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_config.py tests/test_eyelink.py -q`
Expected: all pass (2 new; `test_load_qa_config_matches_committed_yaml` still passes because `load_qa_config` ignores the new block).

- [ ] **Step 5: Commit**

```bash
git add configs/qa.yaml src/hcpet/config.py tests/test_config.py
git commit -m "feat(config): conservative-cleaner block in qa.yaml, loaded strictly"
```

---

## Task 2: Sample-level masks — complete grid, missing, edge

**Files:**
- Create: `src/hcpet/conservative.py`
- Test: `tests/test_conservative.py` (create)

**Interfaces:**
- Consumes: numpy, jaxtyping
- Produces: `reindex_to_grid(time_ms, values: dict[str, array], *, sampling_rate_hz) -> (grid_ms[m], dict[str, array[m]])` (raises `ValueError` if empty or not strictly increasing); `missing_mask(x_px, y_px, pupil) -> bool[n]`; `edge_mask_px(x_px, y_px, *, width_px, height_px, inclusive=True) -> bool[n]`

- [ ] **Step 1: Write the failing tests** — create `tests/test_conservative.py`:

```python
"""Conservative cleaner + group median (src/hcpet/conservative.py). Synthetic only."""

import numpy as np
import pytest

from hcpet.conservative import edge_mask_px, missing_mask, reindex_to_grid

SR = 1000.0


def test_missing_mask_flags_nan_double_zero_and_bad_pupil():
    x = np.array([500.0, np.nan, 0.0, 0.0, 500.0, 500.0, 500.0])
    y = np.array([300.0, 300.0, 0.0, 300.0, 300.0, 300.0, 300.0])
    p = np.array([900.0, 900.0, 900.0, 900.0, 0.0, np.nan, -1.0])
    assert missing_mask(x, y, p).tolist() == [False, True, True, False, True, True, True]


def test_edge_mask_is_inclusive_at_zero_and_w_minus_one():
    x = np.array([0.0, 1.0, 1022.0, 1023.0, -5.0, 1500.0, 512.0, 512.0, 512.0, 512.0])
    y = np.array([384.0, 384.0, 384.0, 384.0, 384.0, 384.0, 0.0, 1.0, 766.0, 767.0])
    got = edge_mask_px(x, y, width_px=1024, height_px=768)
    assert got.tolist() == [True, False, False, True, True, True, True, False, False, True]


def test_edge_mask_exclusive_keeps_the_edge_pixel_and_ignores_nan():
    x = np.array([0.0, 1023.0, -0.5, np.nan])
    y = np.array([384.0, 384.0, 384.0, 384.0])
    got = edge_mask_px(x, y, width_px=1024, height_px=768, inclusive=False)
    assert got.tolist() == [False, False, True, False]


def test_reindex_to_grid_turns_absent_rows_into_nan():
    t = np.array([0.0, 1.0, 2.0, 5.0, 6.0])
    grid, cols = reindex_to_grid(t, {"x": np.arange(5.0)}, sampling_rate_hz=SR)
    assert grid.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert np.isnan(cols["x"][3:5]).all()
    assert cols["x"][[0, 1, 2, 5, 6]].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_reindex_to_grid_rejects_unsorted_time():
    with pytest.raises(ValueError, match="strictly increasing"):
        reindex_to_grid(np.array([0.0, 2.0, 1.0]), {"x": np.zeros(3)}, sampling_rate_hz=SR)
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_conservative.py -q`
Expected: collection error, `ModuleNotFoundError: No module named 'hcpet.conservative'`.

- [ ] **Step 3: Implement** — create `src/hcpet/conservative.py`:

```python
"""Conservative gaze cleaning and group-median deepMReye labels (Nau et al. 2025 style).

The PI's spec (docs/stageB_groupmedian.md): remove samples that are missing (NaN or 0/0
or pupil <= 0), on or beyond the screen edge, faster than an eye can move, or inside a
blink; dilate the union by a +-250 ms dead zone (DMZ); set them to NaN and never
interpolate; resample to the TR grid keeping a TR only if >= 50% of its *nominal*
samples survive; centre each run; then take the nanmedian across subjects. The median
path, replicated over deepMReye's 10 sub-TR slots, is the training label.

Everything here is pure numpy on arrays. HCP ``.asc`` I/O lives in
:func:`hcpet.eyelink.clean_conservative_run`.
"""

import numpy as np
from jaxtyping import Bool, Float
from numpy import ndarray as Array

# --- sample level ------------------------------------------------------------------


def reindex_to_grid(
    time_ms: Float[Array, " n"],
    values: dict[str, Float[Array, " n"]],
    *,
    sampling_rate_hz: float,
) -> tuple[Float[Array, " m"], dict[str, Float[Array, " m"]]]:
    """Place samples on a complete ``t0, t0 + 1/sr, ...`` grid; absent rows become NaN.

    A row the tracker never wrote is missing data, so it must count against a TR's
    nominal sample total and be visible to the DMZ dilation.

    Raises
    ------
    ValueError
        If ``time_ms`` is empty or not strictly increasing on the sample grid.
    """
    t = np.asarray(time_ms, dtype=np.float64)
    if t.size == 0:
        raise ValueError("no samples")
    step = 1000.0 / sampling_rate_hz
    idx = np.rint((t - t[0]) / step).astype(np.int64)
    if np.any(np.diff(idx) <= 0):
        raise ValueError("time_ms must be strictly increasing on the 1/sr grid")
    n = int(idx[-1]) + 1
    grid = t[0] + step * np.arange(n, dtype=np.float64)
    out: dict[str, Float[Array, " m"]] = {}
    for key, v in values.items():
        col = np.full(n, np.nan)
        col[idx] = np.asarray(v, dtype=np.float64)
        out[key] = col
    return grid, out


def missing_mask(
    x_px: Float[Array, " n"], y_px: Float[Array, " n"], pupil: Float[Array, " n"]
) -> Bool[Array, " n"]:
    """Tracker loss: non-finite x or y, both exactly 0, or pupil not > 0 (incl. NaN)."""
    x = np.asarray(x_px, dtype=np.float64)
    y = np.asarray(y_px, dtype=np.float64)
    p = np.asarray(pupil, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(x) | ~np.isfinite(y) | ((x == 0) & (y == 0)) | ~(p > 0)


def edge_mask_px(
    x_px: Float[Array, " n"],
    y_px: Float[Array, " n"],
    *,
    width_px: int,
    height_px: int,
    inclusive: bool = True,
) -> Bool[Array, " n"]:
    """Finite samples on (``inclusive``) or beyond the screen edge, in raw EyeLink pixels.

    Valid pixel indices are ``0 .. W-1``; "on the edge" is index 0 or W-1 (likewise y).
    Tested on the raw, un-recentred pixels so the test is model-free.
    """
    x = np.asarray(x_px, dtype=np.float64)
    y = np.asarray(y_px, dtype=np.float64)
    xmax, ymax = width_px - 1, height_px - 1
    with np.errstate(invalid="ignore"):
        if inclusive:
            out = (x <= 0) | (x >= xmax) | (y <= 0) | (y >= ymax)
        else:
            out = (x < 0) | (x > xmax) | (y < 0) | (y > ymax)
    return out & np.isfinite(x) & np.isfinite(y)
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_conservative.py -q && uv run ty check src`
Expected: `5 passed`; ty `All checks passed!`

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/conservative.py tests/test_conservative.py
git commit -m "feat(conservative): complete sample grid, missing and on-edge masks"
```

---

## Task 3: Physiological speed and the ±250 ms dead zone

**Files:**
- Modify: `src/hcpet/conservative.py` (imports; append 4 functions)
- Test: `tests/test_conservative.py` (imports, helpers, 6 tests)

**Interfaces:**
- Consumes: `scipy.signal.savgol_filter`, `scipy.ndimage.binary_dilation`
- Produces: `sg_window_samples(sampling_rate_hz, window_ms, polyorder=2) -> int`; `speed_sg(x_dva, y_dva, *, sampling_rate_hz, window_ms=11.0, polyorder=2) -> float[n]` (2-D speed, NaN where the window touches a NaN); `speed_mask(speed_deg_s, *, max_speed_deg_s) -> bool[n]`; `dmz(mask, *, sampling_rate_hz, dmz_ms) -> bool[n]`

- [ ] **Step 1: Write the failing tests.** Replace the `from hcpet.conservative import …` line with

```python
from hcpet.conservative import (
    dmz,
    edge_mask_px,
    missing_mask,
    reindex_to_grid,
    sg_window_samples,
    speed_mask,
    speed_sg,
)
```

insert below `SR = 1000.0`

```python
def _raised_cosine(n: int, amp: float, onset: int, dur: int) -> np.ndarray:
    """Smooth saccade of ``amp`` deg starting at sample ``onset`` lasting ``dur`` samples."""
    pos = np.zeros(n)
    k = np.arange(n)
    ramp = (k - onset) / dur
    inside = (ramp >= 0) & (ramp <= 1)
    pos[inside] = amp * 0.5 * (1 - np.cos(np.pi * ramp[inside]))
    pos[k > onset + dur] = amp
    return pos
```

and append:

```python
def test_sg_window_is_11_samples_at_1khz_and_5_at_500hz():
    assert sg_window_samples(1000.0, 11.0) == 11
    assert sg_window_samples(500.0, 11.0) == 5


def test_smooth_10deg_and_25deg_saccades_are_kept():
    """Peak ~520 deg/s (10 deg / 30 ms) and ~520 deg/s (25 deg / 75 ms): physiological."""
    n = 1000
    for amp, dur in ((10.0, 30), (25.0, 75)):
        x = _raised_cosine(n, amp, 400, dur) - amp / 2
        spd = speed_sg(x, np.zeros(n), sampling_rate_hz=SR)
        assert 400 < np.nanmax(spd) < 1000
        assert not speed_mask(spd, max_speed_deg_s=1000.0).any()


def test_instant_10deg_jump_exceeds_speed_limit():
    """A 1-ms 10 deg teleport (SG11 peak ~1360 deg/s) is not an eye movement."""
    x = np.zeros(1000)
    x[500:] = 10.0
    spd = speed_sg(x - 5.0, np.zeros(1000), sampling_rate_hz=SR)
    flagged = speed_mask(spd, max_speed_deg_s=1000.0)
    assert flagged[499] or flagged[500]
    assert not flagged[:480].any()
    assert not flagged[520:].any()


def test_single_sample_5deg_spike_is_below_the_sg_speed_limit():
    """Pinned limitation (open question Q2): SG11 attenuates a lone 1-sample spike to
    ~45*A deg/s, so spikes under ~22 deg are not speed-flagged. A 1-s TR median ignores
    one sample, so this does not reach the label."""
    x = np.zeros(1000)
    x[500] = 5.0
    spd = speed_sg(x, np.zeros(1000), sampling_rate_hz=SR)
    assert np.nanmax(spd) < 1000.0


def test_speed_is_nan_next_to_missing_and_never_flagged_there():
    x = np.zeros(200)
    x[100] = np.nan
    spd = speed_sg(x, np.zeros(200), sampling_rate_hz=SR)
    assert np.isnan(spd[95:106]).all()
    assert np.isfinite(spd[:95]).all()
    assert not speed_mask(spd, max_speed_deg_s=0.5).any()


def test_dmz_dilates_250ms_on_both_sides():
    m = np.zeros(3000, dtype=bool)
    m[1500] = True
    out = dmz(m, sampling_rate_hz=SR, dmz_ms=250.0)
    assert np.flatnonzero(out).tolist() == list(range(1250, 1751))
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_conservative.py -q`
Expected: collection error, `ImportError: cannot import name 'dmz' from 'hcpet.conservative'`.

- [ ] **Step 3: Implement.** Add to the imports of `src/hcpet/conservative.py`

```python
from scipy.ndimage import binary_dilation
from scipy.signal import savgol_filter
```

and append:

```python
def sg_window_samples(sampling_rate_hz: float, window_ms: float, polyorder: int = 2) -> int:
    """Odd Savitzky-Golay window length for ``window_ms`` (11 at 1 kHz, 5 at 500 Hz)."""
    w = round(window_ms * sampling_rate_hz / 1000.0)
    if w % 2 == 0:
        w -= 1
    return max(w, polyorder + 1 + polyorder % 2)


def speed_sg(
    x_dva: Float[Array, " n"],
    y_dva: Float[Array, " n"],
    *,
    sampling_rate_hz: float,
    window_ms: float = 11.0,
    polyorder: int = 2,
) -> Float[Array, " n"]:
    """2-D gaze speed (deg/s) from a Savitzky-Golay first derivative.

    A sample whose window touches a NaN gets NaN speed (it is never flagged; it lies
    within half a window of a removed sample, so the DMZ removes it anyway).
    """
    x = np.asarray(x_dva, dtype=np.float64)
    y = np.asarray(y_dva, dtype=np.float64)
    w = sg_window_samples(sampling_rate_hz, window_ms, polyorder)
    nan = ~(np.isfinite(x) & np.isfinite(y))
    if x.size < w:
        return np.full(x.size, np.nan)
    dt = 1.0 / sampling_rate_hz
    vx = savgol_filter(np.where(nan, 0.0, x), w, polyorder, deriv=1, delta=dt, mode="interp")
    vy = savgol_filter(np.where(nan, 0.0, y), w, polyorder, deriv=1, delta=dt, mode="interp")
    speed = np.hypot(vx, vy)
    touched = binary_dilation(nan, structure=np.ones(w, dtype=bool)) if nan.any() else nan
    speed[touched] = np.nan
    return speed


def speed_mask(speed_deg_s: Float[Array, " n"], *, max_speed_deg_s: float) -> Bool[Array, " n"]:
    """Samples faster than the physiological ceiling (NaN speed is never flagged)."""
    s = np.asarray(speed_deg_s, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.isfinite(s) & (s > max_speed_deg_s)


def dmz(mask: Bool[Array, " n"], *, sampling_rate_hz: float, dmz_ms: float) -> Bool[Array, " n"]:
    """Dilate a removal mask by ``dmz_ms`` on both sides (on a complete sample grid)."""
    m = np.asarray(mask, dtype=bool)
    pad = round(dmz_ms * sampling_rate_hz / 1000.0)
    if pad <= 0 or not m.any():
        return m.copy()
    return binary_dilation(m, structure=np.ones(2 * pad + 1, dtype=bool))
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_conservative.py -q`
Expected: `11 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/conservative.py tests/test_conservative.py
git commit -m "feat(conservative): 2-D Savitzky-Golay speed limit and symmetric DMZ"
```

---

## Task 4: The whole-recording conservative clean

**Files:**
- Modify: `src/hcpet/conservative.py` (imports; append `ConservativeTrace`, `clean_conservative`)
- Test: `tests/test_conservative.py` (imports, helpers, 5 tests)

**Interfaces:**
- Consumes: `ConservativeParams` (Task 1), `ScreenGeometry.pix2dva`, `hcpet.quality.blink_mask_from_intervals(time_ms, intervals, pad_before_ms, pad_after_ms)`, `hcpet.quality.flag_biomech_implausible(x, y, *, sampling_rate_hz, params=None)`, Tasks 2–3
- Produces: `ConservativeTrace` (frozen dataclass: `time_ms, x_dva, y_dva, missing, edge, blink, speed, flicker, removed`; property `removed_fraction`); `clean_conservative(time_ms, x_px, y_px, pupil, *, sampling_rate_hz, geometry, blink_intervals, params=None) -> ConservativeTrace`

- [ ] **Step 1: Write the failing tests.** Replace the import block of `tests/test_conservative.py` with

```python
import numpy as np
import pytest

from hcpet.config import ConservativeParams
from hcpet.conservative import (
    clean_conservative,
    dmz,
    edge_mask_px,
    missing_mask,
    reindex_to_grid,
    sg_window_samples,
    speed_mask,
    speed_sg,
)
from hcpet.eyelink import hcp_geometry
```

below `SR = 1000.0` add

```python
GEOM = hcp_geometry(1024, 768)  # linear model, 48 px/deg, centre = (512, 384) px
```

below `_raised_cosine` add

```python
def _px(x_dva: np.ndarray, y_dva: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return GEOM.dva2pix(x_dva, y_dva)


def _fixation(n: int, x_dva: float = 1.0, y_dva: float = -1.0):
    xp, yp = _px(np.full(n, x_dva), np.full(n, y_dva))
    return np.arange(n, dtype=float), xp, yp, np.full(n, 900.0)
```

and append:

```python
def test_clean_blink_plus_dmz_and_no_interpolation():
    t, xp, yp, p = _fixation(4000)
    xp[2000:2100] = np.nan  # tracker loss inside the blink
    p[2000:2100] = 0.0
    tr = clean_conservative(
        t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[(2000.0, 2099.0)]
    )
    assert np.flatnonzero(tr.removed).tolist() == list(range(1750, 2350))
    assert np.isnan(tr.x_dva[1750:2350]).all()  # NaN stays NaN: nothing interpolated
    assert np.allclose(tr.x_dva[:1750], 1.0)
    assert np.allclose(tr.y_dva[2350:], -1.0)
    assert tr.blink[2000:2100].all()
    assert tr.missing[2000:2100].all()


def test_clean_edge_samples_removed_with_dmz():
    t, xp, yp, p = _fixation(3000)
    xp[1500] = 1023.0  # on the right edge
    tr = clean_conservative(t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[])
    assert tr.edge[1500]
    assert np.flatnonzero(tr.removed).tolist() == list(range(1250, 1751))


def test_clean_jump_removed_with_dmz_but_smooth_saccade_kept():
    n = 4000
    x = _raised_cosine(n, 10.0, 800, 30) - 5.0  # real saccade at 0.8 s
    x[3000:3040] -= 8.0  # 40-ms 8 deg teleport artefact at 3.0 s (stays on screen)
    xp, yp = _px(x, np.zeros(n))
    t, p = np.arange(n, dtype=float), np.full(n, 900.0)
    tr = clean_conservative(t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[])
    assert not tr.removed[:2500].any()
    assert tr.speed[2995:3045].any()
    assert tr.removed[2750:3290].all()


def test_flicker_is_diagnostic_unless_opted_in():
    n = 3000
    k = np.arange(n)
    y = np.where((k > 1000) & (k < 1300), 0.5 * np.sin(2 * np.pi * 50 * k / SR), 0.0)
    xp, yp = _px(np.zeros(n), y)
    t, p = k.astype(float), np.full(n, 900.0)
    default = clean_conservative(
        t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[]
    )
    assert default.flicker.any()
    assert not default.removed.any()
    opted = clean_conservative(
        t,
        xp,
        yp,
        p,
        sampling_rate_hz=SR,
        geometry=GEOM,
        blink_intervals=[],
        params=ConservativeParams(flicker_mask=True),
    )
    assert opted.removed.any()


def test_absent_rows_are_missing_and_dilated():
    t, xp, yp, p = _fixation(3000)
    keep = np.ones(3000, dtype=bool)
    keep[1500:1510] = False  # the file has no rows here
    tr = clean_conservative(
        t[keep], xp[keep], yp[keep], p[keep], sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[]
    )
    assert tr.time_ms.size == 3000
    assert tr.missing[1500:1510].all()
    assert np.flatnonzero(tr.removed).tolist() == list(range(1250, 1760))
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_conservative.py -q`
Expected: collection error, `ImportError: cannot import name 'clean_conservative' from 'hcpet.conservative'`.

- [ ] **Step 3: Implement.** The import block of `src/hcpet/conservative.py` becomes

```python
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float
from numpy import ndarray as Array
from scipy.ndimage import binary_dilation
from scipy.signal import savgol_filter

from hcpet.config import ConservativeParams
from hcpet.geometry import ScreenGeometry
from hcpet.quality import blink_mask_from_intervals, flag_biomech_implausible
```

and append:

```python
@dataclass(frozen=True, slots=True)
class ConservativeTrace:
    """One run, on a complete sample grid, after the conservative clean.

    ``x_dva``/``y_dva`` are screen-centred dva (+y up), *not* recentred, NaN wherever
    ``removed``. The reason masks are pre-DMZ and may overlap; ``flicker`` is a
    diagnostic and only enters ``removed`` when ``ConservativeParams.flicker_mask``.
    """

    time_ms: Float[Array, " n"]
    x_dva: Float[Array, " n"]
    y_dva: Float[Array, " n"]
    missing: Bool[Array, " n"]
    edge: Bool[Array, " n"]
    blink: Bool[Array, " n"]
    speed: Bool[Array, " n"]
    flicker: Bool[Array, " n"]
    removed: Bool[Array, " n"]

    @property
    def removed_fraction(self) -> float:
        return float(self.removed.mean()) if self.removed.size else 0.0


def clean_conservative(
    time_ms: Float[Array, " n"],
    x_px: Float[Array, " n"],
    y_px: Float[Array, " n"],
    pupil: Float[Array, " n"],
    *,
    sampling_rate_hz: float,
    geometry: ScreenGeometry,
    blink_intervals: list[tuple[float, float]],
    params: ConservativeParams | None = None,
) -> ConservativeTrace:
    """The PI's conservative clean of one whole recording (before any TR crop).

    missing | edge | blink -> NaN; 2-D SG speed on the survivors; union | speed
    (| flicker if opted in) -> +-DMZ -> NaN. No interpolation, no recentring.
    """
    params = params or ConservativeParams()
    sr = float(sampling_rate_hz)
    t, cols = reindex_to_grid(time_ms, {"x": x_px, "y": y_px, "p": pupil}, sampling_rate_hz=sr)
    x, y, p = cols["x"], cols["y"], cols["p"]
    missing = missing_mask(x, y, p)
    edge = (
        edge_mask_px(
            x,
            y,
            width_px=geometry.width_px,
            height_px=geometry.height_px,
            inclusive=params.edge_inclusive,
        )
        & ~missing
    )
    blink = blink_mask_from_intervals(t, blink_intervals, 0.0, 0.0)
    bad = missing | edge | blink
    x_dva, y_dva = geometry.pix2dva(x, y)
    x_dva = np.where(bad, np.nan, x_dva)
    y_dva = np.where(bad, np.nan, y_dva)
    speed = speed_mask(
        speed_sg(x_dva, y_dva, sampling_rate_hz=sr, window_ms=params.speed_window_ms),
        max_speed_deg_s=params.max_speed_deg_s,
    )
    flicker = flag_biomech_implausible(x_dva, y_dva, sampling_rate_hz=sr) & ~bad
    union = bad | speed | (flicker if params.flicker_mask else np.zeros_like(bad))
    removed = dmz(union, sampling_rate_hz=sr, dmz_ms=params.dmz_ms)
    return ConservativeTrace(
        time_ms=t,
        x_dva=np.where(removed, np.nan, x_dva),
        y_dva=np.where(removed, np.nan, y_dva),
        missing=missing,
        edge=edge,
        blink=blink,
        speed=speed,
        flicker=flicker,
        removed=removed,
    )
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_conservative.py -q && uv run ty check src`
Expected: `16 passed`; ty clean. No `RuntimeWarning` (the suite turns warnings into errors).

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/conservative.py tests/test_conservative.py
git commit -m "feat(conservative): whole-recording clean (missing|edge|blink|speed, ±250 ms, no interpolation)"
```

---

## Task 5: TR resampling with the 50 %-of-nominal rule, and per-run centring

**Files:**
- Modify: `src/hcpet/conservative.py` (`Int` import; append TR section)
- Test: `tests/test_conservative.py` (imports; 10 tests)

**Interfaces:**
- Consumes: Task 4
- Produces: `nominal_samples(sampling_rate_hz, tr_s=1.0) -> int`; `tr_windows(time_ms, tr_onsets_ms, *, tr_ms=1000.0) -> int[n_tr, 2]` (TR k = `[onset_k, min(onset_{k+1}, onset_k + tr_ms))`); `tr_count(mask, windows) -> int[n_tr]`; `to_tr_grid_strict(x, y, windows, *, nominal, min_valid_fraction=0.5) -> (path[n_tr, 2], valid_fraction[n_tr])`; `center_run(path) -> (centred[n_tr, 2], offset[2])`

- [ ] **Step 1: Write the failing tests.** Extend the `hcpet.conservative` import to

```python
from hcpet.conservative import (
    center_run,
    clean_conservative,
    dmz,
    edge_mask_px,
    missing_mask,
    nominal_samples,
    reindex_to_grid,
    sg_window_samples,
    speed_mask,
    speed_sg,
    to_tr_grid_strict,
    tr_count,
    tr_windows,
)
```

and append:

```python
def test_tr_windows_cap_each_tr_at_one_second():
    t = np.arange(0.0, 5000.0)
    w = tr_windows(t, np.array([100.0, 1100.0, 3100.0]), tr_ms=1000.0)
    # TR1 marker is followed by a 2-s gap (dropped marker): capped at 1 s.
    # The last TR is capped at onset + 1 s rather than running to the end of the file.
    assert w.tolist() == [[100, 1100], [1100, 2100], [3100, 4100]]


@pytest.mark.parametrize(("n_valid", "kept"), [(499, False), (500, True), (501, True)])
def test_to_tr_grid_strict_50_percent_boundary(n_valid, kept):
    x = np.full(1000, np.nan)
    x[:n_valid] = 2.0
    path, vf = to_tr_grid_strict(x, x.copy(), np.array([[0, 1000]]), nominal=1000)
    assert np.isfinite(path[0]).all() == kept
    assert vf[0] == pytest.approx(n_valid / 1000)
    if kept:
        assert path[0].tolist() == [2.0, 2.0]


def test_to_tr_grid_strict_counts_absent_rows_against_nominal():
    """400 rows present and all valid is still only 40% of a 1-s TR at 1 kHz."""
    t = np.arange(400.0)
    w = tr_windows(t, np.array([0.0]), tr_ms=1000.0)
    path, vf = to_tr_grid_strict(np.ones(400), np.ones(400), w, nominal=1000)
    assert np.isnan(path[0]).all()
    assert vf[0] == pytest.approx(0.4)


def test_to_tr_grid_strict_uses_the_median_of_valid_samples():
    x = np.concatenate([np.full(600, 1.0), np.full(300, 5.0), np.full(100, np.nan)])
    path, _ = to_tr_grid_strict(x, -x, np.array([[0, 1000]]), nominal=1000)
    assert path[0].tolist() == [1.0, -1.0]


def test_500hz_gives_the_same_tr_path_as_1khz():
    """Rate-agnostic: identical gaze sampled at 500 Hz and 1 kHz -> same TR values."""
    n_ms = 5000
    t1 = np.arange(n_ms, dtype=float)
    x1 = np.sin(2 * np.pi * t1 / 2000.0)
    p1 = np.full(n_ms, 900.0)
    p1[2000:2050] = 0.0  # 50-ms loss
    out = {}
    for sr, step in ((1000.0, 1), (500.0, 2)):
        t = t1[::step]
        xp, yp = _px(x1[::step], np.zeros(t.size))
        tr = clean_conservative(
            t, xp, yp, p1[::step], sampling_rate_hz=sr, geometry=GEOM, blink_intervals=[]
        )
        w = tr_windows(tr.time_ms, np.arange(0.0, 5000.0, 1000.0), tr_ms=1000.0)
        out[sr], _ = to_tr_grid_strict(tr.x_dva, tr.y_dva, w, nominal=nominal_samples(sr))
    assert np.array_equal(np.isnan(out[1000.0]), np.isnan(out[500.0]))
    ok = np.isfinite(out[1000.0])
    assert np.allclose(out[1000.0][ok], out[500.0][ok], atol=0.01)


def test_dmz_reaches_across_tr0_from_pre_tr0_loss():
    """Loss in the 94 s before TRIALID 1 must still remove the start of TR 0."""
    t, xp, yp, p = _fixation(3000)
    p[900:1000] = 0.0  # loss just before the first marker at t = 1000 ms
    tr = clean_conservative(t, xp, yp, p, sampling_rate_hz=SR, geometry=GEOM, blink_intervals=[])
    w = tr_windows(tr.time_ms, np.array([1000.0, 2000.0]), tr_ms=1000.0)
    removed = tr_count(tr.removed, w)
    assert removed.tolist() == [250, 0]


def test_center_run_subtracts_the_median_of_finite_trs():
    path = np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan], [5.0, 6.0]])
    centred, off = center_run(path)
    assert off.tolist() == [3.0, 4.0]
    assert centred[0].tolist() == [-2.0, -2.0]
    assert np.isnan(centred[2]).all()


def test_center_run_all_nan_is_returned_unchanged():
    centred, off = center_run(np.full((3, 2), np.nan))
    assert np.isnan(centred).all()
    assert np.isnan(off).all()
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_conservative.py -q`
Expected: collection error, `ImportError: cannot import name 'center_run' from 'hcpet.conservative'`.

- [ ] **Step 3: Implement.** Change the jaxtyping import to `from jaxtyping import Bool, Float, Int` and append:

```python
# --- TR level ----------------------------------------------------------------------


def nominal_samples(sampling_rate_hz: float, tr_s: float = 1.0) -> int:
    """Samples a full TR should hold (1000 at 1 kHz, 500 at 500 Hz)."""
    return round(sampling_rate_hz * tr_s)


def tr_windows(
    time_ms: Float[Array, " n"],
    tr_onsets_ms: Float[Array, " n_tr"],
    *,
    tr_ms: float = 1000.0,
) -> Int[Array, "n_tr 2"]:
    """Half-open sample index windows ``[i0, i1)`` per TR.

    TR k spans ``[onset_k, min(onset_{k+1}, onset_k + tr_ms))``: the scanner marker opens
    it and it never exceeds one TR, so the last TR cannot swallow the recording tail and
    a dropped marker cannot merge two TRs.
    """
    t = np.asarray(time_ms, dtype=np.float64)
    on = np.asarray(tr_onsets_ms, dtype=np.float64)
    nxt = np.append(on[1:], np.inf)
    end = np.minimum(nxt, on + tr_ms)
    i0 = np.searchsorted(t, on, side="left")
    i1 = np.searchsorted(t, end, side="left")
    return np.stack([i0, i1], axis=1).astype(np.int64)


def tr_count(mask: Bool[Array, " n"], windows: Int[Array, "n_tr 2"]) -> Int[Array, " n_tr"]:
    """Number of ``True`` samples inside each TR window."""
    c = np.concatenate([[0], np.cumsum(np.asarray(mask, dtype=bool), dtype=np.int64)])
    return c[windows[:, 1]] - c[windows[:, 0]]


def to_tr_grid_strict(
    x: Float[Array, " n"],
    y: Float[Array, " n"],
    windows: Int[Array, "n_tr 2"],
    *,
    nominal: int,
    min_valid_fraction: float = 0.5,
) -> tuple[Float[Array, "n_tr 2"], Float[Array, " n_tr"]]:
    """Per-TR median gaze, NaN unless ``n_valid >= min_valid_fraction * nominal``.

    The denominator is the *nominal* sample count, so rows the tracker never wrote count
    as invalid. Returns ``(path, valid_fraction)``; ``valid_fraction`` is clipped to 1.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(ya)
    n_valid = tr_count(valid, windows)
    path = np.full((windows.shape[0], 2), np.nan)
    for k in np.flatnonzero(n_valid >= min_valid_fraction * nominal):
        i0, i1 = windows[k]
        v = valid[i0:i1]
        path[k, 0] = np.median(xa[i0:i1][v])
        path[k, 1] = np.median(ya[i0:i1][v])
    return path, np.minimum(n_valid / nominal, 1.0)


def center_run(path: Float[Array, "n_tr 2"]) -> tuple[Float[Array, "n_tr 2"], Float[Array, " 2"]]:
    """Subtract the run's per-axis median over finite TRs. Returns ``(centred, offset)``."""
    p = np.asarray(path, dtype=np.float64)
    ok = np.all(np.isfinite(p), axis=1)
    if not ok.any():
        return p.copy(), np.full(2, np.nan)
    offset = np.median(p[ok], axis=0)
    return p - offset, offset
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_conservative.py -q`
Expected: `26 passed` (the boundary test is parametrized 499 / 500 / 501).

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/conservative.py tests/test_conservative.py
git commit -m "feat(conservative): strict TR grid (>=50% of nominal samples) and run centring"
```

---

## Task 6: Group median, label replication, detrend ablation

**Files:**
- Modify: `src/hcpet/conservative.py` (`import warnings`; append)
- Test: `tests/test_conservative.py` (imports; 3 tests)

**Interfaces:**
- Consumes: Task 5 (`replicate_label` is used by Phase 2; it lives here with the other pure path functions)
- Produces: `GroupMedian` (frozen dataclass: `median[n_tr, 2]`, `n_contrib[n_tr]`, `mad[n_tr, 2]`); `group_median_path(stack[n_sub, n_tr, 2], *, min_contrib) -> GroupMedian`; `replicate_label(path[n_tr, 2], *, subtr_samples=10) -> float32[n_tr, 10, 2]`; `linear_detrend_finite(path) -> path`

- [ ] **Step 1: Write the failing tests.** Add `group_median_path`, `linear_detrend_finite`, `replicate_label` to the `hcpet.conservative` import (alphabetical) and append:

```python
def test_linear_detrend_finite_removes_a_ramp():
    t = np.arange(10, dtype=float)
    path = np.column_stack([2 * t + 1, -t])
    path[4] = np.nan
    out = linear_detrend_finite(path)
    ok = np.isfinite(out).all(axis=1)
    assert np.allclose(out[ok], 0.0)


def test_group_median_handles_all_nan_trs_and_min_contrib():
    rng = np.random.default_rng(0)
    stack = rng.normal(size=(12, 5, 2))
    stack[:, 0] = np.nan  # nobody at TR 0
    stack[3:, 1] = np.nan  # only 3 subjects at TR 1
    stack[0, 2, 0] = np.nan  # a half-NaN sample does not count for either axis
    gm = group_median_path(stack, min_contrib=10)
    assert gm.n_contrib.tolist() == [0, 3, 11, 12, 12]
    assert np.isnan(gm.median[:2]).all()
    assert np.isnan(gm.mad[:2]).all()
    assert gm.median[2, 1] == pytest.approx(np.median(stack[1:, 2, 1]))
    assert gm.median[3].tolist() == pytest.approx(np.median(stack[:, 3], axis=0).tolist())


def test_replicate_label_has_no_partial_nan_tr():
    path = np.array([[1.0, 2.0], [np.nan, 3.0], [np.nan, np.nan]])
    lab = replicate_label(path, subtr_samples=10)
    assert lab.shape == (3, 10, 2)
    assert lab.dtype == np.float32
    assert (lab[0] == np.array([1.0, 2.0], dtype=np.float32)).all()
    assert np.isnan(lab[1]).all()  # the half-NaN TR is dropped whole
    assert np.isnan(lab[2]).all()
    per_tr_any = np.isnan(lab).any(axis=(1, 2))
    per_tr_all = np.isnan(lab).all(axis=(1, 2))
    assert (per_tr_any == per_tr_all).all()
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_conservative.py -q`
Expected: collection error, `ImportError: cannot import name 'group_median_path' from 'hcpet.conservative'`.

- [ ] **Step 3: Implement.** Add `import warnings` as the first import of `src/hcpet/conservative.py` and append:

```python
# --- across subjects ---------------------------------------------------------------


def _nanmedian_quiet(a: Float[Array, "..."], axis: int) -> Float[Array, "..."]:
    """``np.nanmedian`` without the all-NaN-slice RuntimeWarning (an expected case here)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


@dataclass(frozen=True, slots=True)
class GroupMedian:
    """Across-subject per-TR median path, with its support and spread."""

    median: Float[Array, "n_tr 2"]
    n_contrib: Int[Array, " n_tr"]
    mad: Float[Array, "n_tr 2"]


def group_median_path(stack: Float[Array, "n_sub n_tr 2"], *, min_contrib: int) -> GroupMedian:
    """Marginal per-axis nanmedian across subjects; NaN where < ``min_contrib`` contribute.

    A subject contributes to a TR only if both axes are finite there. ``mad`` is the
    per-axis median absolute deviation about the median.
    """
    s = np.asarray(stack, dtype=np.float64)
    ok = np.all(np.isfinite(s), axis=2)
    s = np.where(ok[..., None], s, np.nan)
    n = ok.sum(axis=0).astype(np.int64)
    med = _nanmedian_quiet(s, axis=0)
    mad = _nanmedian_quiet(np.abs(s - med[None]), axis=0)
    low = n < min_contrib
    med[low] = np.nan
    mad[low] = np.nan
    return GroupMedian(median=med, n_contrib=n, mad=mad)


def replicate_label(
    path: Float[Array, "n_tr 2"], *, subtr_samples: int = 10
) -> Float[Array, "n_tr subtr 2"]:
    """deepMReye label ``[n_TR, subtr, 2]`` float32: each TR value in every sub-TR slot.

    A TR with either axis NaN becomes all-NaN, so deepMReye drops it whole.
    """
    p = np.asarray(path, dtype=np.float64).copy()
    p[~np.all(np.isfinite(p), axis=1)] = np.nan
    return np.repeat(p[:, None, :], subtr_samples, axis=1).astype(np.float32)


def linear_detrend_finite(path: Float[Array, "n_tr 2"]) -> Float[Array, "n_tr 2"]:
    """Remove a per-axis least-squares line fitted on finite TRs (detrend ablation only)."""
    p = np.asarray(path, dtype=np.float64).copy()
    ok = np.all(np.isfinite(p), axis=1)
    if ok.sum() < 2:
        return p
    t = np.arange(p.shape[0], dtype=np.float64)
    for a in range(2):
        slope, icept = np.polyfit(t[ok], p[ok, a], 1)
        p[:, a] -= slope * t + icept
    return p
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_conservative.py -q && uv run ty check src && uv run ruff check`
Expected: `29 passed`; ty and ruff clean.

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/conservative.py tests/test_conservative.py
git commit -m "feat(conservative): group nanmedian with support floor, replicated [n_TR,10,2] label"
```

---

## Task 7: HCP wrapper `clean_conservative_run` + a real-format synthetic `.asc`

**Files:**
- Modify: `tests/conftest.py` (append fixture), `tests/test_io.py` (imports + 1 test), `src/hcpet/eyelink.py` (imports; append), `tests/test_eyelink.py` (imports + 2 tests)

**Interfaces:**
- Consumes: `hcpet.io.read_asc(path, *, trialid=True) -> AscRecording` (`samples`: `time_ms`, `x_px`, `y_px`, `pupil`, `tr` (str, forward-filled, null before TRIALID 1); `events`; `header: AscHeader`), `hcp_geometry(header_width_px, header_height_px)`, `_blink_intervals(events)`, `AlignmentError`, Tasks 1–6
- Produces: `ConservativeRun` (frozen dataclass: `per_tr: pl.DataFrame`, `qa: dict`); `trialid_onsets(samples) -> (trialid int[k], onset_ms float[k])`; `clean_conservative_run(asc_path, *, n_tr, params=None, tr_s=1.0) -> ConservativeRun`. `per_tr` columns: `tr` (Int32), `gaze_x_dva`, `gaze_y_dva`, `gaze_x_dva_c`, `gaze_y_dva_c`, `valid_fraction`, `missing_fraction`, `edge_fraction`, `blink_fraction`, `speed_fraction`, `dmz_fraction`, `flicker_fraction` (NaN stored as null). `qa` keys: `asc, sampling_rate_hz, width_px, height_px, n_markers, median_tr_ms, clock_ok, markers_ok, usable, removed_fraction_in_tr, frac_tr_valid, offset_x_dva, offset_y_dva`.

- [ ] **Step 1: Add the fixture and pin the parser (characterisation test).** Append to `tests/conftest.py`:

```python
_ASC_HEADER = [
    "** CONVERTED FROM synth.edf",
    "** DATE: Wed Jun 12 10:00:00 2013",
    "** TYPE: EDF_FILE BINARY EVENT SAMPLE TAGGED",
    "** VERSION: EYELINK II 1",
    "** SOURCE: EYELINK CL",
    "** EYELINK II CL v4.594 Jul  6 2012",
    "**",
    "MSG\t1000 DISPLAY_COORDS 0 0 1024 768",
    "MSG\t1000 RECCFG CR 1000 2 1 L",
    "MSG\t1000 ELCLCFG TOWER",
    "MSG\t1000 GAZE_COORDS 0.00 0.00 1023.00 767.00",
    "START\t1000\tLEFT\tSAMPLES\tEVENTS",
    "PRESCALER\t1",
    "VPRESCALER\t1",
    "PUPIL\tAREA",
    "EVENTS\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2",
    "SAMPLES\tGAZE\tLEFT\tRATE\t1000.00\tTRACKING\tCR\tFILTER\t2",
]


@pytest.fixture
def synthetic_hcp_asc(tmp_path):
    """A 3.5-s HCP-style monocular 1 kHz ``.asc`` (layout copied from a real HCP header).

    Recording 1000..4499 ms; ``TRIALID k`` at 1100 + 1000(k-1) ms, k = 1..4. Fixation at
    (560, 336) px = (+1, +1) dva. Loss written as ``.`` with pupil 0.0 at 1050..1059
    (before TRIALID 1) and in a blink 2500..2599 (with SBLINK/EBLINK); one ``0.0 0.0``
    sample at 3600. Messages are interleaved in time order, as in real files.
    """
    lines = list(_ASC_HEADER)
    for t in range(1000, 4500):
        if t >= 1100 and (t - 1100) % 1000 == 0:
            lines.append(f"MSG\t{t} TRIALID {(t - 1100) // 1000 + 1}")
        if t == 2500:
            lines.append("SBLINK L 2500")
        if 1050 <= t < 1060 or 2500 <= t < 2600:
            lines.append(f"{t}\t   .\t   .\t    0.0\t...")
        elif t == 3600:
            lines.append(f"{t}\t   0.0\t   0.0\t 5000.0\t...")
        else:
            lines.append(f"{t}\t  560.0\t  336.0\t 5000.0\t...")
        if t == 2599:
            lines.append("EBLINK L 2500\t2599\t100")
    lines.append("END\t4500 \tSAMPLES\tEVENTS\tRES\t 38.0\t 38.0")
    path = tmp_path / "synth_7T_MOV1_eyetrack.asc"
    path.write_text("\n".join(lines) + "\n")
    return path
```

In `tests/test_io.py` replace the import line with

```python
import numpy as np

from hcpet.io import detect_asc_header, read_asc
```

and append:

```python
def test_read_asc_lost_samples_are_nan_with_pupil_zero(synthetic_hcp_asc):
    """EyeLink writes lost gaze as '.', pupil 0.0: x/y must arrive as missing, not 0."""
    rec = read_asc(synthetic_hcp_asc, trialid=True)
    s = rec.samples
    lost = s.filter(s["time_ms"].is_between(2500, 2599))
    assert lost.height == 100
    assert np.isnan(lost["x_px"].to_numpy()).all()
    assert np.isnan(lost["y_px"].to_numpy()).all()
    assert (lost["pupil"].to_numpy() == 0.0).all()
    zero = s.filter(s["time_ms"] == 3600)
    assert (zero["x_px"].item(), zero["y_px"].item()) == (0.0, 0.0)
    assert s.filter(s["time_ms"] == 1099)["tr"].item() is None
    assert s.filter(s["time_ms"] == 1100)["tr"].item() == "1"
    blinks = rec.events.filter(rec.events["name"] == "blink_eyelink")
    assert blinks.select("onset", "offset").rows() == [(2500, 2599)]
```

Run: `uv run pytest tests/test_io.py -q`
Expected: `3 passed`. This test pins existing pymovements behaviour (it passes before any new code); if it fails, stop and report — the missing-sample encoding would differ from the design's assumption.

- [ ] **Step 2: Write the failing wrapper tests.** In `tests/test_eyelink.py` replace the import block with

```python
import numpy as np
import polars as pl
import pytest

from hcpet.config import QaThresholds, load_qa_config
from hcpet.eyelink import (
    UsabilityTier,
    _blink_intervals,
    clean_conservative_run,
    compute_qa,
    hcp_geometry,
    to_tr_grid,
)
```

and append:

```python
def test_clean_conservative_run_on_synthetic_asc(synthetic_hcp_asc):
    """TR0 keeps 79% (pre-TR0 loss + DMZ eats 210 ms); TR1 loses its blink +-250 ms;
    TR2 loses 501 samples around a 0/0 sample (49.9% valid -> NaN); TR3 has only 400 rows."""
    run = clean_conservative_run(synthetic_hcp_asc, n_tr=4)
    t = run.per_tr
    assert t["tr"].dtype == pl.Int32
    assert t["valid_fraction"].to_list() == pytest.approx([0.79, 0.4, 0.499, 0.4])
    assert t["gaze_x_dva"].to_list()[0] == pytest.approx(1.0)
    assert t["gaze_y_dva"].to_list()[0] == pytest.approx(1.0)
    assert t["gaze_x_dva"].null_count() == 3
    assert t["gaze_x_dva_c"].to_list()[0] == pytest.approx(0.0)
    assert t["blink_fraction"].to_list() == pytest.approx([0.0, 0.1, 0.0, 0.0])
    assert t["missing_fraction"].to_list() == pytest.approx([0.0, 0.1, 0.001, 0.0])
    assert t["dmz_fraction"].to_list()[1] == pytest.approx(0.5)
    assert run.qa["sampling_rate_hz"] == 1000.0
    assert (run.qa["width_px"], run.qa["height_px"]) == (1024, 768)
    assert run.qa["n_markers"] == 4
    assert run.qa["clock_ok"] is True
    assert run.qa["usable"] is True
    assert run.qa["frac_tr_valid"] == pytest.approx(0.25)
    assert np.isfinite(run.qa["offset_x_dva"])


def test_clean_conservative_run_flags_missing_markers(synthetic_hcp_asc):
    run = clean_conservative_run(synthetic_hcp_asc, n_tr=6)
    assert run.qa["n_markers"] == 4
    assert run.qa["markers_ok"] is False
    assert run.qa["usable"] is False
    assert run.per_tr["gaze_x_dva"].to_list()[4:] == [None, None]
```

- [ ] **Step 3: Run them to see them fail**

Run: `uv run pytest tests/test_eyelink.py -q`
Expected: collection error, `ImportError: cannot import name 'clean_conservative_run' from 'hcpet.eyelink'`.

- [ ] **Step 4: Implement.** In `src/hcpet/eyelink.py` replace `from hcpet.config import QaThresholds` with

```python
from hcpet.config import ConservativeParams, QaThresholds
from hcpet.conservative import (
    center_run,
    clean_conservative,
    nominal_samples,
    to_tr_grid_strict,
    tr_count,
    tr_windows,
)
```

and append at the end of the file:

```python
# --- conservative clean for group-median training (docs/stageB_groupmedian.md) ------


@dataclass(frozen=True, slots=True)
class ConservativeRun:
    """One HCP run after the conservative clean: the per-TR table and run-level QA.

    ``per_tr`` columns: ``tr`` (Int32), ``gaze_x_dva``/``gaze_y_dva`` (uncentred),
    ``gaze_x_dva_c``/``gaze_y_dva_c`` (run-median centred), ``valid_fraction`` (of the
    nominal samples) and the per-reason fractions ``missing``/``edge``/``blink``/
    ``speed``/``dmz``/``flicker`` (``dmz`` = removed only by the dilation).
    """

    per_tr: pl.DataFrame
    qa: dict[str, float | int | bool | str]


def trialid_onsets(samples: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """``(trialid, onset_ms)`` per ``TRIALID`` marker, sorted by trialid (1-based)."""
    onsets = (
        samples.with_columns(pl.col("tr").cast(pl.Int64, strict=False).alias("trialid"))
        .drop_nulls("trialid")
        .group_by("trialid")
        .agg(pl.col("time_ms").min().alias("onset_ms"))
        .sort("trialid")
    )
    return (
        onsets["trialid"].to_numpy().astype(np.int64),
        onsets["onset_ms"].to_numpy().astype(np.float64),
    )


def clean_conservative_run(
    asc_path: Path,
    *,
    n_tr: int,
    params: ConservativeParams | None = None,
    tr_s: float = 1.0,
) -> ConservativeRun:
    """Parse one HCP ``.asc``, clean the WHOLE recording conservatively, then bin to TRs.

    Masking happens before the TR crop, so the DMZ sees loss before TR 0. Geometry comes
    from this file's ``DISPLAY_COORDS``. TR k (0-based) opens at ``TRIALID k+1``; a TR
    whose marker is absent is all-NaN. ``qa["usable"]`` is ``clock_ok and markers_ok``.

    Raises
    ------
    AlignmentError
        If the file has no ``TRIALID`` marker or a sampling rate other than 500/1000 Hz.
    """
    params = params or ConservativeParams()
    asc_path = Path(asc_path)
    rec = read_asc(asc_path, trialid=True)
    s = rec.samples
    if "tr" not in s.columns or s["tr"].drop_nulls().is_empty():
        raise AlignmentError(f"no TRIALID markers in {asc_path}")
    sr = float(rec.header.sampling_rate_hz or 0.0)
    if sr not in (500.0, 1000.0):
        raise AlignmentError(f"unexpected sampling rate {sr} Hz in {asc_path}")

    trialid, onset_ms = trialid_onsets(s)
    median_tr_ms = float(np.median(np.diff(onset_ms))) if onset_ms.size > 1 else float("nan")
    clock_ok = bool(abs(median_tr_ms - 1000.0 * tr_s) <= params.clock_tol_ms)
    present = (trialid >= 1) & (trialid <= n_tr)
    n_markers = int(present.sum())
    markers_ok = n_markers == n_tr

    geom = hcp_geometry(rec.header.display_width_px, rec.header.display_height_px)
    trace = clean_conservative(
        s["time_ms"].to_numpy(),
        s["x_px"].to_numpy(),
        s["y_px"].to_numpy(),
        s["pupil"].to_numpy(),
        sampling_rate_hz=sr,
        geometry=geom,
        blink_intervals=_blink_intervals(rec.events),
        params=params,
    )
    nominal = nominal_samples(sr, tr_s)
    windows = np.zeros((n_tr, 2), dtype=np.int64)
    windows[trialid[present] - 1] = tr_windows(
        trace.time_ms, onset_ms[present], tr_ms=1000.0 * tr_s
    )
    path, valid_fraction = to_tr_grid_strict(
        trace.x_dva,
        trace.y_dva,
        windows,
        nominal=nominal,
        min_valid_fraction=params.min_valid_fraction,
    )
    centred, offset = center_run(path)
    union = trace.missing | trace.edge | trace.blink | trace.speed
    if params.flicker_mask:
        union = union | trace.flicker

    def frac(mask: np.ndarray) -> np.ndarray:
        return tr_count(mask, windows) / nominal

    per_tr = pl.DataFrame(
        {
            "tr": np.arange(n_tr),
            "gaze_x_dva": path[:, 0],
            "gaze_y_dva": path[:, 1],
            "gaze_x_dva_c": centred[:, 0],
            "gaze_y_dva_c": centred[:, 1],
            "valid_fraction": valid_fraction,
            "missing_fraction": frac(trace.missing),
            "edge_fraction": frac(trace.edge),
            "blink_fraction": frac(trace.blink),
            "speed_fraction": frac(trace.speed),
            "dmz_fraction": frac(trace.removed & ~union),
            "flicker_fraction": frac(trace.flicker),
        },
        schema_overrides={"tr": pl.Int32},
    ).with_columns(pl.col(pl.Float64).fill_nan(None))
    in_tr = tr_count(np.ones(trace.removed.size, dtype=bool), windows).sum()
    qa: dict[str, float | int | bool | str] = {
        "asc": asc_path.name,
        "sampling_rate_hz": sr,
        "width_px": geom.width_px,
        "height_px": geom.height_px,
        "n_markers": n_markers,
        "median_tr_ms": median_tr_ms,
        "clock_ok": clock_ok,
        "markers_ok": markers_ok,
        "usable": clock_ok and markers_ok,
        "removed_fraction_in_tr": float(tr_count(trace.removed, windows).sum() / max(in_tr, 1)),
        "frac_tr_valid": float(np.all(np.isfinite(path), axis=1).mean()),
        "offset_x_dva": float(offset[0]),
        "offset_y_dva": float(offset[1]),
    }
    return ConservativeRun(per_tr=per_tr, qa=qa)
```

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/test_eyelink.py tests/test_io.py tests/test_conservative.py -q && uv run ty check src`
Expected: all pass (`test_eyelink.py` gains 2). The fixture's expected per-TR valid fractions are exact: 0.79 (pre-TR0 loss + DMZ removes 210 ms of TR 0), 0.4 (blink ± 250 ms), 0.499 (a `0.0 0.0` sample ± 250 ms = 501 samples → NaN), 0.4 (only 400 rows recorded).

- [ ] **Step 6: Commit**

```bash
git add src/hcpet/eyelink.py tests/conftest.py tests/test_io.py tests/test_eyelink.py
git commit -m "feat(eyelink): clean_conservative_run — mask the whole recording, then bin to TRs"
```

---

## Task 8: Which runs are ground truth, and which feed the median

**Files:**
- Modify: `src/hcpet/conservative.py` (import polars and `ConservativeParams`; append a run-level section)
- Test: `tests/test_conservative.py` (imports; 3 tests)

**Interfaces:**
- Consumes: `ConservativeParams` (`truth_pool`, `contrib_min_tr_frac`), Task 7's QA keys (`error`, `usable`, `frac_tr_valid`)
- Produces:
  - `pearson_finite(a, b, mask, *, min_n) -> float`, moved here from Phase 2 so that Phase 1 needs no MRI-side module.
  - `classify_truth(qa: pl.DataFrame, good_runs: set[str], *, params) -> pl.DataFrame`, which adds three columns:
    - `good`: the run is GOOD-tier in `results/dashboard/run_table.csv`.
    - `truth`: the run cleaned without error, passed the clock and marker gates, and is GOOD-tier when `truth_pool == "good"`.
    - `contributor`: `truth` and `frac_tr_valid ≥ contrib_min_tr_frac`.

  Phase 2 tests only on `truth` runs and builds its fold medians only from `contributor` runs.

- [ ] **Step 1: Write the failing tests.** Add `classify_truth` and `pearson_finite` to the `hcpet.conservative` import, add `import polars as pl`, and append:

```python
def _qa_table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "subject": ["a", "b", "c", "d", "e"],
            "movie": ["MOVIE1"] * 5,
            "error": ["", "", "", "HcpetError: parse", ""],
            "usable": [True, True, False, None, True],
            "frac_tr_valid": [0.8, 0.9, 0.9, None, 0.1],
        }
    )


def test_classify_truth_good_pool_is_the_default():
    good = {"a_MOVIE1", "c_MOVIE1", "d_MOVIE1", "e_MOVIE1"}
    out = classify_truth(_qa_table(), good, params=ConservativeParams())
    assert out["good"].to_list() == [True, False, True, True, True]
    assert out["truth"].to_list() == [True, False, False, False, True]
    assert out["contributor"].to_list() == [True, False, False, False, False]


def test_classify_truth_usable_pool_ignores_the_tier():
    out = classify_truth(_qa_table(), set(), params=ConservativeParams(truth_pool="usable"))
    assert out["truth"].to_list() == [True, True, False, False, True]
    assert out["contributor"].to_list() == [True, True, False, False, False]


def test_pearson_finite_requires_min_n_and_ignores_nan():
    a = np.arange(10, dtype=float)
    b = 2 * a + 1
    b[3] = np.nan
    m = np.ones(10, bool)
    assert pearson_finite(a, b, m, min_n=9) == pytest.approx(1.0)
    assert np.isnan(pearson_finite(a, b, m, min_n=10))
    assert np.isnan(pearson_finite(a, np.ones(10), m, min_n=2))  # constant: no warning, NaN
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_conservative.py -q`
Expected: collection error, `ImportError: cannot import name 'classify_truth' from 'hcpet.conservative'`.

- [ ] **Step 3: Implement.** Add `import polars as pl` to the third-party imports of `src/hcpet/conservative.py` (`ConservativeParams` is already imported) and append:

```python
# --- run level ---------------------------------------------------------------------


def pearson_finite(
    a: Float[Array, " n"], b: Float[Array, " n"], mask: Bool[Array, " n"], *, min_n: int
) -> float:
    """Pearson r over ``mask`` TRs where both are finite; NaN below ``min_n`` or if constant."""
    ok = mask & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return float("nan")
    a_, b_ = a[ok], b[ok]
    if np.std(a_) == 0 or np.std(b_) == 0:
        return float("nan")
    return float(np.corrcoef(a_, b_)[0, 1])


def classify_truth(
    qa: pl.DataFrame, good_runs: set[str], *, params: ConservativeParams
) -> pl.DataFrame:
    """Add ``good``, ``truth`` and ``contributor`` to the per-run QA table.

    ``qa`` needs ``subject, movie, error, usable, frac_tr_valid``; ``good_runs`` holds
    ``"<subject>_<MOVIE>"`` of the GOOD-tier runs. A run is ground ``truth`` if it cleaned
    without error and passed the clock/marker gates, and (``truth_pool == "good"``) is
    GOOD-tier. It *contributes* to the group median if it is truth and kept at least
    ``contrib_min_tr_frac`` of its TRs.
    """
    ok = (pl.col("error").fill_null("") == "") & pl.col("usable").fill_null(False)
    good = pl.concat_str("subject", "movie", separator="_").is_in(sorted(good_runs))
    in_pool = pl.col("good") if params.truth_pool == "good" else pl.lit(True)
    return (
        qa.with_columns(good.alias("good"))
        .with_columns((ok & in_pool).alias("truth"))
        .with_columns(
            (
                pl.col("truth")
                & (pl.col("frac_tr_valid").fill_null(0.0) >= params.contrib_min_tr_frac)
            ).alias("contributor")
        )
    )
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_conservative.py -q && uv run ty check src`
Expected: all pass (3 new); ty clean.

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/conservative.py tests/test_conservative.py
git commit -m "feat(conservative): ground-truth and contributor runs (GOOD-tier pool by default)"
```

---

## Task 9: Plot functions for the gaze-reference dashboard

**Files:**
- Modify: `src/hcpet/viz.py` (append 4 functions)
- Test: `tests/test_viz.py` (create)

**Interfaces:**
- Consumes: matplotlib, numpy
- Produces: `plot_median_path(median, mad, n_contrib, cbar, *, axes=None, title="") -> (Axes, Axes)`; `plot_removal_breakdown(per_movie: dict[str, dict[str, float]], *, ax=None) -> Axes`; `plot_run_validity(frac_good, frac_other, *, threshold=None, ax=None) -> Axes`; `plot_loo_scores(scores: dict[str, float], *, threshold, ax=None, title="") -> Axes`

- [ ] **Step 1: Write the failing tests** — create `tests/test_viz.py`:

```python
"""Plot functions return their Axes and draw what they are given (src/hcpet/viz.py)."""

import matplotlib.pyplot as plt
import numpy as np

from hcpet.viz import (
    plot_loo_scores,
    plot_median_path,
    plot_removal_breakdown,
    plot_run_validity,
)


def test_plot_median_path_draws_both_axes_and_support():
    n = 50
    med = np.zeros((n, 2))
    med[10:20] = np.nan
    ax_x, ax_y = plot_median_path(med, np.ones((n, 2)), np.full(n, 12), np.ones((n, 2)), title="M")
    assert ax_x.get_title() == "M"
    assert len(ax_x.lines) == 2
    assert len(ax_y.lines) == 2
    plt.close("all")


def test_plot_removal_breakdown_stacks_one_bar_per_movie():
    per = {
        "MOVIE1": {"missing_fraction": 0.1, "dmz_fraction": 0.2},
        "MOVIE2": {"missing_fraction": 0.05, "dmz_fraction": 0.1},
    }
    ax = plot_removal_breakdown(per)
    assert len(ax.patches) == 4
    assert ax.patches[2].get_y() == 0.1  # dmz bar sits on top of missing
    plt.close("all")


def test_plot_run_validity_draws_two_histograms_and_the_threshold():
    ax = plot_run_validity(np.array([0.8, 0.9]), np.array([0.1, 0.5, 0.95]), threshold=0.25)
    assert len(ax.patches) == 40  # 20 bins x 2 groups
    assert len(ax.lines) == 1
    plt.close("all")


def test_plot_loo_scores_marks_and_names_runs_below_threshold():
    ax = plot_loo_scores({"a": 0.9, "b": 0.2, "c": float("nan"), "d": 0.7}, threshold=0.5)
    assert ax.collections[0].get_offsets().shape == (2, 2)  # a, d
    assert ax.collections[1].get_offsets().shape == (1, 2)  # b, in red
    assert [t.get_text() for t in ax.texts] == ["b"]
    plt.close("all")
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_viz.py -q`
Expected: collection error, `ImportError: cannot import name 'plot_loo_scores' from 'hcpet.viz'`.

- [ ] **Step 3: Implement** — append to `src/hcpet/viz.py`:

```python
# --- group-median gaze reference (docs/stageB_groupmedian.md) ---------------------


def plot_median_path(
    median: np.ndarray,
    mad: np.ndarray,
    n_contrib: np.ndarray,
    cbar: np.ndarray,
    *,
    axes: tuple[plt.Axes, plt.Axes] | np.ndarray | None = None,
    title: str = "",
) -> tuple[plt.Axes, plt.Axes]:
    """Group-median gaze path (x on top, y below) with its MAD band, C̄ and support.

    Parameters
    ----------
    median, mad : array (n_TR, 2)
        Centred median path and per-axis MAD (dva).
    n_contrib : array (n_TR,)
        Subjects contributing at each TR (drawn on a twin axis of the y panel).
    cbar : array (n_TR, 2)
        Offline normative path, centred here on its own median for comparison.
    axes : pair of Axes, optional
        Two stacked axes; created if ``None``.
    title : str
        Panel title.

    Returns
    -------
    (Axes, Axes)
    """
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, constrained_layout=True)
    ax_x, ax_y = axes[0], axes[1]
    t = np.arange(median.shape[0])
    cb = cbar - np.nanmedian(cbar, axis=0)
    for ax, a, name in ((ax_x, 0, "x"), (ax_y, 1, "y")):
        ax.fill_between(
            t, median[:, a] - mad[:, a], median[:, a] + mad[:, a], color="C0", alpha=0.2, lw=0
        )
        ax.plot(t, median[:, a], color="C0", lw=0.8, label="HCP group median")
        ax.plot(t, cb[:, a], color="C1", lw=0.8, alpha=0.8, label="offline C̄")
        ax.set_ylabel(f"Gaze {name} (dva)")
    twin = ax_y.twinx()
    twin.plot(t, n_contrib, color="0.5", lw=0.6)
    twin.set_ylabel("Subjects (n)", color="0.5")
    ax_x.set_title(title)
    ax_x.legend(loc="upper right", frameon=False)
    ax_y.set_xlabel("TR (s)")
    return ax_x, ax_y


def plot_removal_breakdown(
    per_movie: dict[str, dict[str, float]], *, ax: plt.Axes | None = None
) -> plt.Axes:
    """Stacked bars: mean fraction of TR samples removed per reason, one bar per movie.

    ``per_movie[movie][reason]`` is a fraction in [0, 1]; reasons overlap, so the stack
    can exceed the removed total and is a breakdown, not a sum.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    movies = list(per_movie)
    reasons = list(next(iter(per_movie.values()))) if movies else []
    bottom = np.zeros(len(movies))
    for i, r in enumerate(reasons):
        v = np.array([per_movie[m][r] for m in movies])
        ax.bar(movies, v, bottom=bottom, color=f"C{i}", label=r.removesuffix("_fraction"))
        bottom += v
    ax.set_ylabel("Fraction of samples")
    ax.legend(loc="upper right", frameon=False, fontsize="small")
    return ax


def plot_run_validity(
    frac_good: np.ndarray,
    frac_other: np.ndarray,
    *,
    threshold: float | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Histogram of each run's fraction of valid TRs: GOOD-tier runs vs every other run.

    ``threshold`` (the contributor floor) is drawn as a dashed line.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    bins = np.linspace(0.0, 1.0, 21).tolist()  # matplotlib's stubs want a Sequence
    ax.hist(frac_other, bins=bins, color="0.6", alpha=0.7, label=f"other (n = {len(frac_other)})")
    ax.hist(frac_good, bins=bins, color="C0", alpha=0.7, label=f"GOOD (n = {len(frac_good)})")
    if threshold is not None:
        ax.axvline(threshold, color="C3", lw=1, ls="--")
    ax.set_xlabel("Valid TRs after the conservative clean (fraction)")
    ax.set_ylabel("Runs (n)")
    ax.legend(loc="upper left", frameon=False)
    return ax


def plot_loo_scores(
    scores: dict[str, float],
    *,
    threshold: float,
    ax: plt.Axes | None = None,
    title: str = "",
) -> plt.Axes:
    """Each contributor run's r with the median of all other contributors, sorted.

    Runs below ``threshold`` are drawn in red and labelled with their key, so an
    outlier that drags the median is easy to find.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    items = sorted((v, k) for k, v in scores.items() if np.isfinite(v))
    vals = np.array([v for v, _ in items], dtype=np.float64)
    x = np.arange(vals.size)
    low = vals < threshold
    ax.scatter(x[~low], vals[~low], s=10, color="C0")
    ax.scatter(x[low], vals[low], s=14, color="C3")
    for i in np.flatnonzero(low):
        ax.annotate(
            items[i][1], (x[i], vals[i]), fontsize=6, xytext=(2, 2), textcoords="offset points"
        )
    ax.axhline(threshold, color="C3", lw=0.8, ls="--")
    ax.set_xlabel("Contributor runs, sorted")
    ax.set_ylabel("r with leave-one-out median")
    ax.set_title(title)
    return ax
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_viz.py -q && uv run ty check src`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/hcpet/viz.py tests/test_viz.py
git commit -m "feat(viz): median-path, removal, run-validity and leave-one-out plots"
```

---

## Task 10: `scripts/build_conservative_traces.py` (analysis env)

**Files:**
- Create: `scripts/build_conservative_traces.py`

**Interfaces:**
- Consumes: `load_conservative_config()`, `load_project_config().paths.hcp_raw_root`, `clean_conservative_run`, `results/dashboard/run_table.csv` (`subject`, `movie`)
- Produces: `data/generated/gm/conservative/<MOVIE>/<subject>.parquet` (Task 7 `per_tr`), `…/<subject>.qa.json`, `data/generated/gm/conservative_qa.tsv` (columns `subject, movie, encoding` + the Task 7 `qa` keys + `error`)

Scripts compose tested functions, so this task's check is a smoke run rather than a unit test.

- [ ] **Step 1: Create the script:**

```python
"""Conservatively cleaned per-TR gaze for every HCP run with an .asc (analysis env).

For every (subject, movie) row of results/dashboard/run_table.csv (the 650 runs with an
in-scanner .asc): hcpet.eyelink.clean_conservative_run on the raw file ->
<out>/conservative/<MOVIE>/<subject>.parquet (one row per TR) and
<out>/conservative/<MOVIE>/<subject>.qa.json (run-level QA, also written on failure).
Then every qa.json is gathered into <out>/conservative_qa.tsv. Resumable: a run with a
qa.json is skipped unless --force. Reads data/raw only; never writes there.

    uv run python scripts/build_conservative_traces.py --jobs 16
    uv run python scripts/build_conservative_traces.py --limit 3 --out /tmp/gm_smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import polars as pl

from hcpet.config import ConservativeParams, load_conservative_config, load_project_config
from hcpet.eyelink import clean_conservative_run

OUT = Path("data/generated/gm")
RUN_TABLE = Path("results/dashboard/run_table.csv")
META = {
    "MOVIE1": ("AP", "MOV1", 921),
    "MOVIE2": ("PA", "MOV2", 918),
    "MOVIE3": ("PA", "MOV3", 915),
    "MOVIE4": ("AP", "MOV4", 901),
}


def asc_path(root: Path, subject: str, movie: str) -> Path:
    """The HCP in-scanner EyeLink file of one run."""
    enc, tag, _ = META[movie]
    return (
        root
        / subject
        / "unprocessed"
        / "7T"
        / f"tfMRI_{movie}_{enc}"
        / "LINKED_DATA"
        / "EYETRACKER"
        / f"{subject}_7T_{tag}_eyetrack.asc"
    )


def clean_one(subject: str, movie: str, asc: Path, out: Path, params: ConservativeParams) -> str:
    """Clean one run; always leaves a qa.json (with ``error`` set on failure)."""
    d = out / "conservative" / movie
    d.mkdir(parents=True, exist_ok=True)
    qa: dict[str, object] = {"subject": subject, "movie": movie, "encoding": META[movie][0]}
    try:
        run = clean_conservative_run(asc, n_tr=META[movie][2], params=params)
        run.per_tr.write_parquet(d / f"{subject}.parquet")
        qa |= run.qa | {"error": ""}
    except Exception as exc:  # recorded per run; one bad file must not stop 650
        qa["error"] = f"{type(exc).__name__}: {exc}"
    (d / f"{subject}.qa.json").write_text(json.dumps(qa))
    return f"{movie} {subject} {'FAIL ' + str(qa['error']) if qa['error'] else 'ok'}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N runs only (smoke)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    params = load_conservative_config()
    root = load_project_config().paths.hcp_raw_root
    runs = (
        pl.read_csv(RUN_TABLE, schema_overrides={"subject": pl.String})
        .select("subject", "movie")
        .filter(pl.col("movie").is_in(list(META)))
        .sort("movie", "subject")
    )
    todo = [
        (s, m)
        for s, m in runs.iter_rows()
        if args.force or not (args.out / "conservative" / m / f"{s}.qa.json").is_file()
    ][: args.limit]
    print(f"{len(todo)} runs to clean ({runs.height} in {RUN_TABLE})", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(clean_one, s, m, asc_path(root, s, m), args.out, params) for s, m in todo]
        for f in as_completed(futs):
            print("  " + f.result(), flush=True)

    rows = [
        json.loads(p.read_text()) for p in sorted((args.out / "conservative").glob("*/*.qa.json"))
    ]
    qa = pl.from_dicts(rows, infer_schema_length=None).sort("movie", "subject")
    qa.write_csv(args.out / "conservative_qa.tsv", separator="\t")
    ok = qa.filter(pl.col("error") == "")
    print(
        f"\n{qa.height} runs: {ok.height} cleaned, {qa.height - ok.height} failed; "
        f"usable (clock+markers) {ok['usable'].sum()}; "
        f"median frac_tr_valid {ok['frac_tr_valid'].median():.3f} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke it on four runs into a scratch directory**

```bash
cd /net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking
HCPET_HCP_RAW_ROOT=/research/FGB-CognitivePsychology-Knapen/shared/2021/visual/HCP_movie_unprocessed \
  uv run python scripts/build_conservative_traces.py --limit 4 --jobs 4 --out /tmp/gm_smoke
```

Expected (≈ 25 s): `4 runs: 4 cleaned, 0 failed; usable (clock+markers) 4`, and `/tmp/gm_smoke/conservative_qa.tsv` with 4 rows; for `100610 MOVIE1` `removed_fraction_in_tr ≈ 0.235` and `frac_tr_valid ≈ 0.745`. Then `rm -r /tmp/gm_smoke`.

- [ ] **Step 3: Lint and commit**

```bash
uv run ruff check --fix scripts/build_conservative_traces.py && uv run ruff format scripts/build_conservative_traces.py
git add scripts/build_conservative_traces.py
git commit -m "feat(scripts): conservative per-TR gaze for every HCP .asc"
```

---

## Task 11: `scripts/build_gaze_reference.py`: ground truth, median, checks, dashboard (analysis env)

**Files:**
- Create: `scripts/build_gaze_reference.py`
- Modify: `justfile` (append 2 recipes), `scripts/build_status_site.py` (one list entry)

**Interfaces:**
- Consumes:
  - Task 10's outputs: `gm/conservative_qa.tsv` and `gm/conservative/<MOVIE>/<subject>.parquet`
  - `results/dashboard/run_table.csv` (`tier == "good"`)
  - `data/generated/cbar/<MOVIE>.parquet` (`gaze_x_dva`, `gaze_y_dva`)
  - `segments.build_segment_table` / `content_tr_mask`
  - Tasks 5, 6, 8 and 9
- Produces under `data/generated/gm/reference/`:
  - `runs.tsv`: per run, the Task 7 QA, `content_frac`, `good`, `truth`, `contributor`.
  - `truth_<MOVIE>.npz`: `subjects` and `paths` `[n_sub, n_TR, 2]`, the centred ground-truth paths.
  - `median/<MOVIE>.npy`, `_n.npy`, `_mad.npy`: the median across contributors, centred, with its support and MAD.
  - `checks.tsv`: one row per movie.
  - `loo.tsv`: one row per contributor run.

  It also writes `results/dashboard/dash_gm_gaze.html`. Phase 2 consumes `reference/runs.tsv`, and its fold-"all" median must equal `reference/median/`.

Scripts compose tested functions, so this task's check is a smoke run on synthetic paths rather than a unit test.

- [ ] **Step 1: Create the script:**

```python
"""Phase 1: the ground-truth gaze reference: run checks, group-median path, dashboard.

Reads the conservative per-TR paths (scripts/build_conservative_traces.py) and writes,
under data/generated/gm/reference/:

  runs.tsv           per run: QA, content_frac, good, truth, contributor
  truth_<MOVIE>.npz  subjects + [n_sub, n_TR, 2] centred paths of the ground-truth runs
  median/<MOVIE>.npy, _n.npy, _mad.npy   median across contributors (centred), support, MAD
  checks.tsv         per movie: support, r vs the offline C-bar, vs the other contributor
                     pool, vs a detrended median, and the rest-block offset
  loo.tsv            per contributor run: r and slope vs the median of all OTHER contributors

and results/dashboard/dash_gm_gaze.html for the PI's review. No MRI and no folds: Phase 2
(docs/superpowers/plans/2026-12-04-gm-phase2-training.md) starts from these files.

    uv run python scripts/build_gaze_reference.py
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
from hcpet.config import ConservativeParams, load_conservative_config
from hcpet.conservative import (
    center_run,
    classify_truth,
    group_median_path,
    linear_detrend_finite,
    pearson_finite,
)
from hcpet.viz import plot_loo_scores, plot_median_path, plot_removal_breakdown, plot_run_validity

plt.switch_backend("Agg")

GEN = Path("data/generated")
RUN_TABLE = Path("results/dashboard/run_table.csv")
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
SUBJ = {"subject": pl.String}
LOO_FLAG = 0.3  # contributors whose r with the others' median is below this are named
REASONS = ("missing_fraction", "edge_fraction", "blink_fraction", "speed_fraction", "dmz_fraction")


def content_mask(movie: str) -> np.ndarray:
    return segments.content_tr_mask(segments.build_segment_table(movie, NTR[movie])).to_numpy()


def per_tr(gm: Path, movie: str, subject: str) -> pl.DataFrame:
    return pl.read_parquet(gm / "conservative" / movie / f"{subject}.parquet")


def stack(gm: Path, movie: str, subjects: list[str], *, detrend: bool = False) -> np.ndarray:
    """``[n_sub, n_TR, 2]`` centred paths (optionally linearly detrended, then re-centred)."""
    paths = []
    for s in subjects:
        p = per_tr(gm, movie, s).select("gaze_x_dva_c", "gaze_y_dva_c").to_numpy()
        p = p.astype(np.float64)
        if detrend:
            p, _ = center_run(linear_detrend_finite(p))
        paths.append(p)
    return np.stack(paths) if paths else np.full((0, NTR[movie], 2), np.nan)


def centred_median(st: np.ndarray, min_contrib: int) -> np.ndarray:
    return center_run(group_median_path(st, min_contrib=min_contrib).median)[0]


def r_xy(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    return (
        pearson_finite(a[:, 0], b[:, 0], mask, min_n=100),
        pearson_finite(a[:, 1], b[:, 1], mask, min_n=100),
    )


def fig_html(fig: plt.Figure) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    data = base64.b64encode(b.getvalue()).decode()
    return f'<img style="max-width:100%" src="data:image/png;base64,{data}"/>'


def contributors(runs: pl.DataFrame, movie: str) -> list[str]:
    return sorted(runs.filter((pl.col("movie") == movie) & pl.col("contributor"))["subject"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gm", type=Path, default=GEN / "gm")
    ap.add_argument("--html", type=Path, default=Path("results/dashboard/dash_gm_gaze.html"))
    args = ap.parse_args(argv)
    gm: Path = args.gm
    ref = gm / "reference"
    (ref / "median").mkdir(parents=True, exist_ok=True)
    params = load_conservative_config()
    other_pool = "usable" if params.truth_pool == "good" else "good"
    other = ConservativeParams(**(params.model_dump() | {"truth_pool": other_pool}))
    content = {m: content_mask(m) for m in NTR}

    qa = pl.read_csv(gm / "conservative_qa.tsv", separator="\t", schema_overrides=SUBJ)
    cfrac: list[float | None] = []
    for s, m, err in qa.select("subject", "movie", "error").iter_rows():
        if err:
            cfrac.append(None)
            continue
        p = per_tr(gm, m, s).select("gaze_x_dva_c", "gaze_y_dva_c").to_numpy()
        cfrac.append(float(np.all(np.isfinite(p), axis=1)[content[m]].mean()))
    qa = qa.with_columns(pl.Series("content_frac", cfrac, dtype=pl.Float64))
    good = set(
        pl.read_csv(RUN_TABLE, schema_overrides=SUBJ)
        .filter(pl.col("tier") == "good")
        .select(pl.concat_str("subject", "movie", separator="_"))
        .to_series()
    )
    runs = classify_truth(qa, good, params=params)
    alt = classify_truth(qa, good, params=other)
    runs.write_csv(ref / "runs.tsv", separator="\t")

    checks, loo_rows, html_med, loo_figs = [], [], [], []
    for mv in NTR:
        truth = sorted(runs.filter((pl.col("movie") == mv) & pl.col("truth"))["subject"])
        np.savez(ref / f"truth_{mv}.npz", subjects=np.array(truth), paths=stack(gm, mv, truth))
        contrib = contributors(runs, mv)
        st = stack(gm, mv, contrib)
        med = group_median_path(st, min_contrib=params.min_contrib)
        centred, _ = center_run(med.median)
        np.save(ref / "median" / f"{mv}.npy", centred)
        np.save(ref / "median" / f"{mv}_n.npy", med.n_contrib)
        np.save(ref / "median" / f"{mv}_mad.npy", med.mad)

        alt_contrib = contributors(alt, mv)
        amed = centred_median(stack(gm, mv, alt_contrib), params.min_contrib)
        dmed = centred_median(stack(gm, mv, contrib, detrend=True), params.min_contrib)
        cb = pl.read_parquet(GEN / "cbar" / f"{mv}.parquet").select("gaze_x_dva", "gaze_y_dva")
        cb = cb.to_numpy()
        allm = np.ones(NTR[mv], bool)
        rest = ~content[mv] & np.all(np.isfinite(centred), axis=1)
        rc, ra, rd = r_xy(centred, cb, content[mv]), r_xy(centred, amed, allm), r_xy(centred, dmed, allm)
        checks.append(
            {
                "movie": mv,
                "pool": params.truth_pool,
                "n_truth_runs": len(truth),
                "n_contrib_runs": len(contrib),
                f"n_contrib_{other_pool}_pool": len(alt_contrib),
                "n_per_tr_min": int(med.n_contrib.min()),
                "n_per_tr_median": float(np.median(med.n_contrib)),
                "frac_tr_label": float(np.all(np.isfinite(centred), axis=1).mean()),
                "r_cbar_x": rc[0],
                "r_cbar_y": rc[1],
                "r_other_pool_x": ra[0],
                "r_other_pool_y": ra[1],
                "r_detrend_x": rd[0],
                "r_detrend_y": rd[1],
                "rest_mean_x": float(centred[rest, 0].mean()) if rest.any() else float("nan"),
                "rest_mean_y": float(centred[rest, 1].mean()) if rest.any() else float("nan"),
            }
        )
        loo_r: dict[str, float] = {}
        for i, s in enumerate(contrib):
            loo = group_median_path(np.delete(st, i, axis=0), min_contrib=params.min_contrib)
            own = st[i]
            ok = content[mv] & np.all(np.isfinite(own), 1) & np.all(np.isfinite(loo.median), 1)
            slope = [
                float(np.polyfit(loo.median[ok, a], own[ok, a], 1)[0])
                if ok.sum() >= 100
                else float("nan")
                for a in (0, 1)
            ]
            rx, ry = r_xy(own, loo.median, content[mv])
            loo_r[s] = float(np.nanmean([rx, ry])) if np.isfinite([rx, ry]).any() else float("nan")
            loo_rows.append(
                {
                    "subject": s,
                    "movie": mv,
                    "r_x": rx,
                    "r_y": ry,
                    "slope_x": slope[0],
                    "slope_y": slope[1],
                    "n": int(ok.sum()),
                }
            )
        fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True, constrained_layout=True)
        plot_median_path(centred, med.mad, med.n_contrib, cb, axes=ax, title=mv)
        html_med.append(fig_html(fig))
        fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
        plot_loo_scores(loo_r, threshold=LOO_FLAG, ax=ax, title=f"{mv}: each contributor vs the rest")
        loo_figs.append(fig_html(fig))

    chk = pl.DataFrame(checks)
    chk.write_csv(ref / "checks.tsv", separator="\t")
    loo_df = pl.DataFrame(loo_rows)
    loo_df.write_csv(ref / "loo.tsv", separator="\t")
    print(chk)
    for r in checks:
        if min(r["r_other_pool_x"], r["r_other_pool_y"]) < 0.95:
            print(f"ESCALATE {r['movie']}: r({params.truth_pool}, {other_pool} pool) < 0.95 (Q5)")
        if min(r["r_detrend_x"], r["r_detrend_y"]) < 0.98:
            print(f"ESCALATE {r['movie']}: r(primary, detrended) < 0.98 (Q3)")
        if r["frac_tr_label"] < 0.9:
            print(f"ESCALATE {r['movie']}: only {r['frac_tr_label']:.0%} of TRs have >= "
                  f"{params.min_contrib} contributors (Q5)")

    # --- dashboard ---------------------------------------------------------------------
    cleaned = runs.filter(pl.col("error").fill_null("") == "")
    per_movie: dict[str, dict[str, float]] = {}
    for mv in NTR:
        subs = sorted(cleaned.filter((pl.col("movie") == mv) & pl.col("truth"))["subject"])
        if subs:
            means = np.array([per_tr(gm, mv, s).select(REASONS).mean().to_numpy()[0] for s in subs])
            per_movie[mv] = dict(zip(REASONS, means.mean(axis=0), strict=True))
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    plot_removal_breakdown(per_movie, ax=ax)
    removal = fig_html(fig)
    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    plot_run_validity(
        cleaned.filter(pl.col("good"))["frac_tr_valid"].to_numpy(),
        cleaned.filter(~pl.col("good"))["frac_tr_valid"].to_numpy(),
        threshold=params.contrib_min_tr_frac,
        ax=ax,
    )
    validity = fig_html(fig)
    n_fail = runs.height - cleaned.height
    flagged = loo_df.filter(pl.max_horizontal("r_x", "r_y") < LOO_FLAG).sort("movie", "subject")
    parts = [
        "<html><head><meta charset='utf-8'><title>Group-median gaze reference</title></head><body>",
        "<h1>Phase 1: the ground-truth gaze reference</h1>",
        f"<p>{runs.height} runs with an in-scanner .asc; {cleaned.height} cleaned, {n_fail} failed "
        f"to parse; {int(runs['truth'].sum())} ground-truth runs (pool: <b>{params.truth_pool}"
        f"</b>), {int(runs['contributor'].sum())} contribute to the median "
        f"(&ge; {params.contrib_min_tr_frac:.0%} of TRs valid). Cleaning: missing | edge | "
        f"speed &gt; {params.max_speed_deg_s:.0f} &deg;/s | blink, &plusmn;{params.dmz_ms:.0f} ms "
        f"dead zone, a TR kept only with &ge; {params.min_valid_fraction:.0%} valid samples.</p>",
        "<h2>Checks per movie</h2>",
        chk.to_pandas().to_html(index=False, float_format="%.3f"),
        "<h2>Group-median paths (blue, &plusmn; MAD) vs the offline C&#772; (orange)</h2>",
        *html_med,
        "<h2>Why samples were removed (ground-truth runs, mean per TR)</h2>",
        removal,
        "<h2>How much of each run survives</h2>",
        validity,
        "<h2>Does every contributor agree with the others?</h2>",
        *loo_figs,
        f"<h3>Contributors with both r &lt; {LOO_FLAG} vs the leave-one-out median</h3>",
        flagged.to_pandas().to_html(index=False, float_format="%.3f")
        if flagged.height
        else "<p>none</p>",
        "</body></html>",
    ]
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text("\n".join(parts))
    print(f"-> {ref}, {args.html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Recipes and status-site link.** Append to `justfile`:

```just
# --- group-median gaze reference, Phase 1 (docs/stageB_groupmedian.md) --------

# Conservative per-TR gaze for every HCP .asc (CPU, ~20 min at 16 jobs)
gm-clean jobs="16":
    uv run python scripts/build_conservative_traces.py --jobs {{jobs}}

# Ground truth, group-median path, checks and results/dashboard/dash_gm_gaze.html (CPU)
gm-reference:
    uv run python scripts/build_gaze_reference.py
```

and in `scripts/build_status_site.py` add, as the second entry of `DASHBOARDS["current"]`:

```python
        ("dash_gm_gaze.html", "Group-median gaze reference: conservative clean, median, checks"),
```

- [ ] **Step 3: Lint, and smoke-test on synthetic paths** (real inputs arrive in Task 12). The fake uses real subject IDs from `run_table.csv`, so some of them are GOOD-tier:

```bash
uv run ruff check --fix scripts/build_gaze_reference.py && uv run ruff format scripts/build_gaze_reference.py
uv run python - <<'EOF'
import numpy as np, polars as pl
from pathlib import Path
G = Path("/tmp/gm_fake"); rng = np.random.default_rng(0)
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
rt = pl.read_csv("results/dashboard/run_table.csv", schema_overrides={"subject": pl.String})
rows = []
for mv, n in NTR.items():
    subs = sorted(rt.filter(pl.col("movie") == mv)["subject"])[:60]
    common = np.cumsum(rng.normal(scale=0.3, size=(n, 2)), axis=0)
    (G / "conservative" / mv).mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(subs):
        p = common + rng.normal(size=(n, 2)); bad = rng.random(n) < (0.2 if i % 5 else 0.8); p[bad] = np.nan
        df = {"tr": np.arange(n), "gaze_x_dva_c": p[:, 0], "gaze_y_dva_c": p[:, 1]}
        df |= {r: rng.random(n) * 0.1 for r in ("missing_fraction", "edge_fraction", "blink_fraction", "speed_fraction", "dmz_fraction")}
        pl.DataFrame(df, schema_overrides={"tr": pl.Int32}).write_parquet(G / "conservative" / mv / f"{s}.parquet")
        rows.append({"subject": s, "movie": mv, "encoding": "AP", "usable": True,
                     "frac_tr_valid": float((~bad).mean()), "error": ""})
pl.DataFrame(rows).write_csv(G / "conservative_qa.tsv", separator="\t")
EOF
uv run python scripts/build_gaze_reference.py --gm /tmp/gm_fake --html /tmp/gm_fake/dash.html
```

Expected (≈ 1 min): a 4-row checks table and `-> /tmp/gm_fake/reference, /tmp/gm_fake/dash.html`. On this random-walk fake, `ESCALATE … detrended` lines are expected, and so are `… contributors` lines wherever few of the 60 fake subjects are GOOD. Open the HTML once to see that every section renders. Then `rm -r /tmp/gm_fake`.

- [ ] **Step 4: Commit**

```bash
git add scripts/build_gaze_reference.py justfile scripts/build_status_site.py
git commit -m "feat(scripts): Phase-1 gaze reference: ground truth, group median, checks, dashboard"
```

---

## Task 12: Compute — clean every run (CPU, ~15–30 min)

**Files:** none (outputs under `data/generated/gm/conservative/`). **Interfaces:** Task 10.

- [ ] **Step 1: Run in the background**

```bash
cd /net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking
HCPET_HCP_RAW_ROOT=/research/FGB-CognitivePsychology-Knapen/shared/2021/visual/HCP_movie_unprocessed \
  nohup just gm-clean 16 > logs/gm_clean_nohup.log 2>&1 &
```

- [ ] **Step 2: Check the outputs when it exits**

```bash
ls data/generated/gm/conservative/*/*.qa.json | wc -l       # expected 650
ls data/generated/gm/conservative/*/*.parquet | wc -l       # expected ≈ 581 (650 − 68 HTARGET − 1 without TRIALID)
uv run python -c "
import polars as pl
q = pl.read_csv('data/generated/gm/conservative_qa.tsv', separator='\t', schema_overrides={'subject': pl.String})
ok = q.filter(pl.col('error').fill_null('') == '')
print(q.height, ok.height, ok['usable'].sum(), ok['sampling_rate_hz'].unique().to_list())
print(ok.group_by('movie').agg(pl.col('frac_tr_valid').median(), (pl.col('frac_tr_valid') >= 0.25).sum()).sort('movie'))
"
```

Expected: `650 ≈581 ≈548 [1000.0]` (548 ≈ 581 − 33 `clock_ok` failures). **Stop and report** in any of these cases:
- more than 75 runs failed;
- any rate other than 1000 Hz appears;
- fewer than nearly all of the 145 GOOD-tier runs end with `frac_tr_valid ≥ 0.25`.

---

## Task 13: Compute — the gaze reference, then the PI checkpoint (CPU, ~5 min)

**Files:** none (outputs under `data/generated/gm/reference/`, `results/dashboard/dash_gm_gaze.html`). **Interfaces:** Task 11.

- [ ] **Step 1: Run** `just gm-reference 2>&1 | tee logs/gm_reference.log`
- [ ] **Step 2: Check**

```bash
ls data/generated/gm/reference/median/*.npy | wc -l          # expected 12
ls data/generated/gm/reference/truth_*.npz | wc -l           # expected 4
cat data/generated/gm/reference/checks.tsv
grep ESCALATE logs/gm_reference.log
```

**Expected:**
- Ground-truth runs: about 145 (the GOOD tier; per movie 36 / 34 / 46 / 29). Nearly all of them contribute.
- Per movie, `n_per_tr_min` ≥ 10 and `frac_tr_label` ≥ 0.9.
- `r_cbar_x/y` ≈ 0.85–0.92. The earlier GOOD-only median scored 0.87–0.92 against the offline C̄.
- `r_other_pool` ≥ 0.95. The "usable" pool adds non-GOOD runs that survived the conservative clean.

- [ ] **Step 3: Publish the dashboard to the private status site** (`just dashboards`, then republish the status-site artifact; never a public host).
- [ ] **Step 4: PI checkpoint — stop here.** Send the PI the dashboard link and these points:
  - the checks table;
  - every `ESCALATE` line;
  - the contributors that `loo.tsv` flags;
  - open questions Q1–Q7 below.

  Phase 2 starts only after the PI signs off. Record the sign-off, and any changed `conservative:` keys, in `docs/stageB_groupmedian.md`. If a key changes, rerun Tasks 12–13: they are cheap.

---

## Task 14: Documentation (Phase 1)

**Files:**
- Create: `docs/stageB_groupmedian.md`
- Modify: `docs/stageB_production.md`, `docs/decisions_to_review.md`, `CLAUDE.md`

- [ ] **Step 1: Write `docs/stageB_groupmedian.md`** with these sections:
  1. The PI's spec and phasing note, verbatim (from this plan).
  2. "Decisions": Appendix A of this plan, copied verbatim.
  3. "How to run": `just gm-clean`, `just gm-reference`, with the runtimes from Tasks 12–13.
  4. "Phase 1 results": `checks.tsv` as a markdown table, the number of ground-truth and contributor runs per movie, the `loo.tsv` outliers, and the PI's verdict.
  5. "Phase 2": a placeholder heading for the training plan's results.
- [ ] **Step 2: Pointer.** In `docs/stageB_production.md` §7, add item `6. **Group-median training** (PI spec 2026-12-04): Phase 1 = conservative gaze reference from the GOOD subjects' .asc; Phase 2 = deepMReye fine-tune — see docs/stageB_groupmedian.md.`
- [ ] **Step 3: Decision ★★15.** In `docs/decisions_to_review.md`, insert directly above `## ★★14.`:

```markdown
## ★★15. Group-median gaze reference: conservative cleaner, ≥50%-valid TRs, GOOD subjects (2026-12-04)
Per the PI's spec (Nau et al. 2025 recipe), Phase 1 of group-median training: missing (NaN, 0/0,
pupil ≤ 0) ∪ on/beyond-edge (raw px, inclusive) ∪ 2-D SG speed > 1000 °/s ∪ EyeLink blinks,
±250 ms DMZ, no interpolation; a TR keeps its median only if ≥ 50% of its *nominal* samples
survive; per-run median centring; per-axis nanmedian across ≥ 10 GOOD-tier runs per TR.
Flicker is a diagnostic, not a mask. Training (Phase 2) waits for the PI's sign-off.
**Reflect:** Q1–Q7 of docs/superpowers/plans/2026-12-04-gm-phase1-gaze-reference.md, above
all the 50% reading, the speed limit, and GOOD-only vs every usable run.
```

- [ ] **Step 4: CLAUDE.md.** Under "Verified facts", add one bullet: `- **Group-median gaze reference** (2026-12-04): conservatively cleaned EyeLink (±250 ms DMZ, ≥50%-valid TRs) of the GOOD subjects → per-TR nanmedian; data/generated/gm/reference/, dash_gm_gaze.html — docs/stageB_groupmedian.md.`
- [ ] **Step 5: Commit**

```bash
git add docs/stageB_groupmedian.md docs/stageB_production.md docs/decisions_to_review.md CLAUDE.md
git commit -m "docs(stage-b): group-median gaze reference (Phase 1) record and decision ★★15"
```

---

## Open questions for the PI (Phase 1)

1. **50 % rule.** Is it "a TR with fewer than 50 % valid samples → NaN" (the paper's rule, as implemented), with the spec's wording inverted? `min_valid_fraction` in `configs/qa.yaml` flips it.
2. **Speed limit.** Is 1000 °/s OK, on 2-D speed from an 11-ms Savitzky–Golay derivative?
   - It catches 1-ms jumps of ≥ ~7.3°.
   - It does not catch lone single-sample spikes < ~22°. This is pinned in `test_single_sample_5deg_spike_is_below_the_sg_speed_limit`, and it is harmless to a 1-s median.
   - Should the vertical axis be stricter?
3. **Centring and detrending.** Per-run median centring is the default; the paper also detrends linearly.
   - Should runs be recentred on the fixation-block median instead?
   - Is the HCP fixation cross at screen centre? `checks.tsv` reports `r_detrend` and the rest-block offset.
4. **Flicker.** Please confirm that the flicker detector is only a diagnostic under the 250 ms DMZ. Your earlier note required flicker detection, but as a mask it would remove most TRs. `flicker_mask: true` is the ablation switch.
5. **"Good" subjects.** The ground truth and the median use the GOOD-tier runs (`truth_pool: good`, as implemented).
   - The tier was assigned by the earlier, less conservative cleaner. Should non-GOOD runs that survive the conservative clean also count (`truth_pool: usable`)? `checks.tsv` reports how much that changes the median.
   - Is a floor of 10 subjects per TR acceptable?
6. **Screen edge.** Is the edge test right against the full 1024×768 (as implemented), or should it use the movie frame? Is the movie letterboxed?
7. **500 Hz runs.** 68 runs (18 subjects) are recorded at 500 Hz with an `HTARGET` layout that the parser rejects. Should the parser fix come first? The cleaner itself is rate-agnostic.
8. **Working tree.** The uncommitted work of 2026-12-04 touches files this plan edits. Commit it first (Task 0, with your approval)?

## Self-review

| Spec bullet / requirement | Where |
|---|---|
| Ground truth from the `.asc` for the GOOD subjects | Task 7 `clean_conservative_run` (whole raw recording); Task 8 `classify_truth` (`truth_pool: good`); Task 11 `truth_<MOVIE>.npz` |
| Clean conservatively — missing as zeros or NaNs | Task 2 `missing_mask` (NaN, 0/0, pupil ≤ 0); Task 7 pins `.` → NaN; absent rows → NaN (`reindex_to_grid`) |
| On or beyond the screen edge | Task 2 `edge_mask_px` (raw px, per-file `DISPLAY_COORDS`, inclusive at 0 and W−1) |
| Speed higher than physiologically possible | Task 3 `speed_sg` + `speed_mask` (2-D, SG 11 ms, 1000 °/s) |
| Blinks | Task 4 (EyeLink blink events ∪ loss) |
| All removed (NaN) with 250 ms DMZs on both ends | Task 3 `dmz`, Task 4 `clean_conservative` (no interpolation; whole recording, so pre-TR0 loss counts — Task 5 test) |
| Resample to TR; < 50 % → whole TR NaN | Task 5 `tr_windows` + `to_tr_grid_strict` (nominal denominator; 499/500/501 test) |
| Median across subjects (nanmedian) | Task 6 `group_median_path`; Task 11 per movie over contributors |
| Validations and checks on the eye-tracking data | Task 7 QA (clock, markers, removal per reason); Task 11 `checks.tsv` (support, vs C̄, vs other pool, vs detrended, rest offset), `loo.tsv`, `dash_gm_gaze.html`; Task 13 PI checkpoint |
| Only after that, training | Phase 2 plan; starts after Task 13's sign-off |

**Placeholder scan:** every code step has complete code. Tasks 1–7 and 9 come from a prototype that passed ruff, ty and the full test suite on 2026-12-04. Tasks 8 and 11 were written at the phase split; their tests and smoke run are their first check.

**Known limits:**
- The 68 × 500 Hz `HTARGET` runs are excluded (Q7).
- The GOOD tier was assigned by the earlier cleaner (Q5).

---

## Appendix A — Design record (decisions and reasons)

Sources: [spec] PI spec; [paper] Nau et al. 2025; [code] read in the repo; [data] checked on the data; [lit] literature.

### 1. Conservative cleaner

| # | Decision | Reason |
|---|---|---|
| 1.1 | Clean the **whole recording before the TR crop** (`read_asc(trialid=True)`), on a complete `t0…t_end` grid at 1/sr; absent rows are missing. | The DMZ must see the ~94 s before TRIALID 1 (`parse_and_align` drops it); a complete grid makes "nominal samples per TR" exact. [code][spec] |
| 1.2 | **Missing** = `~isfinite(x) \| ~isfinite(y) \| (x==0 & y==0) \| ~(pupil>0)`. | HCP writes loss as `.` with pupil 0.0; literal zeros are rare but present; a single-axis zero is caught by the edge rule. [spec][data] |
| 1.3 | **Edge**: raw px against the file's `DISPLAY_COORDS`; remove `x ≤ 0 or x ≥ W−1 or y ≤ 0 or y ≥ H−1`. | "On" counts; px is model-free; testing the recentred trace (as `compute_qa` does) is wrong. [spec][code] |
| 1.4 | **Blinks** = EyeLink SBLINK/EBLINK (pad 0) ∪ loss. | Events and loss each miss some cases; the DMZ covers lid saccades. [spec][code] |
| 1.5 | **Speed**: 2-D speed from an order-2, 11-ms Savitzky–Golay derivative on surviving samples; threshold 1000 °/s; no acceleration rule. | Main-sequence peaks saturate at ~500–700 °/s (Bahill et al. 1975; Baloh et al. 1975), ≤ ~600 °/s for the ≤ 27° saccades this screen allows; Nyström & Holmqvist (2010) treat > 1000 °/s as noise. Raw 1-sample differences are noise-dominated (p99.9 1922 °/s); SG11 keeps saccades (p99.9 ~700) and adds only +0.1 pp after the DMZ. [lit][data] |
| 1.6 | **DMZ** ±250 ms (`binary_dilation`, `2·round(0.25·sr)+1`). | As specified. [spec] |
| 1.7 | **No interpolation**; no `is_interpolated`. | Interpolation is the opposite of conservative. [spec] |
| 1.8 | **Flicker is a per-TR diagnostic, not a mask** (opt-in ablation). | Not in the spec; it flags a median 19 % of samples in GOOD runs, which with a ±250 ms DMZ would remove most TRs; zero-mean jitter cancels in 1-s and across-subject medians. Conflicts with an earlier PI note (Q4). [spec][code] |
| 1.9 | **No 2×MAD position rule, no 100-ms smoothing.** | MAD rule is the paper's, not the spec's, and would cut eccentric fixations; smoothing is redundant under a 1-s median. [paper][spec] |
| 1.10 | px → dva after masking (`hcp_geometry(W, H)`, linear, 48 px/deg, +y up). | Geometry decision unchanged. [code] |
| 1.11 | Sampling rate per file from `RATE`, must be 500 or 1000; windows in ms. | Rate-agnostic, ready for the 500 Hz runs. [code] |
| 1.12 | Run gates: `clock_ok` (median TRIALID spacing 1000 ± 5 ms) and all n_TR markers. | 33 parsed runs fail `clock_ok`; TR binning relies on the markers. [code][data] |

### 2. TR resampling

| # | Decision | Reason |
|---|---|---|
| 2.1 | TR k = `[TRIALID_k, min(TRIALID_{k+1}, TRIALID_k + 1000 ms))`. | Scanner-locked; the last TR cannot swallow the recording tail; same alignment as production labels. [code] |
| 2.2 | Keep a TR only if `n_valid ≥ 0.5 × nominal` (1000 or 500); exactly 50 % kept. | The paper's rule; the spec's literal wording contradicts "conservative" (Q1); nominal denominator fixes the `to_tr_grid` flaw. [paper][spec][code] |
| 2.3 | TR value = per-axis median of valid samples. | Robust; matches the paper's per-volume median and `to_tr_grid`. [paper][code] |
| 2.4 | Per-run median centring after 2.2; store both paths; detrend only as an ablation. | The paper median-centres; in-scanner offsets (~0.5–1 dva left) would add variance across subjects; a linear trend on a gappy 15-min run can remove stimulus structure. Escalate if r(median, detrended median) < 0.98 (Q3). [paper][data] |
| 2.5 | Label = one TR value in all 10 sub-TR slots, `[n_TR, 10, 2]` float32; keep `inner_timesteps = 10`. | Spec says resample to TR; the median exists only per TR; any partial NaN makes deepMReye drop the TR (35 % lost today, 30 pp from partial NaN); pretrained heads are sized for 10. [spec][paper][code] |

### 3. Group median

| # | Decision | Reason |
|---|---|---|
| 3.1 | Marginal per-axis nanmedian across subjects, per movie and TR, over centred paths. | Spec's nanmedian; paper's per-axis convention. [spec][paper] |
| 3.2 | ≥ 10 contributors per TR, else NaN; store `n_contrib` and MAD. | SE of a median ≈ 1.25σ/√n ≈ 0.8 dva at n = 10; GOOD runs alone give 17–22 minimum, 29–45 median contributors. [data] |
| 3.3 | Ground truth = GOOD-tier runs that parse and pass 1.12 (`truth_pool: good`); contributors = ground-truth runs keeping ≥ 25 % of TRs. The "every usable run" pool is a sensitivity check (escalate if r < 0.95). | The PI asked for the ground truth of the 'good' subjects (2026-12-04). Caveat: the GOOD tier was assigned by the earlier cleaner and a correlation with the normative path, so the pool is switchable (Q5). [spec][data][code] |
| 3.4 | Keep the measured median in rest blocks. | Fixation-cross position unverified; rest TRs are real training data. [data][code] |
| 3.5 | Re-centre the median path on its own median. | Phase 2 uses it as the label with `center_labels=False`, so every run of a movie gets the identical label. [code] |
| 3.6 | v1 excludes the 68 × 500 Hz HTARGET runs (18 subjects). | Keeps the parser fix out of this change; the cleaner is rate-agnostic. [data] |
