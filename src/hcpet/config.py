"""Project configuration.

Paths come from ``HCPET_*`` environment variables / a local ``.env`` (machine-specific,
gitignored), falling back to ``configs/project.yaml`` (committed defaults). Everything
crosses a process boundary, so it is validated with pydantic (lab-style/04-errors.md).
"""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from hcpet.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT_YAML = REPO_ROOT / "configs" / "project.yaml"
DEFAULT_QA_YAML = REPO_ROOT / "configs" / "qa.yaml"


class Paths(BaseSettings):
    """Filesystem roots, overridable via ``HCPET_*`` env vars / ``.env``.

    Attributes
    ----------
    hcp_raw_root : Path
        Root of the unprocessed HCP 7T tree (``<subject>/unprocessed/7T/...``).
    offline_raw_root : Path
        Root of the offline replication BIDS-raw dataset.
    derivatives_root : Path
        Where pipeline-produced derivatives are written.
    generated_root : Path
        AI/exploratory disposable outputs.
    """

    model_config = SettingsConfigDict(env_prefix="HCPET_", env_file=".env", extra="ignore")

    hcp_raw_root: Path = Path("/tank/shared/2021/visual/HCP_movie_unprocessed")
    offline_raw_root: Path = REPO_ROOT / "data" / "raw" / "offline"
    derivatives_root: Path = REPO_ROOT / "data" / "processed"
    generated_root: Path = REPO_ROOT / "data" / "generated"


class HcpRun(BaseModel):
    """A HCP movie run: BIDS run index and expected TR count."""

    run: int
    n_tr: int


class ProjectConfig(BaseModel):
    """Top-level project configuration (committed defaults + resolved paths)."""

    paths: Paths = Field(default_factory=Paths)
    hcp_runs: dict[str, HcpRun]
    tr_seconds: float = 1.0
    deepmreye_subtr_samples: int = 10


def load_project_config(path: Path | None = None) -> ProjectConfig:
    """Load and validate the project configuration.

    Parameters
    ----------
    path : Path, optional
        Path to ``project.yaml``. Defaults to ``configs/project.yaml`` at the repo root.

    Returns
    -------
    ProjectConfig
        Validated configuration with env-resolved paths.

    Raises
    ------
    ConfigError
        If the YAML file is missing or cannot be parsed into a ``ProjectConfig``.
    """
    yaml_path = path or DEFAULT_PROJECT_YAML
    if not yaml_path.is_file():
        raise ConfigError(f"project config not found: {yaml_path}")
    try:
        raw = yaml.safe_load(yaml_path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {yaml_path}: {exc}") from exc
    # `paths` is resolved from env/.env by pydantic-settings, so drop the YAML copy.
    raw.pop("paths", None)
    raw.pop("geometry", None)
    raw.pop("qa", None)
    raw.pop("deepmreye", None)
    return ProjectConfig(paths=Paths(), **raw)


class QaThresholds(BaseModel):
    """Stage-A usability gates (``configs/qa.yaml``), flattened for convenience.

    A run is **GOOD** (deepMReye training) iff all the basic gates pass *and*
    ``corr_to_normative`` (x and y, vs the Stage-C C̄, on movie-content TRs) reaches
    ``corr_good_min``; **usable-with-care** (validation only) iff the basic gates pass and
    corr reaches ``corr_borderline_min``; else **unusable** (→ Stage B). See docs/PLAN.md
    Stage A.
    """

    valid_fraction_min: float = 0.70
    interpolated_fraction_max: float = 0.30
    on_screen_fraction_min: float = 0.85
    clock_slope_ms_tol: float = 5.0
    corr_good_min: float = 0.50
    corr_borderline_min: float = 0.30


def load_qa_config(path: Path | None = None) -> QaThresholds:
    """Load the Stage-A QA thresholds from ``configs/qa.yaml``.

    Raises
    ------
    ConfigError
        If the YAML file is missing or cannot be parsed.
    """
    yaml_path = path or DEFAULT_QA_YAML
    if not yaml_path.is_file():
        raise ConfigError(f"qa config not found: {yaml_path}")
    try:
        raw = yaml.safe_load(yaml_path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {yaml_path}: {exc}") from exc
    thr = raw.get("thresholds", {})
    corr = raw.get("corr_to_normative", {})
    return QaThresholds(
        valid_fraction_min=thr.get("valid_fraction_min", 0.70),
        interpolated_fraction_max=thr.get("interpolated_fraction_max", 0.30),
        on_screen_fraction_min=thr.get("on_screen_fraction_min", 0.85),
        clock_slope_ms_tol=thr.get("clock_slope_ms_tol", 5.0),
        corr_good_min=corr.get("good_min", 0.50),
        corr_borderline_min=corr.get("borderline_min", 0.30),
    )


class ConservativeParams(BaseModel):
    """Conservative cleaner + group-median parameters (``configs/qa.yaml`` ``conservative:``).

    The PI's group-median spec and decisions (2026-12-04; docs/stageB_groupmedian.md):
    remove missing / on-or-beyond-edge / too-fast / blink samples, dilate the union by a
    dead zone of at least 150 ms on both sides, never interpolate, and keep a TR only if
    MORE than ``min_valid_fraction`` of its *nominal* samples survive. Flicker is a
    per-timepoint diagnostic unless ``flicker_mode`` opts into a mask. Every field can be
    varied (``conservative_variant``, ``scripts/sweep_conservative.py``); the bounds below
    are the PI's floors, so no variant can leave them.

    Runs whose ``TRIALID`` markers are incomplete (49 HCP runs carry only ``TRIALID 1``)
    get a fitted TR grid when ``synthetic_tr_grid``: onsets ``a + (k-1) tr_clock_ms`` with
    ``a`` the median over the markers present, rejected if a present marker sits more than
    ``grid_resid_max_ms`` off the grid. ``tr_clock_ms`` is the TR length on the EyeLink
    clock, measured over the 600 runs with full markers (median slope 1000.058 ms).
    ``include_recovered`` adds the runs graded GOOD only after the HTARGET parser fix and
    the fitted grid (the PI asked to integrate the 500 Hz runs, 2026-12-05).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    dmz_ms: float = Field(150.0, ge=150.0)
    max_speed_deg_s: float = Field(1000.0, gt=0.0)
    speed_window_ms: float = Field(11.0, gt=0.0)
    min_valid_fraction: float = Field(0.5, ge=0.5, lt=1.0)
    min_contrib: int = Field(10, ge=1)
    contrib_min_tr_frac: float = Field(0.25, ge=0.0, le=1.0)
    test_min_content_frac: float = Field(0.5, ge=0.0, le=1.0)
    min_scored_trs: int = Field(100, ge=2)
    edge_inclusive: bool = True
    flicker_mode: Literal["diagnostic", "tr", "sample"] = "diagnostic"
    flicker_tr_max_fraction: float = Field(0.5, ge=0.0, le=1.0)
    centring: Literal["median", "detrend"] = "median"
    clock_tol_ms: float = Field(5.0, gt=0.0)
    synthetic_tr_grid: bool = True
    tr_clock_ms: float = Field(1000.058, gt=990.0, lt=1010.0)
    grid_resid_max_ms: float = Field(100.0, gt=0.0)
    truth_pool: Literal["good", "usable"] = "good"
    include_recovered: bool = True


# Keys that change the per-run cleaning (re-clean every run) vs. keys that only change
# which runs enter the median and how it is scored (reuse the cleaned runs).
CLEAN_LEVEL_KEYS = frozenset(
    {
        "dmz_ms",
        "max_speed_deg_s",
        "speed_window_ms",
        "min_valid_fraction",
        "edge_inclusive",
        "flicker_mode",
        "flicker_tr_max_fraction",
        "centring",
        "clock_tol_ms",
        "synthetic_tr_grid",
        "tr_clock_ms",
        "grid_resid_max_ms",
    }
)
REFERENCE_LEVEL_KEYS = frozenset(
    {
        "min_contrib",
        "contrib_min_tr_frac",
        "test_min_content_frac",
        "min_scored_trs",
        "truth_pool",
        "include_recovered",
    }
)


def conservative_variant(base: ConservativeParams, **changes: Any) -> ConservativeParams:
    """``base`` with ``changes`` applied, validated like a fresh config (unknown keys raise).

    Raises
    ------
    ValueError
        (pydantic ``ValidationError``) if a key is unknown or a value leaves its bounds.
    """
    return ConservativeParams(**(base.model_dump() | changes))


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """``["dmz_ms=200", "truth_pool=usable"]`` -> ``{"dmz_ms": 200, "truth_pool": "usable"}``.

    Values are read as YAML scalars (numbers, booleans, strings).

    Raises
    ------
    ValueError
        If an item is not of the form ``key=value``.
    """
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override {item!r} is not key=value")
        out[key.strip()] = yaml.safe_load(value)
    return out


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
