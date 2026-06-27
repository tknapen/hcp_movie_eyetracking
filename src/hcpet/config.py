"""Project configuration.

Paths come from ``HCPET_*`` environment variables / a local ``.env`` (machine-specific,
gitignored), falling back to ``configs/project.yaml`` (committed defaults). Everything
crosses a process boundary, so it is validated with pydantic (lab-style/04-errors.md).
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from hcpet.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT_YAML = REPO_ROOT / "configs" / "project.yaml"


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
    except yaml.YAMLError as exc:  # noqa: TC  (kept narrow + re-raised)
        raise ConfigError(f"could not parse {yaml_path}: {exc}") from exc
    # `paths` is resolved from env/.env by pydantic-settings, so drop the YAML copy.
    raw.pop("paths", None)
    raw.pop("geometry", None)
    raw.pop("qa", None)
    raw.pop("deepmreye", None)
    return ProjectConfig(paths=Paths(), **raw)
