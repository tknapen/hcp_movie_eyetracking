"""Parameter sweep for the group-median gaze reference (Phase 1; docs/stageB_groupmedian.md).

The PI (2026-12-04) asked for every cleaning and pooling parameter to be variable, and for
the best settings to be tested. A sweep (``configs/gm_sweep.yaml``) is expanded into
settings around the ``configs/qa.yaml`` baseline (one key at a time, or a full grid); the
clean-level settings re-clean each run (``scripts/sweep_conservative.py``), the
reference-level ones only change which runs enter the median. Each setting's median is
then scored per movie by :func:`reference_metrics`:

- ``r_cbar_x/y``: r with the offline normative path C-bar (independent data, content TRs);
- ``split_half_x/y``: Spearman-Brown split-half reliability of the median;
- ``loo_r_median``: median over contributors of r(own path, median of the others), the
  quantity Phase 2 tests on;
- ``frac_tr_label`` and support: how much of the movie gets a label.

Pure functions; the scripts do the I/O.
"""

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from jaxtyping import Bool, Float
from numpy import ndarray as Array
from pydantic import BaseModel, ConfigDict, ValidationError

from hcpet.config import (
    CLEAN_LEVEL_KEYS,
    REFERENCE_LEVEL_KEYS,
    REPO_ROOT,
    ConservativeParams,
    conservative_variant,
)
from hcpet.conservative import center_run, group_median_path, pearson_finite
from hcpet.errors import ConfigError

DEFAULT_SWEEP_YAML = REPO_ROOT / "configs" / "gm_sweep.yaml"


class SweepSpec(BaseModel):
    """``configs/gm_sweep.yaml``: the values to try per key, and the selection floor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["ofat", "grid"] = "ofat"
    clean: dict[str, list[Any]]
    reference: dict[str, list[Any]]
    min_frac_tr_label: float = 0.9


def load_sweep_config(path: Path | None = None) -> SweepSpec:
    """Load ``configs/gm_sweep.yaml``.

    Raises
    ------
    ConfigError
        If the file is missing, unparsable, or has unknown / mistyped fields.
    """
    yaml_path = path or DEFAULT_SWEEP_YAML
    if not yaml_path.is_file():
        raise ConfigError(f"sweep config not found: {yaml_path}")
    try:
        raw = yaml.safe_load(yaml_path.read_text()) or {}
        return SweepSpec(**raw)
    except (yaml.YAMLError, ValidationError, TypeError) as exc:
        raise ConfigError(f"invalid sweep config {yaml_path}: {exc}") from exc


@dataclass(frozen=True)
class Combo:
    """One setting: its label, its departures from the baseline, and the full params."""

    label: str
    clean: dict[str, Any]
    reference: dict[str, Any]
    params: ConservativeParams
    clean_index: int = field(default=-1, compare=False)


def _check_levels(spec: SweepSpec) -> None:
    if bad := set(spec.clean) - CLEAN_LEVEL_KEYS:
        kind = "reference-level" if bad <= REFERENCE_LEVEL_KEYS else "unknown"
        raise ValueError(f"{kind} keys under clean: {sorted(bad)}")
    if bad := set(spec.reference) - REFERENCE_LEVEL_KEYS:
        kind = "clean-level" if bad <= CLEAN_LEVEL_KEYS else "unknown"
        raise ValueError(f"{kind} keys under reference: {sorted(bad)}")


def _fmt(v: Any) -> str:
    return format(v, "g") if isinstance(v, float) else str(v)


def _label(diff: dict[str, Any]) -> str:
    return ",".join(f"{k}={_fmt(v)}" for k, v in diff.items()) or "baseline"


def expand_sweep(spec: SweepSpec, base: ConservativeParams) -> list[Combo]:
    """The settings of a sweep, baseline first, each validated against the PI's floors.

    ``ofat``: the baseline, then each listed value that differs from the baseline, one key
    at a time. ``grid``: every combination (the all-baseline one is labelled
    ``baseline``). ``clean_index`` points into :func:`clean_settings` of the result.

    Raises
    ------
    ValueError
        If a key is under the wrong level, or a value fails ``ConservativeParams``.
    """
    _check_levels(spec)
    keys = list(spec.clean) + list(spec.reference)
    values = {**spec.clean, **spec.reference}
    norm: dict[str, list[Any]] = {}
    for k in keys:  # validate every value and normalise its type (250 -> 250.0)
        norm[k] = [getattr(conservative_variant(base, **{k: v}), k) for v in values[k]]
    base_vals = {k: getattr(base, k) for k in keys}

    diffs: list[dict[str, Any]] = [{}]
    if spec.mode == "ofat":
        for k in keys:
            diffs += [{k: v} for v in dict.fromkeys(norm[k]) if v != base_vals[k]]
    else:
        for combo in itertools.product(*(list(dict.fromkeys(norm[k])) for k in keys)):
            d = {k: v for k, v in zip(keys, combo, strict=True) if v != base_vals[k]}
            if d and d not in diffs:
                diffs.append(d)

    out: list[Combo] = []
    cleans: list[dict[str, Any]] = []
    for d in diffs:
        clean = {k: v for k, v in d.items() if k in CLEAN_LEVEL_KEYS}
        ref = {k: v for k, v in d.items() if k in REFERENCE_LEVEL_KEYS}
        if clean not in cleans:
            cleans.append(clean)
        out.append(
            Combo(
                label=_label(d),
                clean=clean,
                reference=ref,
                params=conservative_variant(base, **d),
                clean_index=cleans.index(clean),
            )
        )
    return out


def clean_settings(combos: list[Combo]) -> list[dict[str, Any]]:
    """The distinct clean-level departures of ``combos``, in ``clean_index`` order."""
    out: list[dict[str, Any]] = []
    for c in combos:
        if c.clean not in out:
            out.append(c.clean)
    return out


def leave_one_out_medians(
    stack: Float[Array, "n_sub n_tr 2"], *, min_contrib: int
) -> Float[Array, "n_sub n_tr 2"]:
    """For each subject, the group median of all OTHER subjects (NaN below the floor)."""
    s = np.asarray(stack, dtype=np.float64)
    out = np.full_like(s, np.nan)
    for i in range(s.shape[0]):
        out[i] = group_median_path(np.delete(s, i, axis=0), min_contrib=min_contrib).median
    return out


def split_half_r(
    stack: Float[Array, "n_sub n_tr 2"],
    *,
    min_contrib: int,
    mask: Bool[Array, " n_tr"],
    n_splits: int = 20,
    seed: int = 0,
    min_n: int = 100,
) -> tuple[float, float]:
    """Spearman-Brown corrected split-half reliability of the group median, per axis.

    Subjects are split at random into two halves ``n_splits`` times; each half's median
    (floor ``max(1, min_contrib // 2)``) is correlated over ``mask``; the mean r is
    corrected to full length, ``2r / (1 + r)``. NaN with fewer than 4 subjects.
    """
    s = np.asarray(stack, dtype=np.float64)
    n = s.shape[0]
    if n < 4:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    floor = max(1, min_contrib // 2)
    rs = np.full((n_splits, 2), np.nan)
    for j in range(n_splits):
        perm = rng.permutation(n)
        a = group_median_path(s[perm[: n // 2]], min_contrib=floor).median
        b = group_median_path(s[perm[n // 2 : 2 * (n // 2)]], min_contrib=floor).median
        for ax in (0, 1):
            rs[j, ax] = pearson_finite(a[:, ax], b[:, ax], mask, min_n=min_n)
    out = []
    for ax in (0, 1):
        col = rs[:, ax][np.isfinite(rs[:, ax])]
        r = float(col.mean()) if col.size else float("nan")
        out.append(2 * r / (1 + r) if np.isfinite(r) and r > -1 else float("nan"))
    return out[0], out[1]


def reference_metrics(
    stack: Float[Array, "n_sub n_tr 2"],
    *,
    cbar: Float[Array, "n_tr 2"],
    content: Bool[Array, " n_tr"],
    min_contrib: int,
    n_splits: int = 20,
    seed: int = 0,
    min_n: int = 100,
) -> dict[str, Any]:
    """Score one setting's group median for one movie (see the module docstring).

    ``stack`` holds the contributors' centred paths. Returns the metrics plus ``label``
    (the centred median, ``[n_TR, 2]``) for cross-setting comparisons.
    """
    s = np.asarray(stack, dtype=np.float64)
    n_tr = s.shape[1]
    gm = group_median_path(s, min_contrib=min_contrib)
    label, _ = center_run(gm.median)
    labelled = np.all(np.isfinite(label), axis=1)
    rx = pearson_finite(label[:, 0], cbar[:, 0], content, min_n=min_n)
    ry = pearson_finite(label[:, 1], cbar[:, 1], content, min_n=min_n)
    shx, shy = split_half_r(
        s, min_contrib=min_contrib, mask=content, n_splits=n_splits, seed=seed, min_n=min_n
    )
    loo_r = []
    if s.shape[0] >= 2:
        loo = leave_one_out_medians(s, min_contrib=min_contrib)
        for i in range(s.shape[0]):
            r = [pearson_finite(s[i, :, a], loo[i, :, a], content, min_n=min_n) for a in (0, 1)]
            if np.isfinite(r).any():
                loo_r.append(float(np.nanmean(r)))
    return {
        "n_contrib_runs": int(s.shape[0]),
        "n_per_tr_min": int(gm.n_contrib.min()) if n_tr else 0,
        "n_per_tr_median": float(np.median(gm.n_contrib)) if n_tr else 0.0,
        "frac_tr_label": float(labelled.mean()) if n_tr else 0.0,
        "r_cbar_x": rx,
        "r_cbar_y": ry,
        "split_half_x": shx,
        "split_half_y": shy,
        "loo_r_median": float(np.median(loo_r)) if loo_r else float("nan"),
        "label": label,
    }


def select_setting(
    rows: list[dict[str, Any]], *, metric: str, min_frac_tr_label: float
) -> str | None:
    """The label of the best ``metric`` among rows with ``frac_tr_label_min`` at the floor.

    ``None`` if no setting labels enough TRs. A suggestion for the PI, not a decision.
    """
    ok = [
        r
        for r in rows
        if r["frac_tr_label_min"] >= min_frac_tr_label and np.isfinite(r.get(metric, np.nan))
    ]
    return max(ok, key=lambda r: r[metric])["label"] if ok else None
