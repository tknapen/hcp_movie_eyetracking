"""Stage D aim 1 — cross-method validation and trace fusion.

Score the three sources against one another (never letting a method validate itself),
against mandatory baselines (center-bias, static-C̄, pretrained-only), and fuse them into
one released per-subject x run trace via a QA-gated cascade. See docs/PLAN.md Stage D
aim 1 and the validation matrix.
"""

import polars as pl

from hcpet.gaze import Source


def cross_method_metrics(left: pl.DataFrame, right: pl.DataFrame) -> dict[str, float]:
    """Compute the common pairwise metrics on the canonical 1 Hz grid.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): per-TR Pearson r (x and y *separately*), median
    Euclidean error (dva), 2D gaze-density similarity (CC/KL/SIM/EMD), gaze ISC.
    Subject-level bootstrap CIs.
    """
    raise NotImplementedError("cross-method metrics — see docs/PLAN.md Stage D aim 1.")


def baselines(normative: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Construct the mandatory baselines every method must beat.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): center-bias predictor, static-C̄ prior, pretrained-only
    deepMReye. Report *gain over center bias* and *gain over C̄*, not raw r (R10).
    """
    raise NotImplementedError("baselines — see docs/PLAN.md Stage D aim 1 / R10.")


def fuse_sources(
    a_plus: pl.DataFrame | None,
    deepmreye: pl.DataFrame | None,
    *,
    qa: dict[str, float],
) -> tuple[pl.DataFrame, Source]:
    """Fuse available sources into the released trace via the QA-gated cascade.

    Cascade: Tier 1 ``eyelink_inscanner`` (A+) -> Tier 2 ``deepmreye`` -> Tier 3
    ``hybrid``/``drift_corrected`` -> else ``missing``. A silent ``normative_prior``
    fallback is forbidden (docs/data_dictionary.md).

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): implement the cascade + per-TR ``source``/``confidence``
    channels; never average a 1 kHz truth with a 1 Hz estimate except at a hybrid seam.
    """
    raise NotImplementedError("source fusion cascade — see docs/PLAN.md Stage D aim 1.")
