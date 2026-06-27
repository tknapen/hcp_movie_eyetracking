"""Stage D aim 3 — spatial-attention encoding/decoding (v2 / second paper).

Encoding: gaze-contingent retinal input -> visual cortex BOLD (pRF via ``prfpy``).
Decoding: predict gaze x/y from cortical BOLD (banded ridge, cross-validated), comparing
the three trace sources. Mind the circularity firewall (B is derived from the subject's
own EPI — prefer A+ for primary analyses). See docs/PLAN.md Stage D aim 3.
"""

import polars as pl


def gaze_contingent_prf(bold, gaze: pl.DataFrame, stimulus):
    """Encode gaze-contingent retinal input into visual cortex BOLD (pRF).

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): shift the stimulus by reconstructed gaze per TR and fit
    pRFs with ``prfpy``; use the idiosyncratic (subject - C̄) gaze component to dissociate
    gaze position from stimulus content.
    """
    raise NotImplementedError("gaze-contingent pRF — see docs/PLAN.md Stage D aim 3.")


def decode_gaze(bold, gaze: pl.DataFrame, *, source: str):
    """Decode gaze position from cortical BOLD, cross-validated, per trace source.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): banded ridge, leave-subjects-out; compare decoding
    accuracy across A+/B/C̄ as a further validation. Apply the B circularity firewall.
    """
    raise NotImplementedError("gaze decoding — see docs/PLAN.md Stage D aim 3.")
