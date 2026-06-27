"""Subject x run inventory and the Gate-0 usability triage.

The HCP per-scan ``*_eyetrack_summary.csv`` (under ``LINKED_DATA/EYETRACKER/``) carries
``eyefrac`` (valid-sample fraction) and ``TRcount``/``TRonset`` — free first-pass
usability triage and an independent cross-check on TRIALID alignment, *before* parsing
any ``.asc`` (docs/PLAN.md, Gate-0). This module tabulates them.
"""

import re
from pathlib import Path

import polars as pl
import structlog

log = structlog.get_logger()

_SUBJECT_RE = re.compile(r"(?P<subject>\d{6})")
_RUN_RE = re.compile(r"(MOVIE\d|REST\d)", re.IGNORECASE)


def _subject_run_from_path(path: Path) -> tuple[str | None, str | None]:
    """Best-effort (subject, run) extraction from a HCP eyetrack file path."""
    text = str(path)
    subject = m.group("subject") if (m := _SUBJECT_RE.search(text)) else None
    run = m.group(1).upper() if (m := _RUN_RE.search(text)) else None
    return subject, run


def gate0_summary_triage(hcp_raw_root: Path) -> pl.DataFrame:
    """Tabulate HCP ``*_eyetrack_summary.csv`` usability across the dataset.

    Parameters
    ----------
    hcp_raw_root : Path
        Root of the unprocessed HCP 7T tree.

    Returns
    -------
    polars.DataFrame
        One row per summary CSV found, with ``subject``, ``run``, ``path`` and whatever
        usability columns the CSV exposes (e.g. ``eyefrac``, ``trcount``, ``trfrac``).
        Empty frame if none are found.

    Notes
    -----
    Column names in the HCP CSVs are lower-cased here for stability. This is a cheap,
    network-free pass intended to size the A+ pool / deepMReye training set before any
    ``.asc`` parsing.
    """
    csvs = sorted(hcp_raw_root.rglob("*_eyetrack_summary.csv"))
    if not csvs:
        log.warning("no_summary_csvs", root=str(hcp_raw_root))
        return pl.DataFrame()

    rows: list[dict[str, object]] = []
    for csv in csvs:
        subject, run = _subject_run_from_path(csv)
        record: dict[str, object] = {"subject": subject, "run": run, "path": str(csv)}
        try:
            df = pl.read_csv(csv, infer_schema_length=1000)
        except (OSError, pl.exceptions.PolarsError) as exc:
            log.warning("summary_read_failed", path=str(csv), error=str(exc))
            record["read_error"] = str(exc)
            rows.append(record)
            continue
        # Single-row summaries are typical; take the first row's values, lower-cased keys.
        if df.height >= 1:
            first = df.head(1).to_dicts()[0]
            for key, value in first.items():
                record[key.strip().lower()] = value
        rows.append(record)

    table = pl.DataFrame(rows)
    log.info("gate0_summary", n_files=len(csvs), columns=table.columns)
    return table


def build_manifest(hcp_raw_root: Path, offline_raw_root: Path) -> pl.DataFrame:
    """Build the full subject x run inventory across cohorts.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): enumerate HCP ``.asc``/EPI and offline runs, record
    detected eye config + ``DISPLAY_COORDS`` (via :func:`hcpet.io.detect_asc_header`),
    expected/found TR counts, and conversion status (incl. the partial sub-005/sub-010
    run-1). Joined later with the Stage-A usability table.
    """
    raise NotImplementedError("full manifest — see docs/PLAN.md Stage 0/A.")
