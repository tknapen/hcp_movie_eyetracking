"""Emit the released BIDS BEP020 gaze derivative (analysis env).

The Stage-B -> Stage-D handoff, and what external users actually receive. Applies the
source-selection cascade from docs/data_dictionary.md per subject x movie:

  Tier 1  eyelink_inscanner  — a Stage-A GOOD in-scanner EyeLink trace
  Tier 2  deepmreye          — a salvaged prediction whose eyeball box passes the
                               PLACEMENT gate (the signal validated against ground truth);
                               `euc` rides along as an advisory per-TR confidence channel
  else    the run is NOT written; it is recorded as `missing` in the coverage manifest.
          A normative/center-bias fill-in is forbidden — a missing trace must look missing.

Also writes the offline normative trace C-bar as a separate reference derivative, because
it is a stimulus property and must never be mistaken for a subject's own gaze.

    uv run python scripts/build_bids_derivative.py [--out data/derivatives/hcpet-gaze]
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from hcpet import gaze, regqa, segments

GEN = Path("data/generated")
EYELINK = GEN / "eyelink_traces"
SALVAGE = GEN / "salvage_syn" / "traces"
CBAR = GEN / "cbar"
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
#: Advisory only — `euc` is a model-specific scale and stopped predicting quality once
#: registration was fixed (see scripts/dash_salvage_all.py ADVISORY_EUC).
ADVISORY_EUC = 1.6
DEFAULT_OUT = Path("data/derivatives/hcpet-gaze")


def _git_version() -> str:
    try:
        return subprocess.check_output(
            ["git", "describe", "--always", "--dirty"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _frame(
    movie: str,
    x: np.ndarray,
    y: np.ndarray,
    confidence: np.ndarray,
    source: str,
    eye: str,
) -> pl.DataFrame:
    """Build a canonical gaze frame on the movie's TR grid."""
    n = NTR[movie]
    seg = segments.build_segment_table(movie, n)
    return pl.DataFrame(
        {
            "tr": np.arange(n, dtype=np.int32),
            "time_s": seg["time_s"].to_numpy()[:n].astype(float),
            "gaze_x_dva": x[:n].astype(float),
            "gaze_y_dva": y[:n].astype(float),
            "confidence": confidence[:n].astype(float),
            "source": [source] * n,
            "eye": [eye] * n,
            "segment": seg["segment"].to_numpy()[:n],
            "version": ["pre"] * n,
        }
    ).with_columns(
        pl.col("tr").cast(pl.Int32),
        pl.col("source", "eye", "segment", "version").cast(pl.Categorical),
    )


def tier1_runs() -> dict[tuple[str, str], Path]:
    """Stage-A GOOD EyeLink traces: (subject, movie) -> cached per-TR npy."""
    out = {}
    for movie in NTR:
        for path in sorted((EYELINK / movie).glob("*.npy")):
            out[(path.stem, movie)] = path
    return out


def tier2_runs() -> dict[tuple[str, str], Path]:
    """Salvaged deepMReye traces (gate applied per-run via the ``trusted`` column)."""
    out = {}
    if not SALVAGE.is_dir():
        return out
    for path in sorted(SALVAGE.glob("*.parquet")):
        subject, movie = path.stem.split("_")
        out[(subject, movie)] = path
    return out


def candidate_runs() -> set[tuple[str, str]]:
    """Every run with an extracted eyeball box — the honest denominator for coverage."""
    table = GEN / "regqa" / "placement.csv"
    if not table.is_file():
        return set()
    with table.open(newline="") as fh:
        return {(r["subject"], r["movie"]) for r in csv.DictReader(fh)}


def rejection_reasons() -> dict[tuple[str, str], str]:
    """Why a run never produced a prediction, from the apply manifest."""
    manifest = GEN / "salvage_syn" / "applied.csv"
    if not manifest.is_file():
        return {}
    with manifest.open(newline="") as fh:
        return {
            (r["subject"], r["movie"]): r["status"]
            for r in csv.DictReader(fh)
            if r.get("status", "").startswith("reject")
        }


def main(argv: list[str]) -> int:
    out_root = Path(argv[argv.index("--out") + 1] if "--out" in argv else DEFAULT_OUT)
    out_root.mkdir(parents=True, exist_ok=True)
    version = _git_version()
    provenance = {
        "PipelineVersion": version,
        "GeneratedBy": [{"Name": "hcpet", "Version": version}],
        "CoordinateSystem": "screen-centred degrees of visual angle, +x right, +y up",
        "ReleaseGates": {
            "placement_edge_frac_max": regqa.EDGE_FRAC_GATE,
            "confidence_euc_advisory": ADVISORY_EUC,
            "Description": (
                "A run is released when its eyeball box is well-placed (edge_frac <= "
                "placement_edge_frac_max). `euc` is published per-TR as advisory confidence, "
                "not applied as a gate: it is model-specific and, once registration was "
                "fixed, no longer predicts trace quality."
            ),
        },
    }

    t1, t2 = tier1_runs(), tier2_runs()
    # The denominator is every run that HAS an eyeball box, not just the ones that produced
    # a trace: runs rejected before prediction (mis-placed box) must appear as `missing`
    # with a reason, or a user cannot tell "failed QC" from "never attempted".
    all_runs = candidate_runs()
    reasons = rejection_reasons()
    all_keys = sorted(all_runs | set(t1) | set(t2))
    rows = []
    written = 0

    for subject, movie in all_keys:
        entities = {"sub": subject, "task": f"movie{movie[-1]}", "recording": "gaze1Hz"}
        func = out_root / f"sub-{subject}" / "func"
        n = NTR[movie]

        if (subject, movie) in t1:  # Tier 1 wins the cascade
            arr = np.load(t1[(subject, movie)])
            x, y = arr[:n, 0], arr[:n, 1]
            conf = np.where(np.isfinite(x) & np.isfinite(y), 1.0, 0.0)
            frame = _frame(
                movie, x, y, conf, gaze.Source.EYELINK_INSCANNER.value, gaze.Eye.LEFT.value
            )
            gaze.to_bids_physio(
                frame,
                func,
                entities=entities,
                recorded_eye=gaze.Eye.LEFT.value,
                metadata={**provenance, "Tier": 1},
            )
            rows.append(
                {
                    "subject": subject,
                    "movie": movie,
                    "encoding": ENC[movie],
                    "source": gaze.Source.EYELINK_INSCANNER.value,
                    "quality": "good",
                    "released": True,
                    "n_tr": n,
                }
            )
            written += 1
            continue

        if (subject, movie) not in t2:  # never predicted — rejected upfront
            rows.append(
                {
                    "subject": subject,
                    "movie": movie,
                    "encoding": ENC[movie],
                    "source": "missing",
                    "quality": reasons.get((subject, movie), "not_predicted"),
                    "released": False,
                    "n_tr": 0,
                }
            )
            continue

        trace = pl.read_parquet(t2[(subject, movie)])
        trusted = bool(trace["trusted"][0]) if "trusted" in trace.columns else False
        if not trusted:
            rows.append(
                {
                    "subject": subject,
                    "movie": movie,
                    "encoding": ENC[movie],
                    "source": "missing",
                    "quality": "withheld_failed_gate",
                    "released": False,
                    "n_tr": 0,
                }
            )
            continue
        x = trace["gaze_x_dva"].to_numpy()
        y = trace["gaze_y_dva"].to_numpy()
        conf = trace["euc_conf"].to_numpy() if "euc_conf" in trace.columns else np.full(n, np.nan)
        frame = _frame(movie, x, y, conf, gaze.Source.DEEPMREYE.value, gaze.Eye.CYCLOPEAN.value)
        gaze.to_bids_physio(
            frame,
            func,
            entities=entities,
            recorded_eye=gaze.Eye.CYCLOPEAN.value,
            metadata={**provenance, "Tier": 2},
        )
        rows.append(
            {
                "subject": subject,
                "movie": movie,
                "encoding": ENC[movie],
                "source": gaze.Source.DEEPMREYE.value,
                "quality": "trusted",
                "released": True,
                "n_tr": n,
            }
        )
        written += 1

    # --- reference derivative: the offline normative trace, never a per-subject fill-in ---
    ref_dir = out_root / "reference"
    for movie in NTR:
        path = CBAR / f"{movie}.parquet"
        if not path.is_file():
            continue
        c = pl.read_parquet(path)
        n = NTR[movie]
        frame = _frame(
            movie,
            c["gaze_x_dva"].to_numpy(),
            c["gaze_y_dva"].to_numpy(),
            np.full(n, np.nan),
            gaze.Source.OFFLINE.value,
            gaze.Eye.LEFT.value,
        )
        gaze.to_bids_physio(
            frame,
            ref_dir,
            entities={"task": f"movie{movie[-1]}", "desc": "normative"},
            recorded_eye=gaze.Eye.LEFT.value,
            metadata={
                **provenance,
                "Description": (
                    "Offline normative gaze (group median over 21 subjects viewing the same "
                    "movie outside the scanner). A stimulus property, NOT any HCP subject's gaze."
                ),
            },
        )

    coverage = pl.DataFrame(rows).sort(["subject", "movie"])
    coverage.write_csv(out_root / "coverage.tsv", separator="\t")

    (out_root / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "HCP 7T movie gaze (hcpet)",
                "BIDSVersion": "1.9.0",
                "DatasetType": "derivative",
                "GeneratedBy": [
                    {
                        "Name": "hcpet",
                        "Version": version,
                        "Description": (
                            "In-scanner EyeLink (Tier 1) and deepMReye-reconstructed (Tier 2) "
                            "gaze on the 1 Hz TR grid, in degrees of visual angle."
                        ),
                    }
                ],
                "SourceDatasets": [{"Name": "HCP 7T movie-watching (unprocessed)"}],
                "HowToAcknowledge": "Cite the hcpet pipeline and the deepMReye method paper.",
                "ReleaseGates": provenance["ReleaseGates"],
                "GeneratedOn": datetime.now(UTC).strftime("%Y-%m-%d"),
            },
            indent=2,
        )
        + "\n"
    )

    rel = coverage.filter(pl.col("released"))
    print(f"BIDS derivative -> {out_root}")
    print(f"  {written} runs released across {rel['subject'].n_unique()} subjects")
    for src in rel["source"].unique().sort():
        s = rel.filter(pl.col("source") == src)
        print(f"    {src:20s} {s.height:4d} runs")
    for enc in ("AP", "PA"):
        s = rel.filter(pl.col("encoding") == enc)
        print(f"    {enc}: {s.height} runs")
    withheld = coverage.filter(~pl.col("released"))
    print(f"  {withheld.height} run(s) withheld as `missing` (failed a release gate)")
    print(f"  manifest: {out_root / 'coverage.tsv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
