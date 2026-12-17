# ruff: noqa: RUF001  (typographic dash in the axis label)
"""Example in-scanner gaze traces after the conservative clean, at the native sample rate.

A colleague of the PI (2026-12-16) asked for x and y time series of 10-15 random runs,
some GOOD and some usable, after cleaning and before the TR binning. Each run is parsed
from its .asc and cleaned with the parameters the group-median traces were built with
(data/generated/gm/conservative/params.json): missing | edge | blink | speed > ceiling,
a dead zone around them, no interpolation, no recentring. Removed samples are gaps.

Runs are drawn at random (fixed seed), one per subject: GOOD = Stage-A GOOD tier;
usable = on a TR grid, not GOOD, and at least 25% of TRs kept (so there is a trace to see).
Panels are labelled by pool and number, not subject ID; the ID key is written to
<out>/example_traces_key.tsv for the PI.

    uv run python scripts/plot_example_traces.py --n-good 7 --n-usable 7
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.backends.backend_pdf import PdfPages

from hcpet import segments
from hcpet.config import ConservativeParams, load_project_config
from hcpet.conservative import clean_conservative, tr_grid
from hcpet.eyelink import load_run_samples
from hcpet.viz import GRID, INK, INK2, MUTED, STYLE

plt.switch_backend("Agg")

GM = Path("data/generated/gm")
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
ZOOM_S = (300.0, 330.0)  # the same 30-s window in every run


def pick(n_good: int, n_usable: int, seed: int) -> pl.DataFrame:
    q = pl.read_csv(
        GM / "quality" / "runs_quality.tsv",
        separator="\t",
        schema_overrides={"subject": pl.String},
        infer_schema_length=10000,
    )
    h = q.filter((pl.col("dataset") == "hcp") & pl.col("usable").fill_null(False))
    rng = np.random.default_rng(seed)
    out, used = [], set()
    for pool, cond, n in (
        ("GOOD", pl.col("pool") == "GOOD", n_good),
        ("usable", (pl.col("pool") != "GOOD") & (pl.col("frac_tr_valid") >= 0.25), n_usable),
    ):
        cand = h.filter(cond).sort(["subject", "movie"])
        order = rng.permutation(cand.height)
        k = 0
        for i in order:
            r = cand.row(int(i), named=True)
            if r["subject"] in used:
                continue
            used.add(r["subject"])
            k += 1
            out.append(
                {
                    "label": f"{pool} {k}",
                    "pool": pool,
                    "subject": r["subject"],
                    "movie": r["movie"],
                    "encoding": r["encoding"],
                    "frac_tr_valid": r["frac_tr_valid"],
                    "r_ref": r["r_ref"],
                    "tier": r["tier_final"],
                }
            )
            if k == n:
                break
    return pl.DataFrame(out)


def asc_for(root: Path, subject: str, movie: str) -> Path:
    enc, tag = {
        "MOVIE1": ("AP", "MOV1"),
        "MOVIE2": ("PA", "MOV2"),
        "MOVIE3": ("PA", "MOV3"),
        "MOVIE4": ("AP", "MOV4"),
    }[movie]
    return (
        Path(root)
        / subject
        / "unprocessed"
        / "7T"
        / f"tfMRI_{movie}_{enc}"
        / "LINKED_DATA"
        / "EYETRACKER"
        / f"{subject}_7T_{tag}_eyetrack.asc"
    )


def clean(args: tuple[Path, str, str, dict]) -> dict:
    """The cleaned samples of one run over its movie TRs: time (s from TR 0), x, y (dva)."""
    root, subject, movie, pj = args
    params = ConservativeParams(**pj)
    s = load_run_samples(asc_for(root, subject, movie))
    tr = clean_conservative(
        s.time_ms,
        s.x_px,
        s.y_px,
        s.pupil,
        sampling_rate_hz=s.sampling_rate_hz,
        geometry=s.geometry,
        blink_intervals=s.blink_intervals,
        params=params,
    )
    grid = tr_grid(
        s.trialid,
        s.onset_ms,
        n_tr=NTR[movie],
        fit=params.synthetic_tr_grid,
        tr_clock_ms=params.tr_clock_ms,
        resid_max_ms=params.grid_resid_max_ms,
    )
    t0 = float(np.nanmin(grid.onset_ms))
    t1 = float(np.nanmax(grid.onset_ms)) + 1000.0
    keep = (tr.time_ms >= t0) & (tr.time_ms < t1)
    return {
        "t": (tr.time_ms[keep] - t0) / 1000.0,
        "x": tr.x_dva[keep],
        "y": tr.y_dva[keep],
        "kept": float(np.isfinite(tr.x_dva[keep]).sum() / (NTR[movie] * s.sampling_rate_hz)),
        "sr": s.sampling_rate_hz,
        "grid": grid.mode,
    }


def rest_spans(movie: str) -> list[tuple[int, int]]:
    seg = segments.build_segment_table(movie, NTR[movie])["segment"].to_numpy() == "rest"
    e = np.flatnonzero(np.diff(np.r_[0, seg.astype(np.int8), 0]))
    return list(zip(e[::2].tolist(), e[1::2].tolist(), strict=True))


def draw(fig: plt.Figure, gs, row: dict, d: dict) -> None:
    color = INK if row["pool"] == "GOOD" else MUTED
    head = (
        f"{row['label']} · {row['movie']} ({row['encoding']}) · {d['sr']:.0f} Hz · "
        f"{100 * d['kept']:.0f}% of the movie's samples kept · "
        f"{100 * row['frac_tr_valid']:.0f}% of TRs kept"
    )
    for j, (ax_name, lab) in enumerate((("x", "x (dva, + right)"), ("y", "y (dva, + up)"))):
        for k, (lo, hi) in enumerate(((0, NTR[row["movie"]]), ZOOM_S)):
            ax = fig.add_subplot(gs[j, k])
            m = (d["t"] >= lo) & (d["t"] < hi)
            for a, b in rest_spans(row["movie"]):
                if b > lo and a < hi:
                    ax.axvspan(max(a, lo), min(b, hi), color=GRID, lw=0, zorder=0)
            if k == 1:
                ax.plot(d["t"][m], d[ax_name][m], color=color, lw=0.8, rasterized=True)
            else:
                ax.plot(d["t"][m], d[ax_name][m], color=color, lw=0.35, rasterized=True)
            ax.set_xlim(lo, hi)
            ax.set_ylim(-10, 10)
            ax.axhline(0, color=INK2, lw=0.5, alpha=0.5, zorder=1)
            if k == 0:
                ax.set_ylabel(lab)
            if j == 1:
                ax.set_xlabel(
                    "time from movie start (s)"
                    if k == 0
                    else f"zoom: {ZOOM_S[0]:.0f}–{ZOOM_S[1]:.0f} s"
                )
            else:
                ax.tick_params(labelbottom=False)
            if j == 0 and k == 0:
                ax.set_title(head, loc="left")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-good", type=int, default=7)
    ap.add_argument("--n-usable", type=int, default=7)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out", type=Path, default=Path("results/figures/example_traces"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="HCP unprocessed root (default: paths.hcp_raw_root in the project config)",
    )
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    pj = json.loads((GM / "conservative" / "params.json").read_text())
    root = args.raw_root or Path(load_project_config().paths.hcp_raw_root)
    runs = pick(args.n_good, args.n_usable, args.seed)
    runs.write_csv(args.out / "example_traces_key.tsv", separator="\t")
    with ProcessPoolExecutor(args.jobs) as ex:
        data = list(
            ex.map(
                clean, [(root, r["subject"], r["movie"], pj) for r in runs.iter_rows(named=True)]
            )
        )
    note = (
        "In-scanner EyeLink, HCP 7T movies, after the conservative clean (missing, off-screen, "
        "blink and >1000°/s samples removed with a 150 ms dead zone; no interpolation, no "
        "recentring). Native sample rate, before TR binning. Grey bands: rest blocks. "
        "GOOD = Stage-A GOOD tier (black); usable = not GOOD, ≥25% TRs kept (grey)."
    )
    with plt.rc_context(STYLE), PdfPages(args.out / "example_traces.pdf") as pdf:
        for row, d in zip(runs.iter_rows(named=True), data, strict=True):
            fig = plt.figure(figsize=(14, 4.2), constrained_layout=True)
            gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1])
            draw(fig, gs, row, d)
            fig.text(0.0, -0.02, note, fontsize=7.5, color=INK2, wrap=True, ha="left", va="top")
            pdf.savefig(fig, bbox_inches="tight", dpi=200)
            fig.savefig(
                args.out / f"{row['label'].replace(' ', '_')}.png", bbox_inches="tight", dpi=130
            )
            plt.close(fig)
    print(runs.select("label", "movie", "encoding", "frac_tr_valid", "r_ref"))
    print(f"wrote {args.out}/example_traces.pdf and one PNG per run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
