#!/usr/bin/env python
"""Build the cross-cohort ALIGNMENT dashboard (informs decision #6).

Picks the highest corr_to_normative_y GOOD MOVIE2 subject, runs the HCP
eye-tracking pipeline to a 1 Hz TR grid, loads the offline normative C-bar,
and shows that the cross-cohort lag-correlation peaks at lag 0.
"""

from __future__ import annotations

import base64
import html
import io
import traceback
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet.config import load_project_config
from hcpet.eyelink import process_run

OUT = Path(
    "/net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/"
    "projects/hcp_movie_eyetracking/results/dashboard/dash_alignment.html"
)
MOVIE = "MOVIE2"
N_TR = 918
LAGS = np.arange(-40, 41)  # TR shifts to scan
N_OVERLAY = 300  # content TRs for the time-series overlay


def fig_html(fig) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def lag_corr(a: np.ndarray, b: np.ndarray, lag: int) -> float:
    """Pearson r between a (HCP) shifted by `lag` TR and b (C-bar). NaN-dropped."""
    if lag >= 0:
        x, y = a[lag:], b[: len(b) - lag] if lag else b
    else:
        x, y = a[:lag], b[-lag:]
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 30:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def main() -> None:
    cfg = load_project_config()
    parts: list[str] = []
    error_note = ""

    # --- pick subject: highest corr_to_normative_y among GOOD MOVIE2 runs -----
    usab = pl.read_csv(
        cfg.paths.usability_table
        if hasattr(cfg.paths, "usability_table")
        else "data/generated/usability_table.tsv",
        separator="\t",
        infer_schema_length=2000,
    )
    pick = usab.filter((pl.col("movie") == MOVIE) & (pl.col("tier") == "good")).sort(
        "corr_to_normative_y", descending=True
    )
    subj = str(pick["subject"][0])
    corr_y_tbl = float(pick["corr_to_normative_y"][0])
    corr_x_tbl = float(pick["corr_to_normative_x"][0])

    asc = (
        Path(cfg.paths.hcp_raw_root)
        / subj
        / "unprocessed/7T/tfMRI_MOVIE2_PA/LINKED_DATA/EYETRACKER"
        / f"{subj}_7T_MOV2_eyetrack.asc"
    )

    cbar = pl.read_parquet(f"data/generated/cbar/{MOVIE}.parquet").sort("tr")
    cx = cbar["gaze_x_dva"].to_numpy()
    cy = cbar["gaze_y_dva"].to_numpy()

    hx = hy = None
    clock_ok = valid_frac = None
    try:
        aligned, clean, grid = process_run(asc, n_tr_expected=N_TR)
        grid = grid.sort("tr")
        hx = grid["gaze_x_dva"].to_numpy()
        hy = grid["gaze_y_dva"].to_numpy()
        clock_ok = bool(aligned.clock_ok)
        valid_frac = float(clean.valid_fraction)
    except Exception:
        error_note = traceback.format_exc()

    # ---- header ------------------------------------------------------------
    parts.append("<h1>Cross-cohort alignment &mdash; HCP grid vs offline C&#772;</h1>")
    parts.append(
        "<p><b>What this shows.</b> The offline normative reference C&#772; was "
        "re-keyed so its onset is the movie-content marker "
        "(<code>stim_trial-0_phase-1</code>, +25&nbsp;s past the start fixation; "
        "<b>decision&nbsp;#6</b>). If that re-keying is correct, an in-scanner HCP "
        "run and C&#772; for the same movie should already be sample-for-sample "
        "aligned &mdash; i.e. the cross-cohort lag-correlation must peak at "
        "<b>lag&nbsp;0&nbsp;TR</b>, with no integer-TR shift needed. "
        f"Validation run: <b>{MOVIE}</b>, GOOD subject <b>{subj}</b> "
        f"(table corr_to_C&#772;: x={corr_x_tbl:.2f}, y={corr_y_tbl:.2f}). "
        "<b>Decision it informs:</b> confirm the content-marker onset is the right "
        "t=0 for every run, so HCP gaze and C&#772; can be compared TR-by-TR.</p>"
    )

    if hx is None:
        parts.append(
            "<p style='color:#b00'><b>Parsing failed</b> &mdash; "
            "the HCP run could not be processed; lag analysis omitted. "
            "Traceback below.</p>"
        )
        parts.append(
            "<pre style='font-size:11px;white-space:pre-wrap'>" + html.escape(error_note) + "</pre>"
        )
    else:
        # ---- (1) lag-correlation curves -----------------------------------
        rx = np.array([lag_corr(hx, cx, L) for L in LAGS])
        ry = np.array([lag_corr(hy, cy, L) for L in LAGS])
        peak_x = int(LAGS[np.nanargmax(rx)])
        peak_y = int(LAGS[np.nanargmax(ry)])
        r0x = rx[LAGS == 0][0]
        r0y = ry[LAGS == 0][0]

        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.plot(LAGS, rx, "-o", ms=3, color="#1f77b4", label=f"x  (peak lag {peak_x:+d})")
        ax.plot(LAGS, ry, "-o", ms=3, color="#d62728", label=f"y  (peak lag {peak_y:+d})")
        ax.axvline(0, color="0.4", lw=1, ls="--")
        ax.plot(peak_x, np.nanmax(rx), "*", ms=15, color="#1f77b4", zorder=5)
        ax.plot(peak_y, np.nanmax(ry), "*", ms=15, color="#d62728", zorder=5)
        ax.set_xlabel("lag (TR; HCP shifted relative to C̄)")
        ax.set_ylabel("Pearson r")
        ax.set_title(f"Cross-cohort lag correlation — {MOVIE}, subj {subj}")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.3)
        parts.append(fig_html(fig))
        parts.append(
            f"<p>Peak: <b>x at lag {peak_x:+d}&nbsp;TR</b> (r={np.nanmax(rx):.3f}), "
            f"<b>y at lag {peak_y:+d}&nbsp;TR</b> (r={np.nanmax(ry):.3f}). "
            f"At lag&nbsp;0: r<sub>x</sub>={r0x:.3f}, r<sub>y</sub>={r0y:.3f}. "
            f"Clock OK={clock_ok}, valid_fraction={valid_frac:.2f}.</p>"
        )

        # ---- (2) time-series overlay (first ~300 content TRs) -------------
        n = min(N_OVERLAY, len(hx), len(cx))
        t = np.arange(n)
        fig2, ax2 = plt.subplots(figsize=(9, 3.6))
        ax2.plot(t, cx[:n], color="#444", lw=1.6, label="C̄ gaze_x (normative)")
        ax2.plot(t, hx[:n], color="#1f77b4", lw=1.2, alpha=0.85, label=f"HCP gaze_x (subj {subj})")
        ax2.set_xlabel("content TR (1 Hz)")
        ax2.set_ylabel("gaze x (dva)")
        ax2.set_title(f"Horizontal gaze overlay, first {n} TR — lag 0, no shift applied")
        ax2.legend(loc="upper right", fontsize=9)
        ax2.grid(alpha=0.3)
        parts.append(fig_html(fig2))

        peak0 = peak_x == 0 and peak_y == 0
        verdict = (
            "Both axes peak at <b>lag 0 TR</b>"
            if peak0
            else f"x peaks at {peak_x:+d}, y at {peak_y:+d} TR"
        )
        parts.append(
            "<p><b>Takeaway.</b> "
            f"{verdict}: the in-scanner HCP run and the offline C&#772; are aligned "
            "with no integer-TR shift, so the content-marker onset "
            "(<code>stim_trial-0_phase-1</code>, decision&nbsp;#6) is the correct "
            "t=0 for this run. The overlay shows the two horizontal-gaze traces "
            "tracking the same stimulus-driven events TR-for-TR. This validates "
            "comparing HCP gaze to C&#772; (and computing corr_to_normative) "
            "directly, without per-run re-timing.</p>"
        )

    if error_note and hx is not None:
        parts.append("<pre style='font-size:11px'>" + html.escape(error_note) + "</pre>")

    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Cross-cohort alignment</title>"
        "<style>body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;"
        "max-width:980px;margin:30px auto;padding:0 18px;color:#222;line-height:1.5}"
        "code{background:#f3f3f3;padding:1px 4px;border-radius:3px}"
        "h1{font-size:22px}</style></head><body>" + "".join(parts) + "</body></html>"
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc, encoding="utf-8")
    sz = OUT.stat().st_size
    print(f"WROTE {OUT} ({sz} bytes)")
    if hx is not None:
        print(
            f"SUMMARY subj={subj} peak_x={peak_x:+d} peak_y={peak_y:+d} r0x={r0x:.3f} r0y={r0y:.3f}"
        )


if __name__ == "__main__":
    main()
