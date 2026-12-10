"""Aggregate the HCP 7T preprocessing QC into tables and a dashboard (analysis env).

    uv run python scripts/preproc7t/qc_report.py

Reads data/generated/preproc7t/qc/<session>.json (scripts/preproc7t/qc_session.py) and writes
qc_runs.tsv, qc_sessions.tsv next to them and results/dashboard/dash_preproc7t.html:
head motion per run (mcflirt to the SBRef), the topup check per session (AP vs PA SBRef
agreement inside the eyes, rigid-only vs corrected), example overlays, and a link to every
deepMReye registration report of the corrected boxes.
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import polars as pl
import yaml

from hcpet.viz import (
    ENC,
    INK,
    STYLE,
    plot_contour_overlay,
    plot_identity_scatter,
    plot_step_hists,
)

CFG = yaml.safe_load(Path("configs/preproc7t.yaml").read_text())
OUT = Path(CFG["out_dir"])
BOX = Path(CFG["box_dir"])
DASH = Path("results/dashboard/dash_preproc7t.html")
SUBJ = {"subject": pl.String}


def fig_html(fig: plt.Figure, alt: str = "") -> str:
    """The figure as an embedded SVG image (vector: sharp at any zoom)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", dpi=150)
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode()
    return (
        f"<img style='max-width:100%;height:auto;display:block;margin:.6em 0' "
        f"alt='{html.escape(alt, quote=True)}' src='data:image/svg+xml;base64,{data}'>"
    )


def table_html(df: pl.DataFrame, digits: int = 3, raw: set[str] | None = None) -> str:
    raw = raw or set()
    head = "".join(f"<th>{html.escape(c)}</th>" for c in df.columns)
    body = []
    for row in df.iter_rows():
        cells = []
        for c, v in zip(df.columns, row, strict=True):
            if c in raw:
                cells.append(f"<td>{v}</td>")
            elif isinstance(v, float):
                cells.append(f"<td>{v:.{digits}f}</td>")
            else:
                cells.append(f"<td>{html.escape(str(v))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def collect() -> tuple[pl.DataFrame, pl.DataFrame]:
    runs, sessions = [], []
    for f in sorted((OUT / "qc").glob("*.json")):
        q = json.loads(f.read_text())
        sessions.append({k: v for k, v in q.items() if k != "runs"})
        for run, r in q["runs"].items():
            runs.append({"run": run, "session": q["session"], **r})
    table = pl.read_csv(OUT / "runs.tsv", separator="\t", schema_overrides=SUBJ)
    rq = pl.DataFrame(runs) if runs else pl.DataFrame(schema={"run": pl.String})
    rq = table.select("run", "subject", "movie", "encoding", "session", "in_cv").join(
        rq.drop("session", "encoding", "movie", strict=False), on="run", how="left"
    )
    rq = rq.with_columns(
        pl.col("run")
        .map_elements(lambda r: (BOX / f"mask_{r}.p").is_file(), return_dtype=pl.Boolean)
        .alias("box"),
        pl.col("run")
        .map_elements(lambda r: (BOX / f"report_{r}.html").is_file(), return_dtype=pl.Boolean)
        .alias("report"),
    )
    sq = pl.DataFrame(sessions) if sessions else pl.DataFrame(schema={"session": pl.String})
    return rq, sq


def overlay(session: str, runs: pl.DataFrame, what: str) -> plt.Figure | None:
    """AP vs PA SBRef edges on a sagittal slice through one eye, before and after topup."""
    rr = runs.filter(pl.col("session") == session)
    if set(rr["encoding"]) != {"AP", "PA"}:
        return None
    from hcpet.preproc7t import eye_mask

    se = np.asanyarray(
        nib.load(OUT / "topup" / session / "se_undistorted_mean.nii.gz").dataobj, np.float32
    )
    eyes = eye_mask(se)
    if not eyes.any():
        return None
    x = int(np.median(np.nonzero(eyes)[0][np.nonzero(eyes)[0] < se.shape[0] // 2]))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), constrained_layout=True)
    for ax, kind, title in zip(
        axes, ("sbref_rigid", "sbref_dc"), ("Rigid alignment only", "After topup"), strict=True
    ):
        sl = {}
        for enc in ("AP", "PA"):
            run = rr.filter(pl.col("encoding") == enc)["run"][0]
            img = np.asanyarray(nib.load(OUT / "runs" / run / f"{kind}.nii.gz").dataobj, np.float32)
            sl[enc] = img[x].T / (np.percentile(img[x], 99.5) + 1e-6)
        plot_contour_overlay(sl["AP"], sl, colors=ENC, level=0.35, ax=ax, title=title)
    handles = [plt.Line2D([], [], color=ENC[e], lw=2, label=f"{e} SBRef edge") for e in ENC]
    fig.legend(handles=handles, loc="outside lower left", ncol=2)
    fig.suptitle(f"{what}: session {session}, sagittal slice x = {x}", x=0.0, ha="left")
    return fig


def main() -> int:
    with plt.rc_context(STYLE):
        return build()


def build() -> int:
    rq, sq = collect()
    rq.write_csv(OUT / "qc_runs.tsv", separator="\t")
    sq.write_csv(OUT / "qc_sessions.tsv", separator="\t")
    done = rq.filter(pl.col("fd_median").is_not_null()) if "fd_median" in rq.columns else rq[:0]
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>HCP 7T preprocessing QC</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;"
        "color:#222;line-height:1.45}table{border-collapse:collapse;font-size:12px;margin:.6em 0}"
        "td,th{border:1px solid #ccc;padding:3px 7px;text-align:right}th{background:#f3f3f3}"
        "td:first-child,th:first-child{text-align:left}h2{margin-top:1.8em;border-bottom:1px solid #ddd}"
        ".note{color:#555;font-size:13px}</style></head><body>",
        "<h1>HCP 7T movie EPIs: realignment + topup before deepMReye</h1>",
        "<p class='note'>Every volume is rigidly realigned to its run's SBRef (mcflirt), the SBRef is "
        "aligned (6 dof) to the first spin-echo volume of the same phase encoding, and topup's warp "
        "of that volume takes it to the undistorted SE space: one spline resampling per volume, "
        "times topup's Jacobian (HCP's TopupPreprocessingAll / OneStepResampling, kept native). "
        "Design: docs/preproc7t.md.</p>",
        f"<p><b>{done.height}</b> of {rq.height} runs realigned and corrected; "
        f"<b>{int(rq['box'].sum())}</b> deepMReye boxes; {sq.height} sessions QC'd.</p>",
    ]
    if done.height:
        motion_tab = (
            done.group_by("encoding")
            .agg(
                pl.len().alias("runs"),
                pl.col("fd_median").median().alias("FD median (mm)"),
                pl.col("fd_p95").median().alias("FD p95 (mm)"),
                pl.col("max_trans_mm").median().alias("max transl. (mm)"),
                pl.col("max_trans_mm").quantile(0.9).alias("max transl. p90"),
                pl.col("max_rot_deg").median().alias("max rot. (deg)"),
                (pl.col("max_trans_mm") > 3).sum().alias("runs > 3 mm"),
            )
            .sort("encoding")
        )
        parts += ["<h2>Head motion (mcflirt to the SBRef)</h2>", table_html(motion_tab)]
        by = {e: done.filter(pl.col("encoding") == e) for e in ENC}
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
        fd = np.concatenate([d["fd_median"].to_numpy() for d in by.values()])
        plot_step_hists(
            {e: d["fd_median"].to_numpy() for e, d in by.items()},
            colors=ENC,
            bins=np.linspace(0, float(np.nanmax(fd)) * 1.02, 41),
            ax=axes[0],
            xlabel="median framewise displacement per run (mm)",
        )
        mt = np.concatenate([d["max_trans_mm"].to_numpy() for d in by.values()])
        plot_step_hists(
            {e: d["max_trans_mm"].to_numpy() for e, d in by.items()},
            colors=ENC,
            bins=np.geomspace(max(float(np.nanmin(mt)), 0.02), float(np.nanmax(mt)) * 1.05, 41),
            ax=axes[1],
            xlabel="largest translation from the first volume (mm, log scale)",
            logx=True,
        )
        parts += [
            fig_html(fig, "Distributions of head motion per run, AP and PA"),
            "<p class='note'>One count per run; triangles mark the medians.</p>",
        ]
        worst = done.sort("max_trans_mm", descending=True).head(15)
        parts += [
            "<p class='note'>Largest excursions:</p>",
            table_html(
                worst.select(
                    "run", "fd_median", "fd_p95", "frac_fd_gt_0p5", "max_trans_mm", "max_rot_deg"
                )
            ),
        ]
    if "resid_mm_after" in sq.columns and sq["resid_mm_after"].drop_nulls().len():
        s2 = sq.filter(pl.col("resid_mm_after").is_not_null())
        b, a = s2["resid_mm_before"].to_numpy(), s2["resid_mm_after"].to_numpy()
        parts += [
            "<h2>Topup: do the AP and PA runs of a session land in the same place?</h2>",
            "<p class='note'>Per session with both encodings. <b>Residual offset</b>: mean "
            "displacement over the head of a 6-dof flirt of the PA SBRef onto the AP SBRef, with "
            "rigid alignment only (the two encodings are distorted in opposite directions) and "
            "after correction. <b>Topup's own check</b>: r between its corrected AP and PA "
            "spin-echo volumes. The SBRef r values mix alignment with the PA eye's signal loss "
            f"(next section). Sessions: {s2.height}; offset smaller after correction in "
            f"{int((a < b).sum())}.</p>",
        ]
        summ = pl.DataFrame(
            {
                "measure": [
                    "residual AP-PA offset (mm)",
                    "AP-PA r, SBRef, head",
                    "AP-PA r, SBRef, eye surround",
                    "AP-PA r, topup-corrected SE, head",
                    "AP-PA r, topup-corrected SE, eye surround",
                ],
                "rigid only": [
                    float(np.median(b)),
                    s2["head_r_before"].median(),
                    s2["ring_r_before"].median(),
                    None,
                    None,
                ],
                "after correction": [
                    float(np.median(a)),
                    s2["head_r_after"].median(),
                    s2["ring_r_after"].median(),
                    s2["se_head_r"].median() if "se_head_r" in s2.columns else None,
                    s2["se_ring_r"].median() if "se_ring_r" in s2.columns else None,
                ],
            }
        )
        parts += ["<p class='note'>Medians over sessions:</p>", table_html(summ)]
        fig, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
        plot_identity_scatter(
            {"sessions": (b, a)},
            colors={"sessions": INK},
            ax=ax,
            xlabel="AP-PA offset, rigid alignment only (mm)",
            ylabel="AP-PA offset after topup (mm)",
            title=f"Residual AP-PA offset per session (n = {len(b)})",
            note=f"below the line (smaller after topup):\n{int((a < b).sum())} of {len(b)} sessions",
            lims=(0.0, float(np.ceil(max(b.max(), a.max())))),
        )
        parts.append(fig_html(fig, "Per session, AP-PA offset before and after topup"))
        order = s2.sort("resid_mm_after")
        picks = {
            order["session"][0]: "Smallest residual",
            order["session"][order.height // 2]: "Median residual",
            order["session"][-1]: "Largest residual",
        }
        parts.append(
            "<p class='note'>Examples: the sessions with the smallest, median and largest "
            "residual after correction.</p>"
        )
        for s, what in picks.items():
            f = overlay(s, rq, what)
            if f is not None:
                parts.append(fig_html(f, f"{what}: AP and PA SBRef edges, before and after topup"))
    if "eye_ratio_mean" in done.columns and done["eye_ratio_mean"].drop_nulls().len():
        e = done.filter(pl.col("eye_ratio_mean").is_not_null())
        tab = (
            e.group_by("encoding")
            .agg(
                pl.len().alias("runs"),
                pl.col("eye_ratio_sbref").median().alias("eye/brain, SBRef"),
                pl.col("eye_ratio_mean").median().alias("eye/brain, run mean"),
                pl.col("eye_ratio_mean").quantile(0.1).alias("run mean p10"),
                pl.col("eye_ratio_mean").quantile(0.9).alias("run mean p90"),
            )
            .sort("encoding")
        )
        pair = (
            e.group_by("subject", "encoding")
            .agg(pl.col("eye_ratio_mean").mean())
            .pivot(on="encoding", index="subject", values="eye_ratio_mean")
        )
        txt = ""
        if {"AP", "PA"} <= set(pair.columns):
            pr = pair.drop_nulls(["AP", "PA"])
            q = (pr["PA"] / pr["AP"]).to_numpy()
            txt = (
                f" Within subject (n = {pr.height}), PA / AP of the run-mean ratio: median "
                f"{np.median(q):.2f} (PA lower in {int((q < 1).sum())})."
            )
        parts += [
            "<h2>Eye signal after correction: AP vs PA</h2>",
            "<p class='note'>Mean intensity inside the eyes relative to the superior brain, in "
            "the corrected SBRef and in the corrected run mean (the series deepMReye sees). "
            "Spin echo keeps the eye's signal wherever the field moves it; gradient echo also "
            "loses it to dephasing where the field compresses the eye, which at the orbit is the "
            f"PA encoding. The BOLD mean is lower than the SBRef because the vitreous' long T1 "
            f"saturates at TR 1 s.{txt}</p>",
            table_html(tab),
        ]
        fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
        er = e["eye_ratio_mean"].to_numpy()
        plot_step_hists(
            {enc: e.filter(pl.col("encoding") == enc)["eye_ratio_mean"].to_numpy() for enc in ENC},
            colors=ENC,
            bins=np.linspace(0, float(np.nanmax(er)) * 1.02, 41),
            ax=ax,
            xlabel="eye / superior-brain intensity, corrected run mean",
        )
        parts.append(fig_html(fig, "Distribution of eye-to-brain intensity per run, AP and PA"))
    if done.height:
        rows = done.with_columns(
            pl.when(pl.col("report"))
            .then(
                pl.concat_str(
                    pl.lit("<a href='../../"),
                    pl.lit(str(BOX)),
                    pl.lit("/report_"),
                    pl.col("run"),
                    pl.lit(".html'>report</a>"),
                )
            )
            .otherwise(pl.lit("—"))
            .alias("deepMReye")
        ).sort("run")
        parts += [
            "<h2>Every run</h2><p class='note'>deepMReye 0.5.0's registration report of the "
            "corrected series (links work from a checkout with data/generated).</p>",
            table_html(
                rows.select(
                    "run",
                    "in_cv",
                    "fd_median",
                    "max_trans_mm",
                    "max_rot_deg",
                    "eye_ratio_mean",
                    "box",
                    "deepMReye",
                ),
                raw={"deepMReye"},
            ),
        ]
    parts.append("</body></html>")
    DASH.parent.mkdir(parents=True, exist_ok=True)
    DASH.write_text("\n".join(parts))
    print(f"{done.height} runs, {sq.height} sessions -> {DASH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
