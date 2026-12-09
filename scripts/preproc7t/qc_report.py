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

CFG = yaml.safe_load(Path("configs/preproc7t.yaml").read_text())
OUT = Path(CFG["out_dir"])
BOX = Path(CFG["box_dir"])
DASH = Path("results/dashboard/dash_preproc7t.html")
SUBJ = {"subject": pl.String}
AP_C, PA_C = "#2a6fb0", "#c2571a"


def fig_html(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f"<img src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>"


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


def overlay(session: str, runs: pl.DataFrame) -> plt.Figure | None:
    """AP (blue) vs PA (orange) SBRef edges on a sagittal slice through one eye."""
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
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
    for ax, kind, title in zip(
        axes, ("sbref_rigid", "sbref_dc"), ("rigid only (distorted)", "after topup"), strict=True
    ):
        for enc, col in (("AP", AP_C), ("PA", PA_C)):
            run = rr.filter(pl.col("encoding") == enc)["run"][0]
            img = np.asanyarray(nib.load(OUT / "runs" / run / f"{kind}.nii.gz").dataobj, np.float32)
            sl = img[x].T
            sl = sl / (np.percentile(sl, 99.5) + 1e-6)
            if enc == "AP":
                ax.imshow(sl, cmap="gray", origin="lower", vmin=0, vmax=1)
            ax.contour(sl, levels=[0.35], colors=col, linewidths=0.8, origin="lower")
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
    fig.suptitle(f"{session}: AP (blue) vs PA (orange) SBRef, sagittal x={x}", fontsize=9)
    return fig


def main() -> int:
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
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        for enc, col in (("AP", AP_C), ("PA", PA_C)):
            d = done.filter(pl.col("encoding") == enc)
            axes[0].hist(d["fd_median"], bins=40, histtype="step", color=col, label=enc)
            axes[1].hist(d["max_trans_mm"], bins=40, histtype="step", color=col, label=enc)
        axes[0].set_xlabel("median framewise displacement per run (mm)")
        axes[1].set_xlabel("maximum translation from the first volume (mm)")
        for ax in axes:
            ax.set_ylabel("runs")
            ax.legend(frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
        parts.append(fig_html(fig))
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
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.scatter(b, a, s=10, color="#444", alpha=0.7)
        hi = float(max(b.max(), a.max())) * 1.05
        ax.plot([0, hi], [0, hi], color="#aaa", lw=1)
        ax.set_xlabel("AP-PA offset, rigid only (mm)")
        ax.set_ylabel("after correction (mm)")
        ax.spines[["top", "right"]].set_visible(False)
        parts.append(fig_html(fig))
        order = s2.sort("resid_mm_after")
        picks = {order["session"][0], order["session"][order.height // 2], order["session"][-1]}
        parts.append(
            "<p class='note'>Examples (smallest, median and largest residual after correction):</p>"
        )
        for s in sorted(picks):
            f = overlay(s, rq)
            if f is not None:
                parts.append(fig_html(f))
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
        fig, ax = plt.subplots(figsize=(6, 3))
        for enc, col in (("AP", AP_C), ("PA", PA_C)):
            ax.hist(
                e.filter(pl.col("encoding") == enc)["eye_ratio_mean"],
                bins=40,
                histtype="step",
                color=col,
                label=enc,
            )
        ax.set_xlabel("eye / superior-brain intensity, corrected run mean")
        ax.set_ylabel("runs")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        parts.append(fig_html(fig))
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
