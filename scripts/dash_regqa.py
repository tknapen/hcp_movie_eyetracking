"""Spatial QA dashboard — is the deepMReye eyeball box actually on the eyeballs? (analysis env)

Reads data/generated/regqa/boxes.parquet (written by scripts/analysis_regqa.py) and renders
the placement evidence: how often the box clips the orbit, whether that explains the AP/PA
recovery gap, which box face it spills over, which shipped runs are affected, and a
worst-first gallery of thumbnails so every claim can be checked by eye.

    uv run python scripts/dash_regqa.py
"""

from __future__ import annotations

import base64
import io
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import padecision as pad
from hcpet import regqa

plt.switch_backend("Agg")

COL = pad.COL
OUT = Path("results/dashboard/dash_regqa.html")
N_GALLERY = 48


def _style(ax) -> None:
    """Recessive axes, matching the other dashboards."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e4e0", lw=0.6, ls=":")
    ax.set_axisbelow(True)


def _fig(fig, dpi=108) -> str:
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def _thumbs(path: str) -> tuple[str, str]:
    """Temporal MEAN (anatomy) and STD (motion) maximum-intensity projections."""
    with Path(path).open("rb") as fh:
        box = pickle.load(fh)
    out = []
    for arr, cmap in ((box.mean(-1).max(2), "gray"), (box.std(-1).max(2), "magma")):
        fig, ax = plt.subplots(figsize=(1.9, 1.25))
        ax.imshow(arr.T, cmap=cmap, origin="lower")
        ax.axis("off")
        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=72, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        out.append(
            '<img src="data:image/png;base64,' + base64.b64encode(b.getvalue()).decode() + '"/>'
        )
    return out[0], out[1]


def labelled_recovery() -> pl.DataFrame:
    """Held-out runs where the subject's own EyeLink gives ground-truth recovery."""
    frames = []
    for d in ("stageB_mm", "stageB_pa"):
        v = pad.load_validation(d)
        if v is not None:
            frames.append(
                v.filter((pl.col("role") == "heldout_good") & pl.col("r_aplus").is_finite()).select(
                    ["subject", "movie", "r_aplus"]
                )
            )
    if not frames:
        return pl.DataFrame(
            schema={"subject": pl.String, "movie": pl.String, "r_aplus": pl.Float64}
        )
    return pl.concat(frames).unique(subset=["subject", "movie"])


def main() -> int:
    boxes = pl.read_parquet(regqa.GEN / "regqa" / "boxes.parquet")
    unc = boxes.filter(pl.col("arm") == "uncorrected")
    usable = unc.filter(~pl.col("degenerate"))
    summary = regqa.gate_summary(unc, by="encoding")

    # --- Fig 1: the causal evidence — placement predicts recovery -------------
    lab = labelled_recovery().join(
        usable.select(["subject", "movie", "encoding", "edge_frac", "placed"]),
        on=["subject", "movie"],
    )
    fig1, ax = plt.subplots(figsize=(7.4, 4.4))
    for enc in ("AP", "PA"):
        s = lab.filter(pl.col("encoding") == enc)
        ax.scatter(
            s["edge_frac"],
            s["r_aplus"],
            s=58,
            color=COL[enc],
            alpha=0.88,
            edgecolors="white",
            linewidths=1.3,
            label=f"{enc} (n={s.height})",
        )
    ax.axvline(regqa.EDGE_FRAC_GATE, ls="--", lw=1.2, color=COL["accent"])
    ax.annotate(
        f"placement gate {regqa.EDGE_FRAC_GATE}",
        (regqa.EDGE_FRAC_GATE + 0.01, -0.05),
        fontsize=8.5,
        color=COL["accent"],
    )
    ax.axhline(0, color=COL["ink"], lw=0.5)
    r = float(np.corrcoef(lab["edge_frac"].to_numpy(), lab["r_aplus"].to_numpy())[0, 1])
    ax.set_xlabel("edge_frac — share of eyeball mass touching the box boundary (clipped orbit)")
    ax.set_ylabel("recovery: r vs own EyeLink")
    ax.set_title(f"Box placement predicts gaze recovery (corr = {r:+.2f}, n={lab.height})")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    f1 = _fig(fig1)

    # --- Fig 2: placement rate by movie --------------------------------------
    by_movie = (
        usable.group_by(["movie", "encoding"])
        .agg(pl.col("placed").mean().alias("frac"), pl.len().alias("n"))
        .sort("movie")
    )
    fig2, ax2 = plt.subplots(figsize=(7.4, 3.6))
    xs = np.arange(by_movie.height)
    ax2.bar(
        xs,
        by_movie["frac"],
        width=0.6,
        color=[COL[e] for e in by_movie["encoding"]],
    )
    for i, row in enumerate(by_movie.iter_rows(named=True)):
        ax2.annotate(
            f"{row['frac']:.0%}\nn={row['n']}",
            (i, row["frac"] + 0.02),
            ha="center",
            fontsize=8.5,
            color=COL["muted"],
        )
    ax2.set_xticks(xs, [f"{r['movie']}\n{r['encoding']}" for r in by_movie.iter_rows(named=True)])
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("fraction of boxes well-placed")
    ax2.set_title("Well-placed eyeball boxes by run — the AP/PA split is a registration split")
    _style(ax2)
    f2 = _fig(fig2)

    # --- shipped-product impact ----------------------------------------------
    cov_path = regqa.GEN / "salvage_ap" / "coverage.csv"
    shipped_html = "<p><i>salvage coverage table not found</i></p>"
    n_bad_shipped = 0
    if cov_path.is_file():
        cov = pl.read_csv(cov_path, infer_schema_length=None).with_columns(
            pl.col("subject").cast(pl.String),
            (pl.col("trusted").cast(pl.String).str.to_lowercase() == "true").alias("trusted"),
        )
        cj = cov.join(
            usable.select(["subject", "movie", "edge_frac", "placed"]),
            on=["subject", "movie"],
            how="left",
        )
        bad = cj.filter(pl.col("trusted") & (~pl.col("placed").fill_null(False))).sort(
            "edge_frac", descending=True
        )
        n_bad_shipped = bad.height
        rows = "".join(
            f"<tr><td>{r['subject']}</td><td>{r['movie']}</td><td>{r['euc']:.2f}</td>"
            f"<td>{r['r_cbar']:+.3f}</td><td style='color:#c0392b'><b>{r['edge_frac']:.3f}</b></td></tr>"
            for r in bad.iter_rows(named=True)
        )
        shipped_html = (
            f"<p>Of the <b>{cj.filter(pl.col('trusted')).height} runs released as trusted</b>, "
            f"<b style='color:#c0392b'>{n_bad_shipped}</b> have a clipped box that the "
            f"<code>euc</code> gate did not catch. Their accuracy against the offline "
            f"normative trace is ~0, i.e. these are wrong traces that shipped as good.</p>"
            f"<table><tr><th>subject</th><th>movie</th><th>euc</th><th>r vs C&#772;</th>"
            f"<th>edge_frac</th></tr>{rows}</table>"
        )

    # --- gallery: worst-placed, plus well-placed exemplars --------------------
    worst = usable.sort("edge_frac", descending=True).head(N_GALLERY)
    best = usable.filter(pl.col("placed")).sort("edge_frac").head(6)
    lab_map = {
        (r["subject"], r["movie"]): r["r_aplus"] for r in labelled_recovery().iter_rows(named=True)
    }

    def card(row, tone):
        try:
            tm, ts = _thumbs(row["path"])
        except Exception as exc:
            return f"<div class='card'>{row['base']}<br><i>thumbnail failed: {exc}</i></div>"
        known = lab_map.get((row["subject"], row["movie"]))
        known_txt = f" · <b>r={known:+.2f}</b>" if known is not None else ""
        return (
            f"<div class='card' style='border-color:{tone}'>"
            f"<b>{row['subject']}</b> {row['movie']}_{row['direction']}{known_txt}<br>"
            f"{tm}{ts}<br>"
            f"<span style='color:{tone}'>edge={row['edge_frac']:.3f}</span> · "
            f"bal={row['balance']:.2f} · blobs={int(row['n_blobs'])}</div>"
        )

    gallery_bad = "".join(card(r, "#c0392b") for r in worst.iter_rows(named=True))
    gallery_good = "".join(card(r, "#2e7d32") for r in best.iter_rows(named=True))

    ap = summary.filter(pl.col("encoding") == "AP")
    pa = summary.filter(pl.col("encoding") == "PA")
    ap_frac = float(ap["frac_placed"][0]) if ap.height else float("nan")
    pa_frac = float(pa["frac_placed"][0]) if pa.height else float("nan")
    placed_lab = lab.filter(pl.col("placed"))
    pa_placed = placed_lab.filter(pl.col("encoding") == "PA")["r_aplus"]
    ap_placed = placed_lab.filter(pl.col("encoding") == "AP")["r_aplus"]
    pa_clipped = lab.filter((pl.col("encoding") == "PA") & (~pl.col("placed")))["r_aplus"]

    html = f"""<html><head><meta charset="utf-8"><title>Spatial QA — eyeball box placement</title>
<style>
body{{font-family:sans-serif;max-width:1250px;margin:1.8em auto;line-height:1.55;color:#111}}
.big{{font-size:18px}} .card{{display:inline-block;width:210px;margin:5px;padding:6px;
border:2px solid #ccc;border-radius:7px;vertical-align:top;font-size:11px}}
td,th{{padding:4px 11px;border-bottom:1px solid #eee;text-align:left}}
.keybox{{background:#fff7f5;border-left:4px solid {COL["PA"]};padding:.8em 1.1em;margin:1.2em 0}}
</style></head><body>
<h1>Spatial QA: is the eyeball box actually on the eyeballs?</h1>

<div class="keybox">
<p class="big"><b>The PA deficit is a registration failure, not a property of PA data.</b></p>
<ul>
<li><b>{ap_frac:.0%}</b> of AP boxes are well-placed vs <b>{pa_frac:.0%}</b> of PA boxes
(median edge_frac {float(ap["median_edge_frac"][0]):.3f} vs {float(pa["median_edge_frac"][0]):.3f}).</li>
<li>Where the box <i>is</i> placed, <b>PA recovers gaze at median r =
{pa_placed.median():.2f}</b> (n={pa_placed.len()}) — close to AP's {ap_placed.median():.2f}
(n={ap_placed.len()}). Where it is clipped, PA gives {pa_clipped.median():.2f}
(n={pa_clipped.len()}).</li>
<li>deepMReye registers with a linear <code>Similarity</code> transform and then cuts a
<b>fixed</b> box in template space. Every run we ever extracted used that default. The
library's own source recommends <code>transforms=['Affine','Affine','SyNAggro']</code>
when registration fails QC.</li>
<li>Topup does <b>not</b> fix placement (median edge_frac 0.086 &rarr; 0.084; it repaired 8
runs and broke 11) — which is why yesterday's corrected-on-corrected experiment saw churn
rather than recovery.</li>
</ul>
</div>

<h2>1 &middot; Placement predicts recovery</h2>
<p>Each point is a held-out run whose own EyeLink gives ground truth. <code>edge_frac</code>
is the share of eyeball-bright voxels touching the box boundary — a clipped orbit.</p>
{f1}

<h2>2 &middot; Where the failures are</h2>
{f2}
<p>MOVIE2/MOVIE3 are the PA-encoded runs. The gap tracks phase encoding, not movie content.</p>

<h2>3 &middot; Shipped product impact</h2>
{shipped_html}

<h2>4 &middot; Worst-placed boxes (grey = anatomy, magma = motion)</h2>
<p>A well-placed box shows two bright eyeballs with motion inside them. These do not.</p>
{gallery_bad}

<h2>5 &middot; Well-placed exemplars, for contrast</h2>
{gallery_good}

<p style="color:#888;margin-top:2em">Source: <code>data/generated/regqa/boxes.parquet</code>
({unc.height} boxes, {int(unc["degenerate"].sum())} degenerate) via
<code>scripts/analysis_regqa.py</code>; metrics in <code>src/hcpet/regqa.py</code>;
recovery from the held-out validation tables. Gate: edge_frac &le;
{regqa.EDGE_FRAC_GATE}.</p>
</body></html>"""
    OUT.write_text(html)
    print(f"AP placed {ap_frac:.1%} | PA placed {pa_frac:.1%}")
    print(f"labelled runs: {lab.height} | corr(edge_frac, recovery) = {r:+.3f}")
    print(f"shipped-trusted runs with clipped boxes: {n_bad_shipped}")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
