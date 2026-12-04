"""Data assembly for the project-status site (``scripts/build_status_site.py``).

Every number the status pages show is computed here from the generated tables, so the
page itself only draws. Nothing here trains, predicts or re-scores: it reads

- ``data/generated/regqa/boxes.parquet`` — box placement QA, old (Similarity) and new
  (Affine+SyNAggro) registration arms;
- ``data/generated/stageB_*/validation_mm.csv`` — held-out and salvage scores per model;
- ``data/generated/salvage_{ap,syn}/coverage.csv`` — per-run salvage scores, then and now;
- ``data/derivatives/hcpet-gaze/coverage.tsv`` — the released derivative's manifest.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.regqa import EDGE_FRAC_GATE, ENC

GEN = Path("data/generated")
DERIV = Path("data/derivatives/hcpet-gaze")

#: Registration arms as named in boxes.parquet → how the page labels them.
ARM_OLD, ARM_NEW = "uncorrected", "reregistered"

#: Every box arm: boxes.parquet arm name → (directory under data/generated, label).
#: scripts/analysis_regqa.py scans these directories into boxes.parquet.
ARMS = {
    "uncorrected": ("stageB_all", "deepMReye 0.3, Similarity registration"),
    "reregistered": ("stageB_all_syn", "deepMReye 0.3, Affine/Affine/SyNAggro"),
    "v050": ("stageB_all_v050", "deepMReye 0.5.0, Affine/Affine/SyNAggro"),
}

#: Validation sources: (key, directory, registration, model scope).
MODELS = (
    ("old_ap", "stageB_ap", "old", "AP-only"),
    ("old_pa", "stageB_pa", "old", "PA-only"),
    ("new_ap", "stageB_ap_syn", "new", "AP-only"),
    ("new_pa", "stageB_pa_syn", "new", "PA-only"),
    ("new_mm", "stageB_mm_syn", "new", "pooled"),
)


def placement_state(df: pl.DataFrame) -> pl.DataFrame:
    """Add ``state`` ∈ {placed, clipped, empty} to a boxes frame.

    ``empty`` = degenerate or unreadable box (nothing to place); ``placed`` =
    ``edge_frac ≤ EDGE_FRAC_GATE``; everything else is ``clipped``.
    """
    # regqa writes error="" for a clean read, so only a non-empty message counts.
    empty = pl.col("degenerate").fill_null(True) | (pl.col("error").fill_null("") != "")
    return df.with_columns(
        pl.when(empty)
        .then(pl.lit("empty"))
        .when(pl.col("edge_frac") <= EDGE_FRAC_GATE)
        .then(pl.lit("placed"))
        .otherwise(pl.lit("clipped"))
        .alias("state")
    )


def load_boxes(new_arm: str = ARM_NEW, old_arm: str = ARM_OLD) -> pl.DataFrame:
    """Two box arms of ``boxes.parquet``, one row per run, paired on ``base``.

    Columns ``*_new`` come from ``new_arm`` and ``*_old`` from ``old_arm``; by default the
    re-registered and the original (Similarity) extraction.
    """
    b = placement_state(pl.read_parquet(GEN / "regqa" / "boxes.parquet"))
    arms = set(b["arm"].unique().to_list())
    for arm in (new_arm, old_arm):
        if arm not in arms:
            raise ValueError(f"arm {arm!r} not in boxes.parquet (have {sorted(arms)})")
    keep = ["edge_frac", "state", "path", "balance"]
    old = b.filter(pl.col("arm") == old_arm).select(
        "subject", "movie", "encoding", *[pl.col(c).alias(f"{c}_old") for c in keep], "base"
    )
    new = b.filter(pl.col("arm") == new_arm).select(
        "base", *[pl.col(c).alias(f"{c}_new") for c in keep]
    )
    return old.join(new, on="base", how="full", coalesce=True).sort("base")


def placement_summary(pairs: pl.DataFrame) -> list[dict[str, object]]:
    """Counts of placed / clipped / empty per encoding and registration arm."""
    rows: list[dict[str, object]] = []
    for enc in ("AP", "PA"):
        sub = pairs.filter(pl.col("encoding") == enc)
        for arm in ("old", "new"):
            s = sub[f"state_{arm}"].drop_nulls()
            rows.append(
                {
                    "encoding": enc,
                    "arm": arm,
                    "n": s.len(),
                    "placed": int((s == "placed").sum()),
                    "clipped": int((s == "clipped").sum()),
                    "empty": int((s == "empty").sum()),
                    "median_edge": float(
                        np.nanmedian(
                            sub.filter(pl.col(f"state_{arm}") != "empty")[f"edge_frac_{arm}"]
                            .cast(pl.Float64)
                            .to_numpy()
                        )
                    ),
                }
            )
    return rows


def select_gallery(pairs: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    """Runs to show as old|new thumbnails, each tagged with why it was picked.

    Priority order (a run is shown once, under its first category): every box rescued
    from empty, every box the new registration still rejects, the worst-clipped PA and AP
    boxes under the old registration, and a random sample placed in both arms.
    """
    p = pairs.filter(pl.col("state_old").is_not_null() & pl.col("state_new").is_not_null())
    picks = [
        p.filter((pl.col("state_old") == "empty") & (pl.col("state_new") != "empty")).with_columns(
            group=pl.lit("rescued")
        ),
        p.filter(pl.col("state_new") != "placed")
        .sort("edge_frac_new", descending=True)
        .with_columns(group=pl.lit("rejected")),
        p.filter((pl.col("encoding") == "PA") & (pl.col("state_old") == "clipped"))
        .sort("edge_frac_old", descending=True)
        .head(16)
        .with_columns(group=pl.lit("pa_clipped")),
        p.filter((pl.col("encoding") == "AP") & (pl.col("state_old") == "clipped"))
        .sort("edge_frac_old", descending=True)
        .head(10)
        .with_columns(group=pl.lit("ap_clipped")),
    ]
    both = p.filter((pl.col("state_old") == "placed") & (pl.col("state_new") == "placed"))
    picks.extend(
        both.filter(pl.col("encoding") == enc)
        .sample(n=8, seed=seed)
        .sort("base")
        .with_columns(group=pl.lit("both_placed"))
        for enc in ("AP", "PA")
    )
    return pl.concat(picks).unique(subset="base", keep="first", maintain_order=True)


#: Shape of a deepMReye eyeball box, (x, y, z), without time.
BOX_SHAPE = (47, 29, 18)


def box_mean(path: str | Path) -> np.ndarray:
    """Temporal mean of one eyeball box (x, y, z, t) → (x, y, z), NaN → 0."""
    with Path(path).open("rb") as fh:
        box = np.asarray(pickle.load(fh), dtype=np.float32)
    return np.nan_to_num(box.mean(-1))


def _safe_mean(path: str | None) -> np.ndarray:
    """``box_mean`` for a batch job: an unreadable or misshapen box becomes all zeros."""
    try:
        m = box_mean(path) if path else None
    except Exception:  # truncated pickle, missing file — shown as an empty box
        m = None
    return m if m is not None and m.shape == BOX_SHAPE else np.zeros(BOX_SHAPE, np.float32)


def box_means(paths: list[str | None], jobs: int = 16) -> np.ndarray:
    """Temporal means of many boxes, in parallel → (n, x, y, z) float32."""
    from multiprocessing import Pool

    with Pool(jobs) as pool:
        return np.stack(pool.map(_safe_mean, paths, chunksize=4)).astype(np.float32)


def box_projections(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Axial and coronal maximum-intensity projections of a box's temporal mean.

    The box is (x, y, z, t); axial collapses z (shows both orbits side by side), coronal
    collapses y (shows whether the orbit is cut by the z faces — the systematic failure).
    """
    mean = box_mean(path)
    return mean.max(2), mean.max(1)


def load_validation() -> pl.DataFrame:
    """Held-out and salvage scores from every model, long format."""
    frames = []
    for key, dirname, reg, scope in MODELS:
        f = GEN / dirname / "validation_mm.csv"
        if not f.exists():
            raise FileNotFoundError(f"validation table missing: {f}")
        frames.append(
            pl.read_csv(f, schema_overrides={"subject": pl.String}).with_columns(
                model=pl.lit(key), reg=pl.lit(reg), scope=pl.lit(scope)
            )
        )
    v = pl.concat(frames, how="diagonal_relaxed")
    return v.with_columns(
        encoding=pl.col("movie").replace_strict(ENC),
        score=pl.when(pl.col("role") == "heldout_good")
        .then(pl.col("r_aplus"))
        .otherwise(pl.col("r_cbar")),
    )


def load_release() -> pl.DataFrame:
    """The derivative manifest joined with per-run salvage scores, then and now."""
    cov = pl.read_csv(
        DERIV / "coverage.tsv", separator="\t", schema_overrides={"subject": pl.String}
    )
    new = pl.read_csv(
        GEN / "salvage_syn" / "coverage.csv", schema_overrides={"subject": pl.String}
    ).select("subject", "movie", pl.col("r_cbar").alias("r_new"), pl.col("euc").alias("euc_new"))
    old = pl.read_csv(
        GEN / "salvage_ap" / "coverage.csv", schema_overrides={"subject": pl.String}
    ).select(
        "subject",
        "movie",
        pl.col("r_cbar").alias("r_old"),
        pl.col("trusted").alias("trusted_old"),
    )
    return cov.join(new, on=["subject", "movie"], how="left").join(
        old, on=["subject", "movie"], how="left"
    )


def review_table(new_arm: str = ARM_NEW, old_arm: str = ARM_OLD) -> pl.DataFrame:
    """One row per run for the box-review page: both arms' placement, the new box's QA
    metrics and how the run was released. Sorted by ``base`` (the sprite-sheet order)."""
    pairs = load_boxes(new_arm, old_arm)
    qa = placement_state(pl.read_parquet(GEN / "regqa" / "boxes.parquet")).filter(
        pl.col("arm") == new_arm
    )
    qa = qa.select("base", "eyeball_tsnr", "n_blobs", "bright_frac", "nonzero_frac")
    rel = load_release().select("subject", "movie", "source", "quality", "released", "r_new")
    return (
        pairs.join(qa, on="base", how="left")
        .join(rel, on=["subject", "movie"], how="left")
        .sort("base")
    )


_INLINE_PLOTLY = re.compile(
    r"<script>\s*/\*\*\s*\*\s*plotly\.js v(\d+\.\d+\.\d+).*?</script>", re.DOTALL
)


def slim_report(html: str, title: str = "deepMReye report") -> str:
    """A deepMReye subject report with its inlined plotly.js swapped for the CDN build.

    deepMReye writes each report with the whole plotly.js bundle embedded (~4.8 MB of a
    ~5.3 MB file); the figure data itself is ~0.4 MB. This replaces the bundle with a
    ``<script src>`` of the same version from cdn.plot.ly and adds a doctype and title,
    leaving the figure untouched. Raises ``ValueError`` if no inlined bundle is found.
    """
    m = _INLINE_PLOTLY.search(html)
    if m is None:
        raise ValueError("no inlined plotly.js bundle found")
    tag = f'<script src="https://cdn.plot.ly/plotly-{m.group(1)}.min.js" charset="utf-8"></script>'
    out = html[: m.start()] + tag + html[m.end() :]
    if not out.lstrip().lower().startswith("<!doctype"):
        out = f"<!DOCTYPE html>\n{out}"
    safe = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return out.replace(
        '<meta charset="utf-8" />', f'<meta charset="utf-8" /><title>{safe}</title>', 1
    )
