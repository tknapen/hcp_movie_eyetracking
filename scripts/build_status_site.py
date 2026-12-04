"""Build the project-status site: results/dashboard/status/ (analysis env, CPU only).

One self-contained page (index.html + img/) that summarizes where the project stands,
with the registration fix that brought the eyeballs into the box for both phase-encoding
directions at its centre. All numbers come from hcpet.status; the page only draws.
Also rewrites results/dashboard/index.html as a redirect to it (the June hub is kept as
decisions.html).

    uv run python scripts/build_status_site.py            # build
    just dashboards                                       # same
"""

from __future__ import annotations

import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib.image as mpimg
import polars as pl

from hcpet import status as st
from hcpet.viz import box_pair_image

DASH = Path("results/dashboard")
OUT = DASH / "status"
TEMPLATE = Path(__file__).parent / "templates" / "status_site.html"
REPORTS = st.GEN / "stageB_all_syn"

#: Server dashboards, for the page's index of what is current and what is history.
DASHBOARDS = {
    "current": [
        ("dash_gm_gaze.html", "Group-median gaze reference: conservative clean, median, checks"),
        ("dash_gm_sweep.html", "Group-median gaze reference: which cleaning settings work best"),
        (
            "dash_regqa.html",
            "Box placement QA under the old registration (the root-cause evidence)",
        ),
        ("dash_mm_syn.html", "Production pooled model: leave-subject-out validation"),
        ("dash_salvage_all.html", "Released deepMReye traces, all four movies"),
        ("dash_pa_decision.html", "PA decision notebook (topup verdict, §5b)"),
        ("overview.html", "Stage-A subject overview: EyeLink quality per subject"),
        ("decisions.html", "June review hub: decisions ★1-★4"),
        ("dash_geometry.html", "★1 screen geometry"),
        ("dash_tiers.html", "★2 flicker cleaning and the EyeLink pool"),
        ("dash_labelsign.html", "★3 label y-sign (resolved)"),
        ("dash_corr.html", "★4 corr-to-normative gate"),
        ("dash_segments.html", "Movie segment labels"),
        ("dash_alignment.html", "HCP ↔ offline lag alignment"),
        ("dash_testretest.html", "Validation-clip test-retest (offline)"),
    ],
    "history": [
        ("dash_ap_syn.html", "AP-only model on new boxes (superseded by the pooled model)"),
        ("dash_pa_syn.html", "PA-only model on new boxes (superseded by the pooled model)"),
        ("dash_stageB_ap_baseline.html", "AP-only model, old boxes"),
        ("dash_pa_uncorr_baseline.html", "PA-only model, old boxes"),
        ("dash_pa_corr.html", "PA retrained on topup-corrected boxes (ruled out)"),
        ("dash_topup.html", "First topup test, July (confounded)"),
        ("dash_encoding.html", "The July AP/PA split (gap later traced to registration)"),
        ("dash_salvage.html", "First salvage test, MOVIE2 only"),
        ("dash_salvage_apply.html", "July AP-only salvage release (replaced)"),
        ("dash_registration.html", "July registration review, old boxes"),
        ("dash_traces.html", "July trace browser"),
    ],
}


def _r(x: object, ndigits: int = 4) -> float | None:
    """Round for JSON; NaN/None → null."""
    if x is None:
        return None
    f = float(x)  # type: ignore[arg-type]
    return None if math.isnan(f) else round(f, ndigits)


def render_gallery(pairs: pl.DataFrame, release: pl.DataFrame) -> list[dict[str, object]]:
    """Write one old|new thumbnail per gallery run; return the page's card records."""
    img_dir = OUT / "img"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)
    gallery = st.select_gallery(pairs).join(
        release.select("subject", "movie", "source", "quality", "r_new"),
        on=["subject", "movie"],
        how="left",
    )
    cards = []
    for i, row in enumerate(gallery.iter_rows(named=True)):
        img = box_pair_image(
            st.box_projections(row["path_old"]), st.box_projections(row["path_new"])
        )
        name = f"{row['base'].replace('_7T_tfMRI_', '_')}.png"
        mpimg.imsave(img_dir / name, img, cmap="gray", vmin=0.0, vmax=1.0)
        cards.append(
            {
                "s": row["subject"],
                "m": row["movie"],
                "e": row["encoding"],
                "g": row["group"],
                "eo": _r(row["edge_frac_old"]),
                "en": _r(row["edge_frac_new"]),
                "so": row["state_old"],
                "sn": row["state_new"],
                "src": row["source"],
                "r": _r(row["r_new"], 2),
                "img": f"img/{name}",
                "rep": str(REPORTS / f"report_{row['base']}.html"),
            }
        )
        print(f"  thumb {i + 1}/{gallery.height} {name}", file=sys.stderr)
    return cards


def build_data() -> dict[str, object]:
    pairs = st.load_boxes()
    val = st.load_validation()
    release = st.load_release()
    released = release.filter(pl.col("released"))
    per_subject = released.group_by("subject").len()
    ceiling = val.filter((pl.col("model") == "new_mm") & (pl.col("role") == "heldout_good"))[
        "r_cbar"
    ]
    return {
        "built": dt.date.today().isoformat(),
        "gate": st.EDGE_FRAC_GATE,
        "placement": st.placement_summary(pairs),
        "pairs": [
            [
                r["subject"],
                r["movie"],
                r["encoding"],
                _r(r["edge_frac_old"]),
                _r(r["edge_frac_new"]),
                r["state_old"],
                r["state_new"],
            ]
            for r in pairs.iter_rows(named=True)
        ],
        "val": [
            [r["model"], r["subject"], r["movie"], r["encoding"], r["role"], _r(r["score"], 3)]
            for r in val.iter_rows(named=True)
        ],
        "release": [
            [
                r["subject"],
                r["movie"],
                r["encoding"],
                r["source"],
                r["quality"],
                _r(r["r_new"], 3),
                _r(r["r_old"], 3),
                _r(r["euc_new"], 3),
            ]
            for r in release.iter_rows(named=True)
        ],
        "ceiling": _r(ceiling.filter(ceiling.is_finite()).median(), 3),
        "counts": {
            "runs": released.height,
            "subjects": per_subject.height,
            "all_four": per_subject.filter(pl.col("len") == 4).height,
            "eyelink": released.filter(pl.col("source") == "eyelink_inscanner").height,
            "deepmreye": released.filter(pl.col("source") == "deepmreye").height,
            "withheld": release.filter(~pl.col("released")).height,
        },
        "dashboards": DASHBOARDS,
        "gallery": render_gallery(pairs, release),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = build_data()
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", blob)
    (OUT / "index.html").write_text(html)

    # The June hand-made hub becomes decisions.html; index.html now points at the status site.
    hub = DASH / "index.html"
    if hub.exists() and "status/index.html" not in hub.read_text():
        hub.rename(DASH / "decisions.html")
    hub.write_text(
        '<!DOCTYPE html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=status/index.html">'
        '<title>HCP gaze dashboards</title><a href="status/index.html">Project status</a>\n'
    )
    kb = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1024
    print(f"wrote {OUT}/index.html + {len(data['gallery'])} thumbnails ({kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
