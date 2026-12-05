"""One readable report for the Phase-1 group-median work: quality, three traces, sweep, CV plan.

The PI (2026-12-05): "a full report on in scanner asc data quality ... in a proper readable
format dashboard - and integrate it with the group median analysis one". This stitches the
per-analysis dashboards (each still built by its own script) into one page with a contents
sidebar, and puts an at-a-glance summary of the three putative training traces on top:

  A  in-scanner GOOD median      build_gaze_reference.py         dash_gm_gaze.html
  B  offline median              build_gaze_reference.py --dataset offline
  C  combined median             build_combined_reference.py
     the three compared          compare_gaze_references.py      dash_gm_compare.html
     data quality                build_quality_report.py         dash_gm_quality.html
     D  offline-matched selection  titrate_offline_target.py     dash_gm_titrate.html
     parameter sweep             report_sweep.py                 dash_gm_sweep.html
     Phase-2 CV design           docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md

Writes results/dashboard/dash_gm_report.html (self-contained; figures are inline PNGs).

    uv run python scripts/build_gm_report.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
from pathlib import Path

import polars as pl

try:  # in the dev group (via marimo); the CV section degrades to plain text without it
    import markdown
except ImportError:  # pragma: no cover
    markdown = None

DASH = Path("results/dashboard")
GEN = Path("data/generated")
CV_PLAN = Path("docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md")
SUBJ = {"subject": pl.String}

#: (anchor, title, source page, one-line intro)
PARTS = [
    (
        "quality",
        "1. In-scanner data quality",
        "dash_gm_quality.html",
        "Every HCP 7T EyeLink recording after the conservative cleaning: what was recorded, "
        "what is lost and why, calibration, drift, noise, and which of these predict a trace "
        "that agrees with independent viewers.",
    ),
    (
        "trace-a",
        "2. Trace A: the in-scanner GOOD median",
        "dash_gm_gaze.html",
        "The PI's default ground truth: the per-TR median over GOOD-tier in-scanner runs "
        "(now including the recovered 500 Hz and fitted-grid runs).",
    ),
    (
        "trace-b",
        "3. Trace B: the offline median",
        "dash_gm_gaze_offline.html",
        "The same pipeline on the offline replication (21 people, desktop EyeLink, left eye).",
    ),
    (
        "compare",
        "4. Trace C and the three traces compared",
        "dash_gm_compare.html",
        "Trace C pools every usable in-scanner run (any tier) with every offline run. Here the "
        "three are compared: agreement, how fast each converges with n, which predicts an "
        "individual best, and where in the movie they part.",
    ),
    (
        "titrate",
        "5. Trace D: in-scanner runs selected to match the offline precision",
        "dash_gm_titrate.html",
        "The offline experiment as a selection target (PI, 2026-12-05): the usable in-scanner "
        "runs are cut on a reference-free quality metric until the kept runs are as precise, "
        "per run, as the offline ones. The matched set is trace D and a candidate CV test pool.",
    ),
    (
        "sweep",
        "6. Which cleaning settings work best (parameter sweep)",
        "dash_gm_sweep.html",
        "Trace A rebuilt under every cleaning / pooling setting, one parameter at a time.",
    ),
]

CSS = """
:root{--fg:#1d1d1f;--mute:#6b6b70;--line:#dedee3;--acc:#3f5bd8;--bg2:#f6f7fb}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--fg);
  line-height:1.55;font-size:15px}
nav{position:fixed;top:0;left:0;bottom:0;width:270px;overflow-y:auto;padding:1.2rem 1rem;
  border-right:1px solid var(--line);background:var(--bg2);font-size:13px}
nav a{color:var(--fg);text-decoration:none;display:block;padding:.12rem 0}
nav a:hover{color:var(--acc)}
nav .p{font-weight:600;margin-top:.7rem}
nav .s{padding-left:.9rem;color:var(--mute)}
main{margin-left:270px;padding:1.5rem 2.5rem 6rem;max-width:1250px}
h1{font-size:1.75rem;margin:.2rem 0}
h2.part{font-size:1.4rem;margin-top:3.5rem;padding-top:1rem;border-top:3px solid var(--acc)}
h3{font-size:1.12rem;margin-top:2rem}
h4{font-size:1rem}
.sub{color:var(--mute);margin-top:0}
.intro{background:var(--bg2);border-left:4px solid var(--acc);padding:.6rem 1rem;margin:1rem 0}
img{max-width:100%;height:auto}
table{border-collapse:collapse;font-size:12.5px;margin:.6rem 0 1rem;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:.25rem .5rem;text-align:right;white-space:nowrap}
th{background:var(--bg2)}
td:first-child,th:first-child{text-align:left}
tr:hover td{background:#fafaff}
.dataframe{border:0}
.key{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.8rem;margin:1rem 0}
.key div{border:1px solid var(--line);border-radius:8px;padding:.6rem .8rem}
.key b{display:block;font-size:1.35rem}
.key span{color:var(--mute);font-size:12.5px}
.warn{background:#fff6e0;border-left:4px solid #e0a000;padding:.5rem 1rem}
details{margin:.8rem 0}summary{cursor:pointer;color:var(--acc)}
pre,code{font-size:12.5px}
.cv table{display:table}
"""


def body_of(path: Path) -> str | None:
    if not path.is_file():
        return None
    s = path.read_text()
    m = re.search(r"<body[^>]*>(.*)</body>", s, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else s


def demote(body: str, anchor: str) -> tuple[str, list[tuple[str, str]]]:
    """Drop the page's own h1, h2->h3, h3->h4; give every new h3 an id for the contents."""
    body = re.sub(r"<h1[^>]*>.*?</h1>", "", body, count=1, flags=re.DOTALL | re.IGNORECASE)
    body = re.sub(r"<(/?)h3\b", r"<\1h4", body, flags=re.IGNORECASE)
    toc: list[tuple[str, str]] = []

    def h2(m: re.Match) -> str:
        i = f"{anchor}-{len(toc) + 1}"
        text = re.sub(r"<[^>]+>", "", m.group(1)).strip()
        toc.append((i, html.unescape(text)))
        return f"<h3 id='{i}'>{m.group(1)}</h3>"

    body = re.sub(r"<h2[^>]*>(.*?)</h2>", h2, body, flags=re.DOTALL | re.IGNORECASE)
    return body, toc


def df_html(df: pl.DataFrame, fmt: str = "%.3f") -> str:
    return df.to_pandas().to_html(index=False, float_format=fmt.__mod__, classes="dataframe")


def read_tsv(p: Path) -> pl.DataFrame | None:
    return pl.read_csv(p, separator="\t", schema_overrides=SUBJ) if p.is_file() else None


def glance() -> str:
    """The three traces side by side, plus the headline numbers."""
    a = read_tsv(GEN / "gm" / "reference" / "checks.tsv")
    b = read_tsv(GEN / "gm_offline" / "reference" / "checks.tsv")
    c = read_tsv(GEN / "gm_combined" / "reference" / "checks.tsv")
    dchk = read_tsv(GEN / "gm_titrate" / "reference" / "checks.tsv")
    cmp_ = read_tsv(GEN / "gm_compare" / "compare.tsv")
    q = read_tsv(GEN / "gm" / "quality" / "summary.tsv")
    qa = read_tsv(GEN / "gm" / "conservative_qa.tsv")
    out = []
    if a is not None and b is not None and c is not None:
        rows = []
        for name, d, ncol in (
            ("A in-scanner GOOD", a, "n_contrib_runs"),
            ("B offline", b, "n_contrib_runs"),
            ("C combined", c, None),
            *((("D offline-matched in-scanner", dchk, "n_D"),) if dchk is not None else ()),
        ):
            for r in d.iter_rows(named=True):
                n = r[ncol] if ncol else r["n_hcp"] + r["n_offline"]
                rows.append(
                    {
                        "trace": name,
                        "movie": r["movie"],
                        "contributors": n,
                        "TRs labelled": r["frac_tr_label"],
                        "split-half r x": r["split_half_x"],
                        "split-half r y": r["split_half_y"],
                        "LOO r (median)": r["loo_r_median"],
                        "r with C-bar x": r.get("r_cbar_x"),
                        "r with C-bar y": r.get("r_cbar_y"),
                    }
                )
        t = pl.DataFrame(rows)
        out.append("<h3 id='glance-traces'>The putative training traces</h3>")
        out.append(
            "<p><b>A</b>: in-scanner GOOD-tier runs. <b>B</b>: the offline replication. "
            "<b>C</b>: every usable in-scanner run (any tier) plus every offline run. "
            "<b>D</b>: the usable in-scanner runs that keep enough TRs to be as precise, per "
            "run, as the offline ones (part 5). One "
            "cleaning for all (see the parameters under part 2). Split-half r: the median of "
            "half the contributors vs the other half (reliability of the label itself). LOO "
            "r: a contributor vs the median of all others. r with C-bar is NOT independent "
            "of B (C-bar is built from the same offline people).</p>"
        )
        out.append(df_html(t))
    if cmp_ is not None:
        mean = lambda col: float(cmp_[col].mean())  # noqa: E731
        cards = [
            (
                f"{mean('r_x'):.2f} / {mean('r_y'):.2f}",
                "r(A, B), x / y: in-scanner vs offline median",
            ),
            (
                f"{mean('r_good_combined_x'):.2f} / {mean('r_offline_combined_x'):.2f}",
                "r of C with A / with B (x): C is mostly A",
            ),
            (
                f"{mean('rho1_hcp'):.2f} / {mean('rho1_hcp_usable'):.2f} / {mean('rho1_offline'):.2f}",
                "single-subject reliability: GOOD / all usable / offline",
            ),
            (
                f"{mean('hcp_r_own_loo'):.2f} / {mean('hcp_r_offline_median'):.2f} / "
                f"{mean('hcp_r_combined_loo'):.2f}",
                "a GOOD run predicted by A-LOO / B / C-LOO (median r)",
            ),
        ]
        if q is not None:
            g = q.filter(pl.col("pool") == "GOOD")
            if g.height:
                cards.append(
                    (
                        f"{g['TRs kept'][0]:.2f}",
                        "median fraction of TRs kept, GOOD runs",
                    )
                )
        if qa is not None:
            cards.append(
                (
                    f"{int(qa['usable'].fill_null(False).sum())} / {qa.height}",
                    "in-scanner runs usable after the clock / marker gates",
                )
            )
        dp = GEN / "gm_titrate" / "reference" / "params.json"
        if dchk is not None and dp.is_file():
            thr = json.loads(dp.read_text())["threshold"]
            cards.append(
                (
                    f"{int(dchk['n_D'].sum())} vs {int(dchk['n_good'].sum())}",
                    f"in-scanner runs at the offline precision (TRs kept >= {thr:.2f}, trace D) "
                    "vs Stage-A GOOD",
                )
            )
        out.append("<div class='key'>")
        out += [f"<div><b>{v}</b><span>{html.escape(k)}</span></div>" for v, k in cards]
        out.append("</div>")
    return "\n".join(out)


def cv_section() -> tuple[str, list[tuple[str, str]]]:
    if not CV_PLAN.is_file():
        return "<p>(The CV design document is missing.)</p>", []
    text = CV_PLAN.read_text()
    # the design (sections 0-7, 9) inline; the task list folded away
    m = re.search(r"^## 8\. Tasks.*?(?=^## 9\.)", text, flags=re.DOTALL | re.MULTILINE)
    tasks = m.group(0) if m else ""
    design = text.replace(tasks, "") if tasks else text
    design = re.sub(r"^## Self-review.*", "", design, flags=re.DOTALL | re.MULTILINE)
    design = re.sub(r"^# .*\n", "", design, count=1, flags=re.MULTILINE)
    if markdown is None:
        return f"<pre>{html.escape(text)}</pre>", []
    md = markdown.Markdown(extensions=["tables", "fenced_code"])
    body = md.convert(design)
    body, toc = demote(body, "cv")
    if tasks:
        body += (
            "<details><summary>Implementation tasks (section 8)</summary>"
            + markdown.markdown(tasks, extensions=["tables", "fenced_code"])
            + "</details>"
        )
    return f"<div class='cv'>{body}</div>", toc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DASH / "dash_gm_report.html")
    args = ap.parse_args(argv)

    nav = ["<div class='p'><a href='#top'>At a glance</a></div>"]
    parts_html = []
    for anchor, title, page, intro in PARTS:
        body = body_of(DASH / page)
        nav.append(f"<div class='p'><a href='#{anchor}'>{html.escape(title)}</a></div>")
        head = (
            f"<h2 class='part' id='{anchor}'>{html.escape(title)}</h2><p class='intro'>{intro}</p>"
        )
        if body is None:
            parts_html.append(head + f"<p class='warn'>{page} has not been built yet.</p>")
            continue
        stamp = dt.datetime.fromtimestamp((DASH / page).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        body, toc = demote(body, anchor)
        nav += [f"<a class='s' href='#{i}'>{html.escape(t)}</a>" for i, t in toc]
        parts_html.append(head + f"<p class='sub'>Built {stamp} from {page}.</p>" + body)
    cv, cv_toc = cv_section()
    nav.append("<div class='p'><a href='#cv'>6. Phase-2 CV design (proposal)</a></div>")
    nav += [f"<a class='s' href='#{i}'>{html.escape(t)}</a>" for i, t in cv_toc]
    parts_html.append(
        "<h2 class='part' id='cv'>6. Phase-2 CV design (proposal)</h2>"
        "<p class='intro'>How Phase 2 will decide between the three traces: train deepMReye "
        "on each population median, test on held-out subjects' own high-quality in-scanner "
        f"gaze. A proposal for sign-off; nothing of it has run. Source: {CV_PLAN}.</p>" + cv
    )

    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    page = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>Group-median gaze reference: Phase 1 report</title>",
        f"<style>{CSS}</style></head><body>",
        f"<nav>{''.join(nav)}</nav><main>",
        "<h1 id='top'>Group-median gaze reference: Phase 1 report</h1>",
        f"<p class='sub'>HCP 7T movie eye-tracking &middot; built {now} &middot; private "
        "(HCP data terms)</p>",
        "<p class='warn'>Phase 1 is awaiting the PI's sign-off; Phase 2 (training deepMReye "
        "on these traces) has not started.</p>",
        glance(),
        *parts_html,
        "</main></body></html>",
    ]
    args.out.write_text("\n".join(page))
    print(f"-> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
