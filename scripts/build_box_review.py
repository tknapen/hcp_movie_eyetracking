"""Build the eyeball-box review page: results/dashboard/box_review/ (analysis env, CPU).

Every deepMReye eyeball box of one arm (default: deepMReye 0.5.0, Affine/Affine/SyNAggro),
one tile per run, for a by-eye pass/fail review, next to the same run from a comparison
arm, with deepMReye's own per-run HTML report bundled and linked from every run. The page
stores verdicts in its artifact store; this script only draws.

Reports are copied with their inlined plotly.js swapped for the CDN build
(hcpet.status.slim_report: ~5.3 MB -> ~0.4 MB each). Box temporal means are cached in
data/generated/box_review/means_<arm>_<compare>.npz (reading ~1450 pickles of ~90 MB
takes a few minutes); ``--refresh`` recomputes them. Arms come from
data/generated/regqa/boxes.parquet (scripts/analysis_regqa.py).

    uv run python scripts/build_box_review.py [--arm v050] [--compare reregistered]
                                              [--refresh] [--jobs 24]
    just box-review
"""

from __future__ import annotations

import datetime as dt
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

from hcpet import status as st
from hcpet.viz import box_ortho_tile, box_slice_strip, pack_atlas

OUT = Path("results/dashboard/box_review")
TEMPLATE = Path(__file__).parent / "templates" / "box_review.html"
ORTHO_COLS = 25  # tiles per row in the ortho sprite sheets
SLICE_COLS, SLICE_PER_SHEET = 10, 100  # slice-strip sheets: 10 x 10 runs each


def _png(a: np.ndarray, path: Path) -> None:
    Image.fromarray(np.round(a * 255).astype(np.uint8), mode="L").save(path, optimize=True)


def _r(x: object, ndigits: int = 3) -> float | None:
    if x is None:
        return None
    f = float(x)  # type: ignore[arg-type]
    return None if math.isnan(f) else round(f, ndigits)


def _arg(argv: list[str], flag: str, default: str) -> str:
    return argv[argv.index(flag) + 1] if flag in argv else default


def load_means(
    cache: Path, bases: list[str], paths_new: list, paths_old: list, refresh: bool, jobs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Temporal means of both arms' boxes, from the cache when it matches the run list."""
    if cache.exists() and not refresh:
        z = np.load(cache, allow_pickle=False)
        if list(z["bases"]) == bases:
            return z["new"], z["old"]
        print("cache is for a different run list; recomputing", file=sys.stderr)
    print(f"reading {2 * len(bases)} boxes with {jobs} workers ...", file=sys.stderr)
    new = st.box_means(paths_new, jobs)
    old = st.box_means(paths_old, jobs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, bases=np.array(bases), new=new, old=old)
    return new, old


def copy_reports(bases: list[str], src_dir: Path, dst_dir: Path, jobs: int) -> list[bool]:
    """Slim every run's deepMReye report into dst_dir/<base>.html; True where one exists."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)

    def one(base: str) -> bool:
        src = src_dir / f"report_{base}.html"
        if not src.is_file():
            return False
        try:
            html = st.slim_report(src.read_text(encoding="utf-8"), f"deepMReye report {base}")
        except (ValueError, UnicodeDecodeError) as exc:
            print(f"  report {base}: {exc}", file=sys.stderr)
            return False
        (dst_dir / f"{base}.html").write_text(html, encoding="utf-8")
        return True

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one, bases))


def main(argv: list[str]) -> int:
    refresh = "--refresh" in argv
    jobs = int(_arg(argv, "--jobs", "24"))
    arm, compare = _arg(argv, "--arm", "v050"), _arg(argv, "--compare", "reregistered")
    for a in (arm, compare):
        if a not in st.ARMS:
            raise SystemExit(f"unknown arm {a!r}; known: {sorted(st.ARMS)}")
    arm_dir = st.GEN / st.ARMS[arm][0]
    runs = st.review_table(new_arm=arm, old_arm=compare).filter(pl.col("path_new").is_not_null())
    bases = runs["base"].to_list()
    new, old = load_means(
        st.GEN / "box_review" / f"means_{arm}_{compare}.npz",
        bases,
        runs["path_new"].to_list(),
        runs["path_old"].to_list(),
        refresh,
        jobs,
    )

    img = OUT / "img"
    img.mkdir(parents=True, exist_ok=True)
    for f in img.glob("*.png"):
        f.unlink()
    ortho_new = [box_ortho_tile(m) for m in new]
    ortho_old = [box_ortho_tile(m) for m in old]
    _png(pack_atlas(ortho_new, ORTHO_COLS), img / "ortho_new.png")
    _png(pack_atlas(ortho_old, ORTHO_COLS), img / "ortho_old.png")
    strips = [box_slice_strip(m) for m in new]
    sheets = []
    for k in range(0, len(strips), SLICE_PER_SHEET):
        name = f"slices_{k // SLICE_PER_SHEET:02d}.png"
        _png(pack_atlas(strips[k : k + SLICE_PER_SHEET], SLICE_COLS), img / name)
        sheets.append(f"img/{name}")
    has_report = copy_reports(bases, arm_dir, OUT / "reports", jobs)

    rows = [
        [
            r["base"],
            r["subject"],
            r["movie"],
            r["encoding"],
            r["state_new"],
            r["state_old"],
            _r(r["edge_frac_new"]),
            _r(r["edge_frac_old"]),
            _r(r["balance_new"], 2),
            _r(r["eyeball_tsnr"], 1),
            None if r["n_blobs"] is None else int(r["n_blobs"]),
            r["source"],
            r["released"],
            _r(r["r_new"], 2),
            rep,
        ]
        for r, rep in zip(runs.iter_rows(named=True), has_report, strict=True)
    ]
    th, tw = ortho_new[0].shape
    sh, sw = strips[0].shape
    vfile = arm_dir / "deepmreye_version.txt"
    data = {
        "built": dt.date.today().isoformat(),
        "gate": st.EDGE_FRAC_GATE,
        "box": list(st.BOX_SHAPE),
        "arms": {"new": st.ARMS[arm][1], "old": st.ARMS[compare][1], "key": arm},
        "version": vfile.read_text().strip() if vfile.is_file() else st.ARMS[arm][1],
        "ortho": {
            "cols": ORTHO_COLS,
            "w": tw,
            "h": th,
            "pad": 1,
            "new": "img/ortho_new.png",
            "old": "img/ortho_old.png",
        },
        "slices": {
            "cols": SLICE_COLS,
            "per": SLICE_PER_SHEET,
            "w": sw,
            "h": sh,
            "pad": 1,
            "sheets": sheets,
        },
        "reports": str(arm_dir),
        "runs": rows,
    }
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    (OUT / "index.html").write_text(TEMPLATE.read_text().replace("/*__DATA__*/null", blob))
    mb = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(
        f"wrote {OUT}/index.html + {len(sheets) + 2} sprite sheets + {sum(has_report)} reports "
        f"({mb:.0f} MB), {len(rows)} runs; {arm} vs {compare}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
