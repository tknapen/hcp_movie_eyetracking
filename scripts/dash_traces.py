"""Per-segment raw gaze-trace dashboard, ALL four movies (analysis env).

For every movie, and every ~3-4 min content segment within it, a big two-panel (x over time,
y over time) figure overlays the three gaze sources in distinct colours so the raw traces can be
eyeballed side by side:

  - offline C̄  (blue)   : offline normative "where the group looked"  (data/generated/cbar/)
  - EyeLink GOOD (green) : each in-scanner GOOD subject's per-TR gaze  (data/generated/eyelink_traces/)
  - DeepMReye  (red)     : each model reconstruction                   (stageB_prod/pred/, MOVIE2 for now)

Individual subjects are faint; the per-source mean is bold. All sources are per-TR, dva, +y up,
on the screen extent. Layers that aren't cached yet are simply omitted for that movie.
->  results/dashboard/dash_traces.html

    uv run python scripts/dash_traces.py
"""

import base64
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from hcpet import segments

plt.switch_backend("Agg")

PROD = Path("data/generated/stageB_prod")
ELDIR = Path("data/generated/eyelink_traces")
MOVIES = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
HALF = {"x": 16.0 * 1024 / 768 / 2, "y": 16.0 / 2}  # screen half-extent (dva)
COL = {"offline": "#1f77b4", "eyelink": "#2ca02c", "deepmreye": "#d62728"}


def _load(movie: str, n_tr: int):
    cbar = pl.read_parquet(f"data/generated/cbar/{movie}.parquet")
    offline = np.column_stack([cbar["gaze_x_dva"].to_numpy(), cbar["gaze_y_dva"].to_numpy()])[:n_tr]
    eyelink = {f.stem: np.load(f)[:n_tr] for f in sorted((ELDIR / movie).glob("*.npy"))}
    deepm = {}
    if movie == "MOVIE2":  # predictions are the MOVIE2 salvage cohort
        for f in sorted((PROD / "pred").glob("pred_*.npy")):
            deepm[f.name[len("pred_") : -len(".npy")]] = np.load(f)[:n_tr]
    return offline, eyelink, deepm


def _blocks(seg: pl.DataFrame):
    s, tr = seg["segment"].to_numpy(), seg["tr"].to_numpy()
    out, i0 = [], 0
    for i in range(1, len(seg) + 1):
        if i == len(seg) or s[i] != s[i0]:
            out.append((str(s[i0]), int(tr[i0]), int(tr[i - 1])))
            i0 = i
    return [b for b in out if b[0] != "rest"]


def _stack(d: dict, axis: int, sl: slice) -> np.ndarray:
    return np.vstack([v[sl, axis] for v in d.values()]) if d else np.empty((0, 0))


def _panel(title, t, offline, eyelink, deepm, sl) -> str:
    dur = t[-1] - t[0]
    fig, axes = plt.subplots(2, 1, figsize=(max(9, dur / 22), 6.4), sharex=True)
    for row, (axis, aname) in enumerate([(0, "x"), (1, "y")]):
        ax = axes[row]
        for d, key in [(eyelink, "eyelink"), (deepm, "deepmreye")]:
            m = _stack(d, axis, sl)
            if m.size:
                for tr_i in m:
                    ax.plot(t, tr_i, color=COL[key], alpha=0.10, lw=0.5)
                ax.plot(
                    t,
                    np.nanmean(m, axis=0),
                    color=COL[key],
                    lw=2.2,
                    label=f"{key} mean (n={m.shape[0]})",
                )
        ax.plot(t, offline[sl, axis], color=COL["offline"], lw=2.4, label="offline C̄")
        ax.set_ylim(-HALF[aname] * 1.05, HALF[aname] * 1.05)
        ax.axhline(0, color="k", lw=0.4, alpha=0.4)
        ax.set_ylabel(f"gaze {aname} (dva, +up)")
        if row == 0:
            ax.set_title(title, fontsize=12)
            ax.legend(fontsize=8, ncol=3, loc="upper right")
    axes[1].set_xlabel("time (s)")
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png", dpi=104, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def main() -> int:
    sections, counts = [], {}
    for movie, n_tr in MOVIES.items():
        seg = segments.build_segment_table(movie, n_tr)
        tvec = seg["time_s"].to_numpy()
        offline, eyelink, deepm = _load(movie, n_tr)
        counts[movie] = (len(eyelink), len(deepm))
        panels = []
        for name, a, b in _blocks(seg):
            sl = slice(a, b + 1)
            panels.append(
                f"<h3>{name} <span style='color:#888;font-size:13px'>· TR {a}&ndash;{b}</span></h3>"
                + _panel(
                    f"{movie} · {name} · {tvec[a]:.0f}–{tvec[b]:.0f} s",  # noqa: RUF001
                    tvec[sl],
                    offline,
                    eyelink,
                    deepm,
                    sl,
                )
            )
        dm = f", {len(deepm)} DeepMReye" if deepm else ""
        sections.append(
            f"<h2 id='{movie}'>{movie} <span style='color:#888;font-size:14px'>"
            f"({len(eyelink)} EyeLink GOOD{dm})</span></h2>" + "".join(panels)
        )
    nav = " · ".join(f"<a href='#{m}'>{m}</a>" for m in MOVIES)
    html = f"""<html><head><meta charset="utf-8"><title>Raw gaze traces — all movies</title>
<style>body{{font-family:sans-serif;margin:1.5em;max-width:1500px}}h2{{margin:1.8em 0 .2em;border-top:2px solid #eee;padding-top:.6em}}
h3{{margin:1.2em 0 .2em}}</style></head><body>
<h1>Raw gaze traces per segment — three sources overlaid, all four movies</h1>
<p><b style="color:{COL["offline"]}">offline C̄</b> ·
<b style="color:{COL["eyelink"]}">EyeLink GOOD</b> (in-scanner; faint=individual, bold=mean) ·
<b style="color:{COL["deepmreye"]}">DeepMReye</b> (reconstruction; MOVIE2 once the salvage run predicts).
dva, +y up, screen extent ±{HALF["x"]:.1f}° x / ±{HALF["y"]:.1f}° y. Rest blocks omitted.</p>
<p>Jump to: {nav}</p>
{"".join(sections)}
</body></html>"""
    Path("results/dashboard/dash_traces.html").write_text(html)
    print(f"-> results/dashboard/dash_traces.html  (EyeLink,DeepMReye per movie: {counts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
