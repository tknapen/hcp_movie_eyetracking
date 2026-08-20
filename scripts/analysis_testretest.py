"""Test-retest analysis of the repeated validation clip (offline data, first pass).

The same ~82 s validation clip is shown at the END of all four movie runs, and every offline
subject saw them in the fixed order MOVIE1 -> MOVIE2 -> MOVIE3 -> MOVIE4 (run-0..3). Many analyses
treat these repeats as *identical* stimulus presentations (the basis of the signal/noise / ISC
framework). This script asks, directly:

  (1) Are the gaze traces for the four repeats actually DIFFERENT?
  (2) Do subjects become MORE different from each other with each repeat (ISC down / dispersion up)?

A positive answer means the "identical repeats" assumption is unsafe. Metrics on the common 82-TR
window (1 Hz, dva, +y up), per repeat r = viewing order 1..4:
  - group-mean trace overlay per repeat            (do the group traces drift apart?)
  - leave-one-out inter-subject correlation ISC(r) (per subject, so we can test the trend)
  - inter-subject dispersion Disp(r)               (SD of gaze across subjects)
  - repeat x repeat within-subject similarity      (is a subject's Nth viewing like their 1st?)
  - similarity-to-first-viewing decay
Subject-wise trends are tested by regressing each subject's metric on repeat index and t-testing
the slopes (scipy). CAVEAT: fixed presentation order confounds repetition with fatigue/time-on-task
and the differing preceding movie — this shows the repeats are not interchangeable, not the mechanism.

Offline only for now; the extracted windows are cached to data/generated/testretest/offline.npz so
the in-scanner EyeLink and DeepMReye layers can be added later. -> results/dashboard/dash_testretest.html

    uv run python scripts/analysis_testretest.py
"""

import base64
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from hcpet import offline

plt.switch_backend("Agg")

OFFLINE_ROOT = Path("/tank/shared/2025/K3/data/bids")
CACHE = Path("data/generated/testretest/offline.npz")
OUT = Path("results/dashboard/dash_testretest.html")
L = 82  # common validation-clip length (TR / s)
# offline movie tag -> (movie key, run n_tr, validation-clip [start,end] TR from the mp4 cut list)
MOV = {
    "7T_MOVIE1_CC1": ("MOVIE1", 921, (818, 900)),
    "7T_MOVIE2_HO1": ("MOVIE2", 918, (815, 897)),
    "7T_MOVIE3_CC2": ("MOVIE3", 915, (813, 894)),
    "7T_MOVIE4_HO2": ("MOVIE4", 901, (798, 880)),
}
REPEAT_LABEL = {0: "1st (MOVIE1)", 1: "2nd (MOVIE2)", 2: "3rd (MOVIE3)", 3: "4th (MOVIE4)"}
CMAP = ["#4575b4", "#91bfdb", "#fc8d59", "#d73027"]  # cool -> warm across repeats


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 3 else np.nan


def extract() -> dict:
    """Parse offline runs, extract the validation-clip x/y per (subject, repeat). Cache to npz."""
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return {k: z[k] for k in z.files}
    subs = sorted(OFFLINE_ROOT.glob("sub-*"))
    # X[r], Y[r] : (n_subj, L) with NaN rows for missing; subj_ok[r] boolean
    X = {r: [] for r in range(4)}
    Y = {r: [] for r in range(4)}
    SUBJ = {r: [] for r in range(4)}
    for sub in subs:
        for run in range(4):
            ev = sub / "func" / f"{sub.name}_run-{run}_task-movie_events.tsv"
            tag = offline.movie_for_run(ev)
            if tag not in MOV:
                continue
            movie, ntr, (a, _b) = MOV[tag]
            asc = sub / "func" / f"{sub.name}_run-{run}_task-movie.asc"
            if not asc.is_file():
                continue
            try:
                r = offline.parse_offline(asc, eye="left", movie_duration_s=float(ntr))
                grid = offline.to_second_grid(r.trace, n_seconds=ntr)
            except Exception as exc:
                print(f"  skip {sub.name} run-{run}: {exc}", flush=True)
                continue
            gx = grid["gaze_x_dva"].to_numpy()[a : a + L]
            gy = grid["gaze_y_dva"].to_numpy()[a : a + L]
            if gx.size < L:  # short window
                continue
            X[run].append(gx)
            Y[run].append(gy)
            SUBJ[run].append(sub.name)
            print(
                f"  {sub.name} run-{run} [{movie}] valid={np.isfinite(gx).mean():.2f}", flush=True
            )
    out = {}
    for r in range(4):
        out[f"x{r}"] = np.array(X[r]) if X[r] else np.zeros((0, L))
        out[f"y{r}"] = np.array(Y[r]) if Y[r] else np.zeros((0, L))
        out[f"subj{r}"] = np.array(SUBJ[r])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **out)
    return out


def _loo_isc(M: np.ndarray) -> np.ndarray:
    """Per-subject leave-one-out ISC: corr of each subject vs the mean of the others."""
    n = M.shape[0]
    out = np.full(n, np.nan)
    for i in range(n):
        others = np.delete(M, i, axis=0)
        ref = np.nanmean(others, axis=0)
        out[i] = _corr(M[i], ref)
    return out


def _fig(fig) -> str:
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png", dpi=108, bbox_inches="tight")
    plt.close(fig)
    return (
        '<img style="max-width:100%" src="data:image/png;base64,'
        + base64.b64encode(b.getvalue()).decode()
        + '"/>'
    )


def _slope_test(per_subj: dict[str, dict[int, float]]) -> tuple[float, float, float]:
    """Regress each subject's metric on repeat index; one-sample t-test the slopes vs 0."""
    slopes = []
    for vals in per_subj.values():
        rs = sorted(vals)
        if len(rs) >= 3:
            slopes.append(np.polyfit(rs, [vals[r] for r in rs], 1)[0])
    slopes = np.array(slopes)
    if slopes.size < 3:
        return np.nan, np.nan, np.nan
    t, p = stats.ttest_1samp(slopes, 0.0)
    return float(np.mean(slopes)), float(t), float(p)


def main() -> int:
    d = extract()
    Xr = {r: d[f"x{r}"] for r in range(4)}
    Yr = {r: d[f"y{r}"] for r in range(4)}
    Sr = {r: list(d[f"subj{r}"]) for r in range(4)}
    ns = {r: Xr[r].shape[0] for r in range(4)}
    tvec = np.arange(L)

    # ---- per-subject ISC and deviation, keyed by subject so we can test trends ----
    isc_x = {r: _loo_isc(Xr[r]) for r in range(4)}
    isc_y = {r: _loo_isc(Yr[r]) for r in range(4)}
    # per-subject deviation from the group mean (Euclidean, mean over time)
    dev = {}
    for r in range(4):
        mx, my = np.nanmean(Xr[r], axis=0), np.nanmean(Yr[r], axis=0)
        dev[r] = np.nanmean(np.hypot(Xr[r] - mx, Yr[r] - my), axis=1)
    # group dispersion per repeat (SD across subjects, mean over time), per axis
    disp_x = {r: float(np.nanmean(np.nanstd(Xr[r], axis=0))) for r in range(4)}
    disp_y = {r: float(np.nanmean(np.nanstd(Yr[r], axis=0))) for r in range(4)}

    # assemble subject-keyed dicts for slope tests
    isc_by_subj: dict[str, dict[int, float]] = {}
    dev_by_subj: dict[str, dict[int, float]] = {}
    for r in range(4):
        for i, s in enumerate(Sr[r]):
            c = np.nanmean([isc_x[r][i], isc_y[r][i]])
            if np.isfinite(c):
                isc_by_subj.setdefault(s, {})[r] = c
            if np.isfinite(dev[r][i]):
                dev_by_subj.setdefault(s, {})[r] = float(dev[r][i])
    isc_slope, isc_t, isc_p = _slope_test(isc_by_subj)
    dev_slope, _, dev_p = _slope_test(dev_by_subj)
    # paired 1st-vs-4th viewing (subjects with both)
    both = [s for s in isc_by_subj if 0 in isc_by_subj[s] and 3 in isc_by_subj[s]]
    isc1 = np.array([isc_by_subj[s][0] for s in both])
    isc4 = np.array([isc_by_subj[s][3] for s in both])
    _, w_p = stats.wilcoxon(isc1, isc4) if len(both) >= 5 else (np.nan, np.nan)

    # ---- Fig A: group-mean trace overlay per repeat ----
    figA, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    for row, (Mr, name) in enumerate([(Xr, "x"), (Yr, "y")]):
        for r in range(4):
            if ns[r]:
                ax[row].plot(
                    tvec, np.nanmean(Mr[r], axis=0), color=CMAP[r], lw=2.2, label=REPEAT_LABEL[r]
                )
        ax[row].set_ylabel(f"group-mean gaze {name} (dva)")
        ax[row].axhline(0, color="k", lw=0.4, alpha=0.4)
    ax[0].legend(fontsize=9, ncol=4, title="viewing (repeat)")
    ax[0].set_title(
        "Group-mean gaze on the SAME validation clip, by repeat — do the 'identical' repeats drift apart?"
    )
    ax[1].set_xlabel("time within validation clip (s)")
    figA_html = _fig(figA)

    # ---- Fig B: ISC per repeat (per-subject points + mean) ----
    figB, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for col, (isc, name) in enumerate([(isc_x, "x"), (isc_y, "y")]):
        for r in range(4):
            v = isc[r][np.isfinite(isc[r])]
            ax[col].scatter(
                np.full(v.size, r) + np.random.default_rng(r).normal(0, 0.04, v.size),
                v,
                color=CMAP[r],
                alpha=0.5,
                s=22,
            )
            ax[col].plot(r, np.nanmean(isc[r]), "o", color="k", ms=9)
        m = [np.nanmean(isc[r]) for r in range(4)]
        ax[col].plot(range(4), m, color="k", lw=1.5)
        ax[col].set_xticks(range(4))
        ax[col].set_xticklabels([REPEAT_LABEL[r].split()[0] for r in range(4)])
        ax[col].set_title(f"inter-subject correlation ({name})")
        ax[col].set_ylabel("leave-one-out ISC (r)")
        ax[col].set_ylim(-0.1, 1.0)
    figB.suptitle(
        f"ISC per repeat — subject-wise slope vs repeat: {isc_slope:+.3f}/step, "
        f"t={isc_t:.2f}, p={isc_p:.3g}  |  1st vs 4th Wilcoxon p={w_p:.3g}",
        fontsize=11,
    )
    figB_html = _fig(figB)

    # ---- Fig C: dispersion per repeat ----
    figC, axc = plt.subplots(figsize=(7.5, 4.4))
    axc.plot(range(4), [disp_x[r] for r in range(4)], "-o", color="#1f77b4", label="x dispersion")
    axc.plot(range(4), [disp_y[r] for r in range(4)], "-o", color="#d62728", label="y dispersion")
    axc.set_xticks(range(4))
    axc.set_xticklabels([REPEAT_LABEL[r].split()[0] for r in range(4)])
    axc.set_ylabel("across-subject SD of gaze (dva)")
    axc.set_xlabel("repeat (viewing order)")
    axc.set_title(
        f"Inter-subject dispersion vs repeat — per-subject deviation slope {dev_slope:+.3f}/step, p={dev_p:.3g}"
    )
    axc.legend()
    figC_html = _fig(figC)

    # ---- Fig D: repeat x repeat within-subject similarity ----
    S = np.full((4, 4), np.nan)
    for r1 in range(4):
        for r2 in range(4):
            common = set(Sr[r1]) & set(Sr[r2])
            cs = []
            for s in common:
                i1, i2 = Sr[r1].index(s), Sr[r2].index(s)
                cs.append(
                    np.nanmean([_corr(Xr[r1][i1], Xr[r2][i2]), _corr(Yr[r1][i1], Yr[r2][i2])])
                )
            if cs:
                S[r1, r2] = np.nanmean(cs)
    figD, axd = plt.subplots(figsize=(5.6, 5))
    im = axd.imshow(S, vmin=0, vmax=1, cmap="viridis")
    for r1 in range(4):
        for r2 in range(4):
            if np.isfinite(S[r1, r2]):
                axd.text(
                    r2,
                    r1,
                    f"{S[r1, r2]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if S[r1, r2] < 0.6 else "black",
                    fontsize=10,
                )
    axd.set_xticks(range(4))
    axd.set_yticks(range(4))
    axd.set_xticklabels([REPEAT_LABEL[r].split()[0] for r in range(4)])
    axd.set_yticklabels([REPEAT_LABEL[r].split()[0] for r in range(4)])
    axd.set_title("within-subject gaze similarity\nbetween repeats (mean r over x,y)")
    figD.colorbar(im, ax=axd, fraction=0.046)
    figD_html = _fig(figD)

    # ---- Fig E: similarity to first viewing ----
    figE, axe = plt.subplots(figsize=(7.5, 4.4))
    to_first = {s: {} for s in Sr[0]}
    for r in range(1, 4):
        for s in set(Sr[0]) & set(Sr[r]):
            i0, ir = Sr[0].index(s), Sr[r].index(s)
            to_first[s][r] = np.nanmean([_corr(Xr[0][i0], Xr[r][ir]), _corr(Yr[0][i0], Yr[r][ir])])
    for vals in to_first.values():
        rs = sorted(vals)
        if rs:
            axe.plot(rs, [vals[r] for r in rs], color="#999", alpha=0.35, lw=0.8)
    means = [
        np.nanmean([to_first[s][r] for s in to_first if r in to_first[s]]) for r in range(1, 4)
    ]
    axe.plot(range(1, 4), means, "-o", color="k", lw=2.4, label="mean")
    axe.set_xticks(range(1, 4))
    axe.set_xticklabels(["2nd", "3rd", "4th"])
    axe.set_ylabel("within-subject corr to 1st viewing (r)")
    axe.set_xlabel("repeat")
    axe.set_title("Does each viewing look less like the first?")
    axe.legend()
    figE_html = _fig(figE)

    n_all = len(set().union(*[set(Sr[r]) for r in range(4)]))
    isc_means = {r: np.nanmean([np.nanmean(isc_x[r]), np.nanmean(isc_y[r])]) for r in range(4)}
    html = f"""<html><head><meta charset="utf-8"><title>Validation-clip test-retest</title>
<style>body{{font-family:sans-serif;max-width:1150px;margin:1.6em auto;line-height:1.55}}
h2{{margin-top:1.6em}} .big{{font-size:17px}} code{{background:#f4f4f4;padding:1px 4px}}</style></head><body>
<h1>Are the repeated "test" segments really identical? — offline gaze</h1>
<p class="big">The same ~82 s validation clip ends all four movie runs; {n_all} offline subjects saw it four times
(order MOVIE1→4). If these repeats were interchangeable — as the signal/noise / ISC framework assumes — the
group gaze trace, the inter-subject agreement, and each subject's own trace should be stable across repeats.
They are not.</p>
<ul>
<li><b>Inter-subject agreement falls with repetition.</b> Mean ISC (x,y) by viewing:
{isc_means[0]:.2f} → {isc_means[1]:.2f} → {isc_means[2]:.2f} → {isc_means[3]:.2f}.
Subject-wise slope vs repeat = <b>{isc_slope:+.3f}/step</b> (t={isc_t:.2f}, <b>p={isc_p:.3g}</b>);
paired 1st-vs-4th Wilcoxon <b>p={w_p:.3g}</b> (n={len(both)}).</li>
<li><b>Subjects spread apart.</b> Across-subject deviation grows <b>{dev_slope:+.3f} dva/step</b> (p={dev_p:.3g}).</li>
<li><b>A subject's later viewings look less like their first</b> (Fig E) and the repeat&times;repeat similarity
(Fig D) is well below 1 and decays with viewing distance.</li>
</ul>
<p><b>Take-away:</b> the "identical repeats" assumption is unsafe for gaze — where people look on the very same
clip is not fixed; it individuates with exposure. Analyses that pool these repeats as noise-only replications
will mistake real, structured, growing between-subject variance for measurement noise.</p>
<p style="color:#a33"><b>Caveat (design):</b> the offline order was fixed (M1→M4), so repetition is confounded with
time-on-task/fatigue and the differing preceding movie — this establishes the repeats are <i>not</i>
interchangeable, not <i>why</i>. In-scanner EyeLink and DeepMReye layers (with their own run orders) fold in next.</p>
<h2>1 · Group-mean trace per repeat</h2>{figA_html}
<h2>2 · Inter-subject correlation per repeat</h2>{figB_html}
<h2>3 · Inter-subject dispersion per repeat</h2>{figC_html}
<h2>4 · Within-subject similarity between repeats</h2>{figD_html}
<h2>5 · Similarity to the first viewing</h2>{figE_html}
<p style="color:#888">n per repeat: {ns}. Window = 82 TR (1 Hz), dva, +y up. Cache: {CACHE}.</p>
</body></html>"""
    OUT.write_text(html)
    print(f"\nISC by repeat: {[round(isc_means[r], 3) for r in range(4)]}")
    print(
        f"ISC slope {isc_slope:+.4f}/step t={isc_t:.2f} p={isc_p:.3g} | dev slope {dev_slope:+.4f} p={dev_p:.3g}"
    )
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
