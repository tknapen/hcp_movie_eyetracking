import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from hcpet import padecision as pad

    return mo, pad


@app.cell
def _(mo):
    mo.md("""
    # ✅ RESOLVED (2026-08-22): PA was a registration failure, and it is fixed

    Re-extracting the cohort with `transforms=['Affine','Affine','SyNAggro']` lifted PA box
    placement from **32% to 94.5%** and PA held-out recovery from **r = 0.10 to r = 0.70**
    — hitting the 0.73 that already-well-placed PA runs achieved, exactly as predicted.
    AP did not regress (0.836 → 0.832) and **AP salvage improved (+0.343 → +0.535)**.
    Four runs that were previously unscorable were rescued outright.

    The page below is the investigation that led there, kept as the record. Its topup
    verdict stands; its "instability" reading of the churn was wrong — that churn was
    registration re-rolling. Current numbers: `docs/stageB_production.md` §5c and
    `results/dashboard/dash_regqa.html`.

    ---
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    # The PA question — evidence and decisions

    **Why this matters:** deepMReye gaze reconstruction works at the published benchmark on
    the AP-encoded runs (MOVIE1/4) but fails on most PA runs (MOVIE2/3) — **half the movie
    dataset**. Anyone we hand this dataset to gets either a correct PA trace, an honestly
    flagged gap, or — the one unacceptable outcome — a wrong trace that looks fine. This
    notebook holds the complete evidence base, tracks the decisive experiment, and frames
    the decisions that are yours to make. Thin notebook: logic in `hcpet.padecision`;
    background in `docs/stageB_production.md`.
    """)
    return


@app.cell
def _(pad):
    status = pad.experiment_status()
    return (status,)


@app.cell
def _(mo, status):
    _done = status["topup_corrected"]
    _n = status["cohort_runs"]
    mo.md(f"""
    ## Experiment status (`scripts/stageB_pa_corrected.sh`, live — re-run notebook to refresh)

    | stage | state |
    |---|---|
    | pre-flight (fieldmap coverage) | **{status["preflight_complete"]}/{_n}** runs have SpinEchoFieldMap AP+PA + EPI |
    | 1 · topup correction | **{_done}/{_n}** corrected ({status["topup_failed_runs"]} failed) |
    | 2 · eyeball-box re-extraction | **{status["masks_extracted"]}** corrected masks |
    | 4 · corrected fine-tune | {"**done**" if status["train_done"] else "pending"} |
    | 5 · corrected arm scored | {"**done — verdict below**" if status["corrected_scored"] else "pending"} |
    """)
    return


@app.cell
def _(pad):
    val_mm = pad.load_validation("stageB_mm")
    val_pa = pad.load_validation("stageB_pa")
    val_corr = pad.load_validation("stageB_pa_corr")
    return val_corr, val_mm, val_pa


@app.cell
def _(mo):
    mo.md("""
    ## Evidence 1 — the encoding gap is large and systematic

    The multi-movie model (121 GOOD training runs, leave-subject-out) looked mediocre pooled
    (mean 0.54). Split by phase encoding, the pooled number is a mixture artifact: AP held-out
    runs sit at the deepMReye paper bar, PA runs near zero. Separate AP-only / PA-only models
    reproduce this exactly (AP-only 0.81, PA-only 0.24), so it is **not a pooling artifact**.
    """)
    return


@app.cell
def _(pad, val_mm):
    fig_gap = pad.fig_encoding_gap(val_mm)
    fig_gap
    return


@app.cell
def _(mo):
    mo.md("""
    ## Evidence 2 — the *input* differs: PA eyeball tSNR is half of AP

    Same subjects, same scanner, same week — only the phase-encoding direction differs.
    Susceptibility distortion/dropout at the orbits under PA is the working mechanism
    (and PA training loss floors at ~3.5 vs AP ~2.6).
    """)
    return


@app.cell
def _(pad):
    bq = pad.load_boxquality()
    return (bq,)


@app.cell
def _(bq, pad):
    fig_bq = pad.fig_boxquality(bq)
    fig_bq
    return


@app.cell
def _(mo):
    mo.md("""
    ## Evidence 3 — but PA failure is *bimodal*, and the first topup test was confounded

    Two facts prevent a blanket "discard PA": a minority of PA runs recover fine even
    uncorrected (below), and the July 8 topup test — which nominally showed "+0.02, no
    rescue" — evaluated **corrected** boxes with a model **trained on uncorrected** boxes.
    That distribution shift shows in its per-run pattern: correction rescued the worst run
    (380036: 0.09 → 0.68) and broke the best (155938: 0.75 → 0.13), while eyeball tSNR
    rose 10.3 → 15.3. The mean delta of a mixed pattern is not a verdict.
    """)
    return


@app.cell
def _(pad, val_pa):
    fig_bimodal = pad.fig_pa_bimodal(val_pa)
    fig_bimodal
    return


@app.cell
def _(pad):
    t6 = pad.load_topup6()
    return (t6,)


@app.cell
def _(pad, t6):
    fig_t6 = pad.fig_topup6(t6)
    fig_t6
    return


@app.cell
def _(mo):
    mo.md("""
    ## The experiment now running: corrected-on-corrected

    The clean design removes the confound: FSL-topup-correct **every** run of the frozen
    stageB_pa cohort (88 runs — 67 train, 13 held-out, 8 salvage; full fieldmap coverage
    confirmed by pre-flight), re-extract eyeball boxes from corrected EPIs, fine-tune with
    the *exact* uncorrected recipe (same cohort split, same `datasets_1to6.h5` init, same
    10 epochs), and score both arms with the identical scorer on the **intersection** of
    runs scored in both. Decisive metric: held-out median r vs the subject's own EyeLink.
    """)
    return


@app.cell
def _(pad, val_corr, val_pa):
    pairs = pad.paired_heldout(val_pa, val_corr)
    result = pad.verdict(pairs)
    return pairs, result


@app.cell
def _(mo, pad, pairs, result):
    if pairs is None:
        verdict_view = mo.md(
            "⏳ **Corrected arm not scored yet.** The experiment writes "
            "`data/generated/stageB_pa_corr/validation_mm.csv` when stage 5 finishes "
            "(~13 h total); re-run this notebook then."
        )
    else:
        _v = (
            "**TOPUP RESCUES PA** — adopt correction in the PA pipeline"
            if result["rescued"]
            else (
                "**correction does not rescue PA** — the deficit is not (only) geometric distortion"
            )
        )
        verdict_view = mo.vstack(
            [
                mo.md(
                    f"### Verdict: {_v}\n"
                    f"Held-out median r: {result['median_uncorrected']:+.3f} → "
                    f"{result['median_corrected']:+.3f} (Δ {result['delta']:+.3f}, n={result['n']}; "
                    f"bar ±{pad.VERDICT_DELTA})"
                ),
                pad.fig_arm_comparison(pairs),
            ]
        )
    verdict_view
    return


@app.cell
def _(mo):
    mo.md("""
    ## ⚠️ The cause, found 2026-08-21: the eyeball box is mis-placed

    The per-run churn above (155938 MOVIE3 0.74 → 0.03; 380036 MOVIE2 0.09 → 0.63) is not
    model instability, and the PA deficit is not a property of PA data. **It is a
    registration failure**, found by QA-ing the extracted boxes themselves
    (`hcpet.regqa`, `results/dashboard/dash_regqa.html`).

    deepMReye registers each run to its template with a **linear `Similarity` transform**
    and then cuts a **fixed** box in template space. When that registration is slightly
    off, the box clips the orbit — it still contains bright tissue, still trains, still
    produces confident output, and the existing `nonzero_frac ≥ 0.05` gate never notices.
    `edge_frac` (share of eyeball-bright voxels touching the box boundary) measures it.

    - **AP boxes are well-placed 89% of the time; PA boxes only 32%.**
    - **Causal, tested within AP alone so encoding cannot confound:** AP salvage runs with a
      placed box score median r = **+0.531** vs the normative trace; clipped ones **+0.021**
      (n=295, Mann-Whitney p = 6e-17).
    - **It explains the encoding gap:** PA runs *with* a placed box recover at median
      r = **+0.73**, close to AP's +0.82. PA runs with a clipped box give +0.09.
    - **It explains this topup experiment:** correction does not fix placement (median
      edge_frac 0.086 → 0.084; it repaired 8 runs and broke 11). It merely re-rolled
      marginal registrations — exactly the churn seen in the slopegraph.
    - The failure is systematic, not random: the eyeball mass spills over the **z_hi** face
      (0.149 of bright voxels vs 0.004 when well-placed).

    **We never tried the documented remedy.** Every extraction used the default
    `transforms=None`; deepMReye's own source says to use
    `transforms=['Affine','Affine','SyNAggro']` when registration fails QC.
    `scripts/stageB_regfix_pilot.py` is testing that on 7 mis-placed PA runs.

    The `euc` analysis below still matters for release gating — but read it knowing that
    `euc` is blind to mis-placement, which is why 10 clipped runs shipped as *trusted*.
    """)
    return


@app.cell
def _(pad, val_corr, val_mm, val_pa):
    fig_gate = pad.fig_gate_strength(val_mm, val_pa, val_corr)
    fig_gate
    return


@app.cell
def _(pad, pairs, val_corr, val_mm, val_pa):
    deploy = pad.deployability(val_mm, val_pa, val_corr, pairs)
    stakes = pad.pa_stakes()
    return deploy, stakes


@app.cell
def _(deploy, mo):
    mo.md(f"""
    **The confidence gate does not transfer to PA.** corr(euc, accuracy):
    AP **{deploy["ap_gate"]:+.2f}** (deployed pipeline) · PA uncorrected
    **{deploy["pa_uncorrected_gate"]:+.2f}** · PA corrected **{deploy["pa_corrected_gate"]:+.2f}**.
    The AP number is what a *usable* gate looks like. Correction **destroys** what gate PA had
    ({deploy["pa_uncorrected_gate"]:+.2f} → {deploy["pa_corrected_gate"]:+.2f}) — another
    reason not to adopt it. But look at the middle panel before concluding PA is hopeless:
    its three accurate runs are exactly its three most-confident runs. The sweep below asks
    whether a *strict* gate could ship them.

    **But the signal is there.** Taking the better arm per run — an *oracle* we cannot
    actually implement — gives median **{deploy["oracle_best_of_both"]:+.2f}**, far above
    either arm alone. Most PA runs are recoverable by *some* training; we just cannot
    identify which one succeeded. That points at seed/ensemble instability rather than
    missing information in the data, and it is the cheapest remaining lever (all corrected
    and uncorrected masks already exist — no more topup needed).

    ⚠️ **Read the median delta with care.** n={deploy["paired_n"]} paired held-out runs,
    one training run per arm, and per-run swings up to **{deploy["max_run_swing"]:.2f}**. That
    supports "correction does not *rescue* PA" (a rescue would be large and consistent); it
    does **not** support "correction hurts" — that delta is well inside the churn.
    """)
    return


@app.cell
def _(pad, val_pa):
    sweep = pad.gate_sweep(val_pa, [1.70, 1.75, 1.80, 1.90, 2.00])
    sweep
    return


@app.cell
def _(mo):
    mo.md("""
    **A strict gate on the *uncorrected* PA model does work — at low yield.** At
    `euc ≤ 1.70` it selects 3 of 10 held-out runs and the **worst** one it lets through is
    r = +0.67 — comparable to AP quality. The next run up (euc 1.76) is r = -0.13, so the
    separation is clean, not a gradual trade-off. On the corrected arm no threshold
    separates anything.

    ⚠️ This threshold was read off the same 10 runs it is evaluated on, so the *yield*
    (~30%) and the exact cut are provisional — they need confirming on runs that did not
    choose them. That validation, not more topup, is the thing standing between us and
    shipping a PA subset.
    """)
    return


@app.cell
def _(result):
    delta_txt = "delta pending" if result is None else f"Δ {result['delta']:+.3f}"
    return (delta_txt,)


@app.cell
def _(delta_txt, deploy, mo, stakes):
    mo.md(f"""
    ## The decisions (yours)

    What hangs on this: **{stakes["pa_epis_preprocessed"]} PA EPIs** are preprocessed;
    only **{stakes["pa_runs_with_good_eyelink"]}** of them have GOOD EyeLink — so
    **~{stakes["pa_runs_without_any_trace"]} MOVIE2/3 runs currently have no usable gaze
    trace at all**. (For scale: the deployed AP salvage contributes
    {stakes["ap_salvage_trusted"]} trusted runs across {stakes["ap_salvage_subjects"]} subjects.)

    | option | status | consequence |
    |---|---|---|
    | **A — adopt topup for PA** | ❌ **ruled out** | no rescue ({delta_txt} on the paired held-out median), and it does not fix the actual cause (box placement). |
    | **E — fix the registration** | ⭐⭐ **the real fix — do this first** | re-extract with `transforms=['Affine','Affine','SyNAggro']` (deepMReye's own documented remedy, never tried). If placement rates approach AP's 89%, PA becomes usable at r≈0.73 — roughly **{stakes["pa_runs_without_any_trace"]} MOVIE2/3 runs** currently without any trace. Pilot running on 7 mis-placed runs. |
    | **F — add a placement gate to the release** | ⭐⭐ **do regardless, immediately** | `edge_frac ≤ 0.05` alongside the `euc` gate. On the shipped AP salvage it removes **10 of 233 trusted runs** whose traces are ~0 accuracy. Cheap, already computed for every run. |
    | **B — ship PA `missing`** | ✅ interim | correct but concedes data that E may recover; revisit after the pilot. |
    | **C — strict euc gate on PA** | ⚠️ superseded | `euc ≤ 1.70` shipping ~30% of PA is roughly the ~32% that happen to be well-placed — i.e. it was a *proxy* for placement. Gate on placement directly instead. |
    | **D — seed ensemble** | 🔬 later | worth revisiting only after registration is fixed; the oracle bound {deploy["oracle_best_of_both"]:+.2f} likely reflects which arm happened to register, not training seed. |

    Under every option the **release contract** holds: each trace carries per-TR
    `source`/`quality`; a missing PA trace ships as `missing`, never imputed
    (`docs/data_access_plan.md`). **The AP side needs the F re-gate too** — 4% of what we
    already released is wrong — and AP/PA harmonization becomes natural once both
    encodings share one *correct* registration.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    *Provenance: uncorrected arms `data/generated/stageB_mm|stageB_pa/validation_mm.csv`;
    box quality `data/generated/encoding_boxquality.parquet`; 6-run predict-only test
    `data/generated/topup_test/topup_compare.csv`; corrected arm
    `data/generated/stageB_pa_corr/validation_mm.csv` (88/88 runs topup-corrected,
    64-run fine-tune, completed 2026-08-21). Both arms scored with the same frozen
    scorer on movie-content TRs. Experiment log `logs/stageB_pa_corr_*.log`; design
    `docs/stageB_production.md` §5; runbook `scripts/stageB_pa_corrected.sh`.*
    """)
    return


if __name__ == "__main__":
    app.run()
