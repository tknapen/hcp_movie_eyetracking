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
def _(pad):
    stakes = pad.pa_stakes()
    return (stakes,)


@app.cell
def _(mo, stakes):
    mo.md(f"""
    ## The decisions (yours)

    What hangs on this: **{stakes["pa_epis_preprocessed"]} PA EPIs** are preprocessed;
    only **{stakes["pa_runs_with_good_eyelink"]}** of them have GOOD EyeLink — so
    **~{stakes["pa_runs_without_any_trace"]} MOVIE2/3 runs currently have no usable gaze
    trace at all**. (For scale: the deployed AP salvage contributes
    {stakes["ap_salvage_trusted"]} trusted runs across {stakes["ap_salvage_subjects"]} subjects.)

    | option | trigger | consequence |
    |---|---|---|
    | **A — adopt topup for PA** | corrected-on-corrected Δ > +0.15 | add topup to the PA pipeline; train a corrected PA model; extend salvage to MOVIE2/3; **harmonize**: topup-correct AP too, so both encodings share one pipeline and one convention |
    | **B — PA per-run euc-gated** | Δ ≈ 0 (deficit is not distortion) | keep uncorrected PA, release only runs passing the euc confidence gate (the bimodal good tail); MOVIE2/3 coverage stays sparse and is *honestly flagged* — never filled with a fake trace |
    | **C — intermediate** | correction helps some runs, not the median | per-run best-of-both gated by euc; more bookkeeping, decide only with the per-run slopegraph above in hand |

    Under every option the **release contract** holds: each trace carries per-TR
    `source`/`quality`; a missing PA trace ships as `missing`, never imputed
    (`docs/data_access_plan.md`). Related open calls that interact: the euc ≤ 1.6
    operating point (★11) and the 62 untrusted AP runs (★11), and whether corrected-arm
    adoption triggers re-emitting AP salvage after harmonization.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ---
    *Provenance: uncorrected arms `data/generated/stageB_mm|stageB_pa/validation_mm.csv`
    (scored 2026-08-20 with the frozen scorer); box quality
    `data/generated/encoding_boxquality.parquet`; 6-run test
    `data/generated/topup_test/topup_compare.csv`; corrected arm
    `data/generated/stageB_pa_corr/` (in progress). Experiment log
    `logs/stageB_pa_corr_*.log`; design `docs/stageB_production.md` §5;
    runbook `scripts/stageB_pa_corrected.sh`.*
    """)
    return


if __name__ == "__main__":
    app.run()
