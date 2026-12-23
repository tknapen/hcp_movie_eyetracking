# justfile — see lab-conventions/reference/commands.md
set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# --- environment ---------------------------------------------------------

# Sync the full environment (uv + pixi if present)
sync:
    @if [ -f pixi.lock ]; then pixi install --locked; fi
    uv sync --locked

# Update lockfiles (run when pyproject.toml changes)
lock:
    uv lock
    @if grep -q '\[tool.pixi' pyproject.toml; then pixi install; fi

# --- code quality --------------------------------------------------------

lint:
    uv run ruff check --fix
    uv run ruff format

typecheck:
    uv run ty check src

# --- tests ---------------------------------------------------------------

test *args:
    uv run pytest {{args}}

test-slow:
    uv run pytest -m slow

# --- notebooks -----------------------------------------------------------

notebook name:
    uv run marimo edit notebooks/{{name}}.py

notebook-check:
    uv run marimo check --strict notebooks/*.py

# --- the gate ------------------------------------------------------------

# Run everything CI runs. If this passes, you're done.
check: lint typecheck test notebook-check
    @echo "All checks passed."

# --- pipelines -----------------------------------------------------------

pipeline-dry:
    uv run snakemake -n

pipeline cores="8":
    uv run snakemake --cores {{cores}}

pipeline-slurm jobs="50":
    uv run snakemake --executor slurm --jobs {{jobs}} --workflow-profile workflow/profiles/slurm

# --- doing science -------------------------------------------------------

# Append a stamped decision-log entry for an analysis (see the logging-decisions skill)
log analysis:
    #!/usr/bin/env bash
    set -euo pipefail
    f="docs/notes/{{analysis}}.log.md"
    mkdir -p "$(dirname "$f")"
    {
      echo ""
      echo "## $(date -u +%Y-%m-%d) · commit $(git rev-parse --short HEAD) · exploratory"
      echo ""
      echo "**Question.** "
      echo "**Expectation.** (gate tier: 1–3 sentences — what the run is for, what would change the reading; written before the run)"
      echo "**Decision.** "
      echo "**Alternatives considered.** "
      echo "**Why.** "
      echo "**Ruled out.** "
      echo "**Open questions.** "
      echo "**Status.** Candidate reading: …  (the call is the user's)"
    } >> "$f"
    "${EDITOR:-nano}" "$f"

# --- maintenance ---------------------------------------------------------

# Install pre-commit hooks
hooks:
    uv run pre-commit install

# Clean caches and build artifacts. Does NOT touch data/.
clean:
    rm -rf .pytest_cache .ruff_cache .pyrefly_cache .hypothesis htmlcov dist build
    find . -type d -name __pycache__ -exec rm -rf {} +

# --- project-specific ----------------------------------------------------

# Re-render the PA decision notebook to a static HTML dashboard
# (results/dashboard/dash_pa_decision.html). Re-run after the
# stageB_pa_corrected.sh experiment finishes to bake in the verdict.
pa-decision:
    uv run marimo export html notebooks/02_pa_decision.py -o results/dashboard/dash_pa_decision.html


# Build the project-status site (results/dashboard/status/): placement before/after
# registration, recovery, release coverage. CPU only; reads data/generated + the derivative.
dashboards:
    uv run python scripts/build_status_site.py

# Gate-0 triage: tabulate HCP eyetrack_summary.csv usability (eyefrac/TRcount).
# With no arg, uses HCPET_HCP_RAW_ROOT from .env/project.yaml.
gate0-summary root="":
    uv run python -m hcpet.cli gate0-summary {{root}}

# Gate-0 feasibility: eyeball-FOV bounding-box check on HCP EPIs.
# With no arg, globs MOVIE EPIs under the configured HCP root.
gate0-fov glob="":
    uv run python -m hcpet.cli gate0-fov {{glob}}

# Eyeball-box review page (all re-registered boxes; verdicts live in the artifact)
box-review:
    uv run python scripts/build_box_review.py

# --- group-median gaze reference, Phase 1 (docs/stageB_groupmedian.md) --------

# Stage-A tiers for runs the usability table could not grade (500 Hz HTARGET, missing TRIALIDs)
gm-recover jobs="16":
    uv run python scripts/build_usability_table.py --recover --jobs {{jobs}}

# How much a TR grid fitted from TRIALID 1 alone changes a run's path (full-marker runs)
gm-validate-grid jobs="16":
    uv run python scripts/validate_tr_grid.py --jobs {{jobs}}

# Conservative per-TR gaze for every HCP .asc (CPU, ~20 min at 16 jobs).
# Extra args go to the script, e.g. `just gm-clean 16 --set dmz_ms=250 --out data/generated/gm_dmz250`
gm-clean jobs="16" *args="":
    uv run python scripts/build_conservative_traces.py --jobs {{jobs}} {{args}}

# Ground truth, group-median path, checks, flicker per TR and results/dashboard/dash_gm_gaze.html
gm-reference *args="":
    uv run python scripts/build_gaze_reference.py {{args}}

# The offline replication through the same cleaner and reference -> data/generated/gm_offline
gm-offline jobs="16":
    uv run python scripts/build_conservative_traces.py --dataset offline --jobs {{jobs}}
    uv run python scripts/build_gaze_reference.py --dataset offline

# In-scanner vs offline median: agreement, reliability vs n, per-TR divergence -> dash_gm_compare.html
gm-compare *args="":
    uv run python scripts/compare_gaze_references.py {{args}}

# Trace C: every usable in-scanner run + every offline run -> data/generated/gm_combined
gm-combined *args="":
    uv run python scripts/build_combined_reference.py {{args}}

# In-scanner data-quality report (drift, loss, calibration, noise) -> dash_gm_quality.html
gm-quality jobs="12":
    uv run python scripts/build_quality_report.py --jobs {{jobs}}

# Every EyeLink quality check on one page (Stage A, conservative clean, quality report, TR grid)
# -> dash_eyelink_qa.html; run gm-quality first if the cleaner changed
eyelink-qa:
    uv run python scripts/build_dash_eyelink_qa.py

# In-scanner selection titrated to the offline experiment's precision (trace D) -> dash_gm_titrate.html
gm-titrate:
    uv run python scripts/titrate_offline_target.py

# Everything Phase 1 on one page (quality, traces A/B/C, sweep, CV design) -> dash_gm_report.html
gm-report:
    uv run python scripts/build_gm_report.py

# Clean every run under every setting of configs/gm_sweep.yaml (CPU, ~20 min one-at-a-time)
gm-sweep jobs="16" *args="":
    uv run python scripts/sweep_conservative.py --jobs {{jobs}} {{args}}

# Score every sweep setting -> data/generated/gm/sweep/summary.tsv, dash_gm_sweep.html
gm-sweep-report *args="":
    uv run python scripts/report_sweep.py {{args}}

# --- group-median deepMReye CV, Phase 2 (docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md)

# Frozen folds, leave-subjects-out GOOD medians, labels, run lists (CPU, ~20 s)
gm-cv-build:
    bash scripts/stageB_gm_pipeline.sh build

# Fine-tune / predict one arm x seed x fold on an idle GPU (fold: 0..4 | all | cv)
gm-cv-train arm="A" seed="0" fold="cv" steps="" tag="":
    bash scripts/stageB_gm_pipeline.sh train "{{arm}}" "{{seed}}" "{{fold}}" "{{steps}}" "{{tag}}"

# Score every model vs own gaze -> results/dashboard/dash_gm_cv.html
gm-cv-score:
    bash scripts/stageB_gm_pipeline.sh score

# CV stage 1: smoke, pretrained x 5 folds, trace A x 5 folds, score (hours: run detached)
gm-cv-stage1:
    bash scripts/stageB_gm_pipeline.sh stage1
