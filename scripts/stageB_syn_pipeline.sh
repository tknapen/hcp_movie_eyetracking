#!/usr/bin/env bash
# =============================================================================
# scripts/stageB_syn_pipeline.sh — retrain on the re-registered eyeball boxes
#
# WHY: every production box was cut after deepMReye's default linear Similarity
# registration, which clips the orbit in 68% of PA runs and 11% of AP runs
# (docs/stageB_production.md §5c). scripts/stageB_reextract_all.py re-cuts every
# run with transforms=['Affine','Affine','SyNAggro'] into stageB_all_syn/.
# This retrains and re-validates on those boxes, changing NOTHING else, so the
# old and new arms differ only in registration.
#
#   stage 1  QA the new boxes and print old-vs-new placement rates
#   stage 2  freeze cohorts (copied from the existing AP/PA cohorts, so the
#            leave-subject-out split is bit-identical to the arms we compare to)
#   stage 3  train the AP model on the new boxes  -> stageB_ap_syn
#   stage 4  train the PA model on the new boxes  -> stageB_pa_syn
#   stage 5  validate both and print the comparison vs the old arms
#
#   bash scripts/stageB_syn_pipeline.sh            # all stages
#   bash scripts/stageB_syn_pipeline.sh 3 4 5      # just the training + scoring
#
# Idempotent: each stage skips finished work (done-markers / existing outputs).
# Requires stageB_all_syn/ to be populated first; stage 1 refuses to run on a
# partial re-extraction unless HCPET_ALLOW_PARTIAL=1.
#
# Tunables:
#   HCPET_MM_EPOCHS        fine-tune epochs (production used 10)       [10]
#   HCPET_GPU_MIN_FREE_MB  free VRAM required before training starts   [10000]
#   HCPET_GPU_WAIT_MIN     max minutes to wait for that capacity       [120]
# =============================================================================
set -uo pipefail

PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJ" || exit 1
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"

SYN=data/generated/stageB_all_syn          # the re-registered boxes
AP_OLD=data/generated/stageB_ap            # production arms, for the cohort + comparison
PA_OLD=data/generated/stageB_pa
AP_NEW=data/generated/stageB_ap_syn
PA_NEW=data/generated/stageB_pa_syn
export HCPET_MM_EPOCHS=${HCPET_MM_EPOCHS:-10}
GPU_MIN_FREE_MB=${HCPET_GPU_MIN_FREE_MB:-10000}
GPU_WAIT_MIN=${HCPET_GPU_WAIT_MIN:-120}

mkdir -p logs results/dashboard
LOG="logs/stageB_syn_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== stageB_syn_pipeline start $(date)  (log: $LOG) =="

command -v pixi >/dev/null || { echo "FATAL: pixi not on PATH"; exit 1; }
command -v uv   >/dev/null || { echo "FATAL: uv not on PATH"; exit 1; }
[ -d "$SYN" ] || { echo "FATAL: $SYN missing — run scripts/stageB_reextract_all.py first"; exit 1; }

# Pick the emptiest GPU and wait for capacity rather than OOM-ing (the node is shared).
pick_gpu() {
  local gpu free waited=0
  while :; do
    gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
            sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")
    [ "${free:-0}" -ge "$GPU_MIN_FREE_MB" ] && break
    if [ "$waited" -ge "$GPU_WAIT_MIN" ]; then
      echo "   WARNING: best GPU $gpu has only ${free} MiB free after ${waited} min — trying anyway" >&2
      break
    fi
    echo "   waiting for GPU: best is GPU $gpu, ${free} MiB free (need $GPU_MIN_FREE_MB); ${waited}/${GPU_WAIT_MIN} min" >&2
    sleep 180
    waited=$((waited + 3))
  done
  echo "$gpu"
}

# ---------------------------------------------------------------- stage 1 ----
stage1() {
  echo "-- stage 1: QA the re-registered boxes --"
  local n_syn n_expected
  n_syn=$(ls "$SYN"/mask_*.p 2>/dev/null | wc -l)
  n_expected=$(ls data/generated/stageB_all/mask_*.p 2>/dev/null | wc -l)
  echo "   re-extracted boxes: $n_syn (production cohort has $n_expected)"
  if [ "$n_syn" -lt "$n_expected" ] && [ "${HCPET_ALLOW_PARTIAL:-0}" != "1" ]; then
    echo "   re-extraction is incomplete — wait for it, or set HCPET_ALLOW_PARTIAL=1"
    return 1
  fi
  uv run python scripts/analysis_regqa.py --jobs 16 || return 1
  uv run python scripts/dash_regqa.py || return 1
  # A count is not a check. Confirm the re-registration actually repaired placement before
  # spending GPU hours on it — and fail loudly if it did not, or if it regressed AP.
  uv run python scripts/analysis_regqa_gate.py || return 1
}

# ---------------------------------------------------------------- stage 2 ----
# Freeze the SAME leave-subject-out split the old arms used, so any change in
# held-out recovery is attributable to registration and nothing else.
stage2() {
  echo "-- stage 2: freeze cohorts --"
  local src dst
  for pair in "$AP_OLD:$AP_NEW" "$PA_OLD:$PA_NEW"; do
    src=${pair%%:*}; dst=${pair##*:}
    mkdir -p "$dst"
    [ -f "$src/cohort.csv" ] || { echo "   FATAL: $src/cohort.csv missing"; return 1; }
    [ -f "$dst/cohort.csv" ] || cp "$src/cohort.csv" "$dst/cohort.csv"
    ln -sfn cohort.csv "$dst/cohort_mm.csv"   # stageB_validate_mm.py reads <dir>/cohort_mm.csv
    echo "   $dst/cohort.csv: $(( $(wc -l < "$dst/cohort.csv") - 1 )) rows (copied from $src)"
  done
}

# ------------------------------------------------------------- stages 3/4 ----
# Train one encoding on the NEW boxes. stageB_production_mm.py hardcodes
# MASK_DIRS at the production dirs (same mask basenames!), so a wrapper
# repoints it at stageB_all_syn ALONE — any fallback would silently mix
# old and new registrations into one model.
train_one() {
  local enc=$1 dir=$2 fp fp_old
  echo "-- training $enc on re-registered boxes (epochs=$HCPET_MM_EPOCHS) --"
  [ -f "$dir/cohort.csv" ] || { echo "   FATAL: $dir/cohort.csv missing — run stage 2 first"; return 1; }
  # Fingerprint the actual inputs, so a model trained on a PARTIAL box set is retrained once
  # the re-extraction completes, instead of being frozen by a contentless done-marker.
  fp="boxes=$(ls "$SYN"/mask_*.p 2>/dev/null | wc -l) cohort=$(cksum < "$dir/cohort.csv" | cut -d' ' -f1) epochs=$HCPET_MM_EPOCHS seed=${HCPET_MM_SEED:-0}"
  fp_old=$(cat "$dir/TRAIN.done" 2>/dev/null || true)
  if [ -f "$dir/TRAIN.done" ] && [ -f "$dir/model_inference.weights.h5" ]; then
    if [ "$fp" = "$fp_old" ]; then
      echo "   already trained on these inputs ($fp) — skipping"
      return 0
    fi
    echo "   inputs changed since last training:"
    echo "     was: $fp_old"
    echo "     now: $fp"
    echo "   retraining."
  fi
  cat > "$dir/_train_syn.py" <<'PY'
import os, sys
sys.path.insert(0, "scripts")
from pathlib import Path
import stageB_production_mm as m
m.MASK_DIRS = [Path("data/generated/stageB_all_syn")]   # re-registered boxes ONLY
raise SystemExit(m.main())
PY
  local gpu; gpu=$(pick_gpu)
  # An empty/garbage index would set CUDA_VISIBLE_DEVICES="" — which hides every GPU and
  # silently fine-tunes on CPU for hours rather than failing.
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "   FATAL: no usable GPU (nvidia-smi returned '$gpu') — refusing to train on CPU"; return 1; }
  echo "   training on GPU $gpu"
  HCPET_MM_DIR="$dir" HCPET_MM_COHORT="$dir/cohort.csv" CUDA_VISIBLE_DEVICES="$gpu" \
    HCPET_MM_SEED="${HCPET_MM_SEED:-0}" \
    pixi run -e deepmreye python "$dir/_train_syn.py"
  local rc=$?
  [ "$rc" -eq 0 ] || { echo "   $enc training FAILED (rc=$rc)"; return 1; }
  printf '%s' "$fp" > "$dir/TRAIN.done"   # record WHAT was trained on, not just that it was
  echo "   $enc done -> $dir/model_inference.weights.h5"
}

stage3() { train_one AP "$AP_NEW"; }
stage4() { train_one PA "$PA_NEW"; }

# ---------------------------------------------------------------- stage 6 ----
# HARMONIZE. The AP/PA split existed only because registration failed on PA; with that
# fixed there is no reason to keep two models. Train ONE pooled model on all four movies
# and check it matches the per-encoding pair — if it does, it becomes the single production
# model (more training data, one pipeline, one convention). The cohort is the union of the
# two frozen cohorts, so the leave-subject-out split is unchanged and still comparable.
MM_NEW=data/generated/stageB_mm_syn

stage6() {
  echo "-- stage 6: harmonized pooled model (all four movies) --"
  mkdir -p "$MM_NEW"
  if [ ! -f "$MM_NEW/cohort.csv" ]; then
    { head -1 "$AP_NEW/cohort.csv"; tail -n +2 -q "$AP_NEW/cohort.csv" "$PA_NEW/cohort.csv" | sort -u; } \
      > "$MM_NEW/cohort.csv" || return 1
  fi
  ln -sfn cohort.csv "$MM_NEW/cohort_mm.csv"
  echo "   pooled cohort: $(( $(wc -l < "$MM_NEW/cohort.csv") - 1 )) rows (union of the frozen AP + PA cohorts)"
  train_one POOLED "$MM_NEW"
}

stage7() {
  echo "-- stage 7: validate the pooled model and compare with the per-encoding pair --"
  HCPET_MM_DIR="$MM_NEW" HCPET_MM_OUT=results/dashboard/dash_mm_syn.html \
    HCPET_MM_PRIOR=none uv run python scripts/stageB_validate_mm.py || return 1
  uv run python scripts/analysis_harmonize_compare.py || return 1
}

# ---------------------------------------------------------------- stage 5 ----
stage5() {
  echo "-- stage 5: validate + compare old vs new registration --"
  # score the old arms FIRST with the current scorer, so the new arms can use them as the
  # matched baseline instead of the hardcoded numbers from an unrelated 2026-07 experiment
  for d in "$AP_OLD" "$PA_OLD"; do
    if [ ! -f "$d/validation_mm.csv" ]; then
      [ -e "$d/cohort_mm.csv" ] || ln -s cohort.csv "$d/cohort_mm.csv"
      HCPET_MM_DIR="$d" HCPET_MM_OUT="results/dashboard/dash_$(basename "$d")_baseline.html" \
        HCPET_MM_PRIOR=none uv run python scripts/stageB_validate_mm.py || return 1
    fi
  done
  HCPET_MM_DIR="$AP_NEW" HCPET_MM_OUT=results/dashboard/dash_ap_syn.html \
    HCPET_MM_PRIOR="$AP_OLD/validation_mm.csv" \
    uv run python scripts/stageB_validate_mm.py || return 1
  HCPET_MM_DIR="$PA_NEW" HCPET_MM_OUT=results/dashboard/dash_pa_syn.html \
    HCPET_MM_PRIOR="$PA_OLD/validation_mm.csv" \
    uv run python scripts/stageB_validate_mm.py || return 1
  uv run python scripts/analysis_syn_compare.py || return 1
}

# ------------------------------------------------------------------ driver ---
if [ $# -eq 0 ]; then set -- 1 2 3 4 5; fi
for st in "$@"; do
  case "$st" in
    1) stage1 ;; 2) stage2 ;; 3) stage3 ;; 4) stage4 ;; 5) stage5 ;; 6) stage6 ;; 7) stage7 ;;
    *) echo "unknown stage '$st' (use 1 2 3 4 5 6 7)"; exit 2 ;;
  esac
  rc=$?
  [ "$rc" -eq 0 ] || { echo "== stage $st FAILED (rc=$rc) — stopping =="; exit "$rc"; }
done
echo "== stageB_syn_pipeline finished $(date) =="
