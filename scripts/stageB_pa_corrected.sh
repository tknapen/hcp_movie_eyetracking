#!/usr/bin/env bash
# =============================================================================
# scripts/stageB_pa_corrected.sh — PA "corrected-on-corrected" experiment
#
# WHY: deepMReye recovers gaze on AP runs (held-out r~0.81) but not PA
# (held-out median r~0.245); PA eyeball tSNR is ~half of AP. The earlier 6-run
# topup test (topup_reextract_predict.py) was confounded: it predicted
# topup-CORRECTED boxes with a model TRAINED ON UNCORRECTED boxes
# (distribution shift). This is the clean design:
#   stage 1  FSL-topup-correct EVERY run in the stageB_pa cohort
#            (88 runs: 67 train + 13 heldout_good + 8 salvage; MOVIE2+MOVIE3)
#   stage 2  re-extract deepMReye eyeball boxes from the corrected EPIs
#            -> data/generated/stageB_pa_corr/masks/
#   stage 3  freeze the SAME cohort split; labels reused from labels_all/
#   stage 4  fine-tune a PA-only model with the EXACT stageB_pa recipe
#            (init datasets_1to6.h5, 10 epochs, leave-subject-out)
#   stage 5  validate corrected-on-corrected (stageB_validate_mm.py) and print
#            the comparison vs the uncorrected stageB_pa baseline, both scored
#            with the identical scorer.
#
# RUN ON A GPU NODE WITH THE LAB STORAGE (e.g. node230). The old /tank prefix
# and the VU-cluster /research/FGB-CognitivePsychology-Knapen prefix are the
# same storage; auto-detected below (override with HCPET_TANK).
#   nohup bash scripts/stageB_pa_corrected.sh &     # all stages, in order
#   bash scripts/stageB_pa_corrected.sh 1           # a single stage
#   bash scripts/stageB_pa_corrected.sh clean       # reclaim ~4.8GB/run corrected EPIs
#
# Idempotent: every stage detects finished work (per-run products or
# done-markers) and only does what is outstanding — safe to re-run after a
# crash or partial batch. Everything logs to logs/stageB_pa_corr_<ts>.log,
# plus per-run logs/topup_<subj>_<movie>.log.
#
# Tunables (env):
#   HCPET_TOPUP_JOBS      parallel topup jobs (CPU-bound, ~45 min/run)      [8]
#   HCPET_PREP_JOBS       parallel deepMReye extraction procs (~2.7min/run) [1]
#   HCPET_MM_EPOCHS       fine-tune epochs (stageB_pa used 10)              [10]
#   HCPET_GPU_MIN_FREE_MB free VRAM stage 4 needs before it starts          [10000]
#   HCPET_GPU_WAIT_MIN    max minutes to wait for that capacity             [120]
#
# Cost: stage 1 ~82 new runs x ~45min / 8 jobs ≈ 8 h and ~420 GB transient in
# data/generated/topup_test/ (topup_pa.sh hardcodes that root; 9.7 TB free as
# of 2026-08-20); stage 2 ≈ 4 h serial; stage 4 ≈ 1 h on GPU; stage 5 minutes.
# =============================================================================
set -uo pipefail   # deliberately NOT -e: per-run failures are logged + skipped

PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)   # repo root, whatever this node mounts it as
cd "$PROJ" || exit 1

TANK=${HCPET_TANK:-/tank}
[ -d "$TANK" ] || TANK=/research/FGB-CognitivePsychology-Knapen
export HCPET_TANK="$TANK"                    # topup_pa.sh honours this too
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"   # pixi + uv on cluster nodes

CORR=data/generated/stageB_pa_corr           # everything new for this experiment
PA=data/generated/stageB_pa                  # the uncorrected baseline pipeline
TOPUP=data/generated/topup_test              # topup_pa.sh hardcodes this root
COHORT_SRC=$PA/cohort.csv                    # the exact cohort stageB_pa trained on
NJOBS=${HCPET_TOPUP_JOBS:-8}
PREP_JOBS=${HCPET_PREP_JOBS:-1}
GPU_MIN_FREE_MB=${HCPET_GPU_MIN_FREE_MB:-10000}   # the fine-tune OOM'd with 8.7 GB free
GPU_WAIT_MIN=${HCPET_GPU_WAIT_MIN:-120}           # max minutes to wait for a free-enough GPU
export HCPET_MM_EPOCHS=${HCPET_MM_EPOCHS:-10}   # stageB_pa recipe (logs/stageB_pa.log)

mkdir -p logs "$CORR/epi" "$CORR/masks" results/dashboard
LOG="logs/stageB_pa_corr_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== stageB_pa_corrected start $(date)  (log: $LOG) =="

# ---- sanity: fail fast before any work --------------------------------------
[ -f "$COHORT_SRC" ] || { echo "FATAL: $COHORT_SRC missing — the frozen stageB_pa cohort is this experiment's ground truth"; exit 1; }
[ -d "$TANK/shared/2021/visual/HCP_movie_unprocessed" ] || { echo "FATAL: HCP raw root not under $TANK — set HCPET_TANK"; exit 1; }
[ -x "$TANK/tkn219/software/fsl/bin/topup" ] || { echo "FATAL: FSL topup not found under $TANK/tkn219/software/fsl"; exit 1; }
command -v pixi >/dev/null || { echo "FATAL: pixi not on PATH"; exit 1; }
command -v uv   >/dev/null || { echo "FATAL: uv not on PATH"; exit 1; }

# every unique (subject, movie) in the PA cohort — train + heldout_good + salvage
runs() { awk -F, 'NR>1 {print $1, $2}' "$COHORT_SRC" | sort -u; }

# ---------------------------------------------------------------- stage 1 ----
# Topup-correct one run. Reuses scripts/topup_pa.sh VERBATIM — it needs
# scripts/b02b0_nosub.cnf because the 7T EPI has z=85 (odd): the stock b02b0
# subsampling-by-2 levels would fail, so the _nosub config keeps subsamp=1.
# topup_pa.sh writes data/generated/topup_test/<s>_<m>/movie_corrected.nii.gz;
# the 6 runs from the July predict-only test are picked up as already done.
topup_one() {
  local s=$1 m=$2 lg="logs/topup_${1}_${2}.log"
  if bash scripts/topup_pa.sh "$s" "$m" >> "$lg" 2>&1; then
    echo "  ok    $s $m"
  else
    echo "  FAIL  $s $m  (see $lg)"
    echo "$s $m" >> "$CORR/topup_failed.txt"
  fi
}
export -f topup_one
export CORR

stage1() {
  echo "-- stage 1: FSL topup on all PA cohort runs (P=$NJOBS, ~45 min/run) --"
  : > "$CORR/topup_todo.txt"; : > "$CORR/topup_failed.txt"
  local s m
  while read -r s m; do
    # done if corrected EPI exists, or if its mask was already extracted
    # (the EPI may have been deleted by the 'clean' stage)
    [ -f "$TOPUP/${s}_${m}/movie_corrected.nii.gz" ] && continue
    [ -f "$CORR/masks/mask_${s}_7T_tfMRI_${m}_PA.p" ] && continue
    echo "$s $m" >> "$CORR/topup_todo.txt"
  done < <(runs)
  local total todo
  total=$(runs | wc -l); todo=$(wc -l < "$CORR/topup_todo.txt")
  echo "   cohort runs: $total | already done: $((total - todo)) | to correct: $todo"
  [ "$todo" -eq 0 ] && { echo "   stage 1 complete (nothing to do)."; return 0; }
  xargs -a "$CORR/topup_todo.txt" -L1 -P "$NJOBS" bash -c 'topup_one "$@"' _
  local nfail; nfail=$(wc -l < "$CORR/topup_failed.txt")
  echo "   stage 1 done: $((todo - nfail)) corrected, $nfail FAILED (failed runs drop out downstream)"
  [ "$nfail" -gt 0 ] && sed 's/^/     failed: /' "$CORR/topup_failed.txt"
  return 0
}

# ---------------------------------------------------------------- stage 2 ----
# Re-extract eyeball boxes from the corrected EPIs with the existing entry
# point scripts/stageB_preprocess.py (deepmreye env). The mask basename comes
# from the input FILENAME, so we stage canonically-named symlinks
# <subj>_7T_tfMRI_<movie>_PA.nii.gz -> movie_corrected.nii.gz: the resulting
# mask_<subj>_7T_tfMRI_<movie>_PA.p is exactly what the trainer looks up.
stage2() {
  echo "-- stage 2: re-extract eyeball boxes from corrected EPIs -> $CORR/masks --"
  : > "$CORR/extract_todo.txt"
  local s m cepi base
  while read -r s m; do
    cepi="$TOPUP/${s}_${m}/movie_corrected.nii.gz"
    base="${s}_7T_tfMRI_${m}_PA"
    [ -f "$cepi" ] || continue                          # topup failed/cleaned -> skip
    [ -f "$CORR/masks/mask_${base}.p" ] && continue     # done-marker: the mask itself
    ln -sfn "$(readlink -f "$cepi")" "$CORR/epi/${base}.nii.gz"
    echo "$CORR/epi/${base}.nii.gz" >> "$CORR/extract_todo.txt"
  done < <(runs)
  local n; n=$(wc -l < "$CORR/extract_todo.txt")
  echo "   boxes to extract: $n (~2.7 min each, P=$PREP_JOBS)"
  [ "$n" -eq 0 ] && { echo "   stage 2 complete (nothing to do)."; return 0; }
  # stageB_preprocess.py has no skip-if-exists; the filter above provides it.
  # 8 EPIs per interpreter start to amortize pixi/TF startup.
  # extraction is ANTs/CPU work — hide the GPUs so TF doesn't grab one
  xargs -a "$CORR/extract_todo.txt" -n 8 -P "$PREP_JOBS" \
    env CUDA_VISIBLE_DEVICES= pixi run -e deepmreye python scripts/stageB_preprocess.py "$CORR/masks"
  local nmasks; nmasks=$(ls "$CORR/masks"/mask_*.p 2>/dev/null | wc -l)
  echo "   stage 2 done: $nmasks corrected masks present (registration QC: $CORR/masks/report_*.html)"
}

# ---------------------------------------------------------------- stage 3 ----
# Freeze the cohort (identical split to stageB_pa — never regenerate it here:
# run_table.csv may have drifted since 2026-07-02) and wire up the filename
# that stageB_validate_mm.py hardcodes. Labels are REUSED as-is from
# data/generated/labels_all/<MOVIE>_<subj>.npy (EyeLink ground truth is
# unaffected by EPI distortion correction).
stage3() {
  echo "-- stage 3: freeze cohort + check labels --"
  [ -f "$CORR/cohort.csv" ] || cp "$COHORT_SRC" "$CORR/cohort.csv"
  ln -sfn cohort.csv "$CORR/cohort_mm.csv"   # stageB_validate_mm.py reads <dir>/cohort_mm.csv
  local nlab
  nlab=$(awk -F, 'NR>1 && $4!="salvage_noeyelink" {print "data/generated/labels_all/" $2 "_" $1 ".npy"}' \
           "$CORR/cohort.csv" | sort -u | xargs -r ls -- 2>/dev/null | wc -l)
  echo "   cohort frozen: $(( $(wc -l < "$CORR/cohort.csv") - 1 )) rows | labels present: $nlab (runs with missing labels are skipped by the trainer)"
}

# ---------------------------------------------------------------- stage 4 ----
# Fine-tune the PA-only model on CORRECTED boxes, exactly the stageB_pa recipe:
# same trainer (stageB_production_mm.py), same init (datasets_1to6.h5,
# by_name/skip_mismatch), same epochs (10), same 0.85 train split, same QC
# gate, leave-subject-out via the frozen cohort. ONLY deviation: MASK_DIRS is
# pointed at $CORR/masks ALONE — stageB_production_mm.py hardcodes the
# uncorrected stageB_all/prod/qc/smoke dirs (same mask basenames!), and any
# fallback would silently leak uncorrected boxes into the "corrected" model.
# Runs whose topup/extraction failed simply drop out ("no mask ... skip").
stage4() {
  echo "-- stage 4: fine-tune PA-only model on corrected boxes (epochs=$HCPET_MM_EPOCHS) --"
  if [ -f "$CORR/TRAIN.done" ] && [ -f "$CORR/model_inference.weights.h5" ]; then
    echo "   TRAIN.done present — skipping (rm $CORR/TRAIN.done to force retrain)"; return 0
  fi
  cat > "$CORR/_train_corr.py" <<'PY'
import os, sys
sys.path.insert(0, "scripts")
from pathlib import Path
import stageB_production_mm as m
m.MASK_DIRS = [Path(os.environ["HCPET_MM_DIR"]) / "masks"]   # corrected boxes ONLY
raise SystemExit(m.main())
PY
  # This node's GPUs are shared with other lab jobs, so never hardcode one:
  # take the emptiest at launch, and wait for capacity rather than OOM-ing
  # (the 2026-08-20 run died here when two jobs landed on the pinned GPU 0).
  local gpu free waited=0
  while :; do
    gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
            sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")
    [ "${free:-0}" -ge "$GPU_MIN_FREE_MB" ] && break
    if [ "$waited" -ge "$GPU_WAIT_MIN" ]; then
      echo "   WARNING: best GPU $gpu has only ${free} MiB free after ${waited} min — attempting anyway"
      break
    fi
    echo "   waiting for GPU capacity: best is GPU $gpu with ${free} MiB free (need $GPU_MIN_FREE_MB); ${waited}/${GPU_WAIT_MIN} min"
    sleep 180
    waited=$((waited + 3))
  done
  echo "   training on GPU $gpu (${free} MiB free)"
  HCPET_MM_DIR="$CORR" HCPET_MM_COHORT="$CORR/cohort.csv" \
    CUDA_VISIBLE_DEVICES="$gpu" \
    pixi run -e deepmreye python "$CORR/_train_corr.py"
  local rc=$?
  [ "$rc" -eq 0 ] || { echo "   stage 4 FAILED (rc=$rc)"; return 1; }
  touch "$CORR/TRAIN.done"
  echo "   stage 4 done: $CORR/model_inference.weights.h5 + $CORR/pred/"
}

# ---------------------------------------------------------------- stage 5 ----
# Validate corrected-on-corrected, then score the UNCORRECTED stageB_pa
# predictions once with the SAME scorer, then print the decisive comparison.
# (Ignore the scorer's "was 0.289/0.016" PRIOR lines — that's its hardwired
# 24-run MOVIE2 context, not our baseline.)
stage5() {
  echo "-- stage 5: validate + compare vs uncorrected baseline --"
  HCPET_MM_DIR="$CORR" HCPET_MM_OUT=results/dashboard/dash_pa_corr.html \
    uv run python scripts/stageB_validate_mm.py || return 1
  if [ ! -f "$PA/validation_mm.csv" ]; then
    [ -e "$PA/cohort_mm.csv" ] || ln -s cohort.csv "$PA/cohort_mm.csv"
    HCPET_MM_DIR="$PA" HCPET_MM_OUT=results/dashboard/dash_pa_uncorr_baseline.html \
      uv run python scripts/stageB_validate_mm.py || return 1
  fi
  cat > "$CORR/_compare.py" <<'PY'
import numpy as np, polars as pl

def stats(path, tag):
    df = pl.read_csv(path)
    out = {}
    print(f"[{tag}]  ({path})")
    for role, key in (("heldout_good", "r_aplus"), ("heldout_good", "r_cbar"),
                      ("salvage_noeyelink", "r_cbar")):
        if key not in df.columns:
            continue
        v = df.filter(pl.col("role") == role)[key].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
        v = v[np.isfinite(v)]
        if v.size:
            out[(role, key)] = (float(np.median(v)), float(np.mean(v)), int(v.size))
            print(f"   {role:18s} {key:8s}  median={np.median(v):+.3f}  mean={np.mean(v):+.3f}  n={v.size}")
    return out

u = stats("data/generated/stageB_pa/validation_mm.csv", "PA UNCORRECTED (baseline, ~0.245)")
c = stats("data/generated/stageB_pa_corr/validation_mm.csv", "PA TOPUP-CORRECTED (corrected-on-corrected)")
k = ("heldout_good", "r_aplus")
if k in u and k in c:
    d = c[k][0] - u[k][0]
    print("\nDECISIVE (held-out GOOD, pred vs own EyeLink A+, leave-subject-out):")
    print(f"   median r  {u[k][0]:+.3f} (uncorrected)  ->  {c[k][0]:+.3f} (corrected)   delta {d:+.3f}")
    print(f"   mean   r  {u[k][1]:+.3f}                ->  {c[k][1]:+.3f}")
    print("   AP reference: held-out r ~ 0.81")
    print("VERDICT:", "TOPUP RESCUES PA -> adopt distortion correction in the PA pipeline"
          if d > 0.15 else
          "corrected-on-corrected does NOT rescue PA -> deficit is not (only) geometric distortion")
else:
    print("\n(no held-out r_aplus in one of the CSVs — check masks/labels for heldout_good runs)")
PY
  uv run python "$CORR/_compare.py"
  echo "   dashboards: results/dashboard/dash_pa_corr.html + dash_pa_uncorr_baseline.html"
}

# ----------------------------------------------------------------- clean -----
# Optional, NOT part of the default stages: reclaim the ~4.8 GB/run corrected
# EPIs once their masks are extracted. topup_fieldcoef.nii.gz is kept, so a
# corrected EPI can be regenerated with applytopup alone (~10 min, no topup).
# Stage 1 treats mask-exists as done, so cleaning does not retrigger topup.
stage_clean() {
  echo "-- clean: deleting corrected EPIs whose masks exist --"
  local s m n=0
  while read -r s m; do
    if [ -f "$TOPUP/${s}_${m}/movie_corrected.nii.gz" ] && \
       [ -f "$CORR/masks/mask_${s}_7T_tfMRI_${m}_PA.p" ]; then
      rm -f "$TOPUP/${s}_${m}/movie_corrected.nii.gz" "$TOPUP/${s}_${m}/se_merged.nii.gz"
      n=$((n + 1))
    fi
  done < <(runs)
  echo "   removed corrected EPIs for $n runs (topup_fieldcoef kept for cheap regeneration)"
}

# ------------------------------------------------------------------ driver ---
if [ $# -eq 0 ]; then set -- 1 2 3 4 5; fi
for st in "$@"; do
  case "$st" in
    1) stage1 ;;
    2) stage2 ;;
    3) stage3 ;;
    4) stage4 ;;
    5) stage5 ;;
    clean) stage_clean ;;
    *) echo "unknown stage '$st' (use 1 2 3 4 5 or clean)"; exit 2 ;;
  esac
  rc=$?
  [ "$rc" -eq 0 ] || { echo "== stage $st FAILED (rc=$rc) — stopping =="; exit "$rc"; }
done
echo "== stageB_pa_corrected finished $(date) =="
