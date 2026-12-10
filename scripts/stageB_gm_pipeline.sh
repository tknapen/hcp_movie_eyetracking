#!/usr/bin/env bash
# =============================================================================
# scripts/stageB_gm_pipeline.sh — group-median deepMReye CV (docs/stageB_groupmedian.md,
# docs/superpowers/plans/2026-12-05-gm-phase2-cv-design.md)
#
#   bash scripts/stageB_gm_pipeline.sh build                    folds, medians, labels, lists (CPU)
#   bash scripts/stageB_gm_pipeline.sh train ARM SEED FOLD [STEPS] [TAG]
#        ARM = A | B | pretrained   FOLD = 0..4 | all | cv (= 0 1 2 3 4)
#   bash scripts/stageB_gm_pipeline.sh score                    scores + dash_gm_cv.html
#   bash scripts/stageB_gm_pipeline.sh stage1                   smoke, pretrained x5, A x5, score
#   bash scripts/stageB_gm_pipeline.sh stage2a                  regime checks on fold 0's inner split
#   bash scripts/stageB_gm_pipeline.sh stage2b [SEED]           the 2a winner (R, lr 6e-5) on 5 folds, score
#   bash scripts/stageB_gm_pipeline.sh stage2b_mcsdc [SEED]     2b on the realigned + topup boxes (docs/preproc7t.md)
#   bash scripts/stageB_gm_pipeline.sh stage2c                  leave-one-movie-out fits on fold 0, score
#   bash scripts/stageB_gm_pipeline.sh stage2d                  per-encoding check on fold 0's inner split
#   bash scripts/stageB_gm_pipeline.sh stage2d_mcsdc            the same check on the realigned + topup boxes, plus AP only
#   (train ... [STEPS] [TAG] [TRAINER FLAGS...] passes extra flags to stageB_gm_train.py,
#    e.g. --inner --loader ram --flip-y --lr 6e-5 --epochs 5; flags need a TAG)
#
# Idempotent: a fold is retrained only when its fingerprint (labels, run lists, arm, steps,
# seed, weights) differs from the one in its TRAIN.done.
#
# GPU choice (the node is shared: other jobs may hold a GPU). The picker takes the GPU with
# the MOST free memory, requires HCPET_GPU_MIN_FREE_MB free and no foreign compute process
# on it, waits up to HCPET_GPU_WAIT_MIN minutes for that, and pins it by UUID. Force one with
# HCPET_GPU=<index or UUID>.
# Tunables: HCPET_GPU, HCPET_GPU_MIN_FREE_MB [10000], HCPET_GPU_WAIT_MIN [240].
# =============================================================================
set -uo pipefail

PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJ" || exit 1
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"

CV=data/generated/gm_cv  # stage2c points it at gm_cv_lomo/<MOVIE> (scripts/build_gm_lomo.py)
OUT=data/generated/stageB_gm
WEIGHTS=data/generated/deepmreye_weights/datasets_1to6.h5
GPU_MIN_FREE_MB=${HCPET_GPU_MIN_FREE_MB:-10000}
GPU_WAIT_MIN=${HCPET_GPU_WAIT_MIN:-240}

mkdir -p logs
LOG="logs/stageB_gm_${1:-none}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== stageB_gm_pipeline $* — $(date) on $(hostname) (log: $LOG) =="

# Print "<uuid> <free MiB> <n foreign compute procs>" for every GPU, most free first.
gpu_table() {
  local uuid free procs
  nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits |
    while IFS=', ' read -r uuid free; do
      procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid")
      echo "$uuid $free $procs"
    done | sort -k2 -nr
}

pick_gpu() {
  local waited=0 line uuid free procs
  if [ -n "${HCPET_GPU:-}" ]; then
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$HCPET_GPU") || return 1
    echo "   GPU forced by HCPET_GPU=$HCPET_GPU -> $uuid" >&2
    echo "$uuid"
    return 0
  fi
  while :; do
    nvidia-smi --query-gpu=index,name,uuid,memory.used,memory.free,utilization.gpu \
      --format=csv,noheader | sed 's/^/   gpu: /' >&2
    line=$(gpu_table | awk '$3 == 0' | head -1)
    read -r uuid free procs <<<"$line"
    if [ -n "${uuid:-}" ] && [ "${free:-0}" -ge "$GPU_MIN_FREE_MB" ]; then
      echo "   picked $uuid: ${free} MiB free, no other compute process" >&2
      echo "$uuid"
      return 0
    fi
    if [ "$waited" -ge "$GPU_WAIT_MIN" ]; then
      echo "   FATAL: no idle GPU with ${GPU_MIN_FREE_MB} MiB free after ${waited} min" >&2
      return 1
    fi
    echo "   waiting for an idle GPU (need ${GPU_MIN_FREE_MB} MiB free); ${waited}/${GPU_WAIT_MIN} min" >&2
    sleep 300
    waited=$((waited + 5))
  done
}

lists() {  # seed fold -> "train.csv test.csv"
  local seed=$1 fold=$2
  if [ "$fold" = all ]; then echo "$CV/train_runs/all_all.csv $CV/train_runs/all_all.csv"
  else echo "$CV/train_runs/seed$seed/fold${fold}_all.csv $CV/test_runs/seed$seed/fold$fold.csv"; fi
}

labels_dir() {  # seed fold
  if [ "$2" = all ]; then echo "$CV/labels/A/all"; else echo "$CV/labels/A/seed$1/fold$2"; fi
}

is_inner() {  # arm extra...: does this run train on the inner split?
  local arm=$1; shift
  case " $* " in *" --no-inner "*) return 1 ;; *" --inner "*) return 0 ;; esac
  [ "$arm" = R ]
}

fingerprint() {  # arm seed fold steps extra...
  local arm=$1 seed=$2 fold=$3 steps=$4 tr tst labels inner=""
  shift 4
  read -r tr tst <<<"$(lists "$seed" "$fold")"
  labels=$(cat "$(labels_dir "$seed" "$fold")"/*.npy 2>/dev/null | cksum | cut -d' ' -f1)
  if is_inner "$arm" "$@"; then
    local d="$CV/inner/seed$seed/fold$fold"
    inner=" inner_train=$(cksum < "$d/train.csv" | cut -d' ' -f1) inner_val=$(cksum < "$d/val.csv" | cut -d' ' -f1)"
    inner+=" inner_labels=$(cat "$d"/labels/*.npy 2>/dev/null | cksum | cut -d' ' -f1)"
    inner+=" trainer=$(cksum < scripts/stageB_gm_train.py | cut -d' ' -f1)"
  fi
  local a prev="" init=""
  for a in "$@"; do  # a fine-tune's starting checkpoint is an input too: hash its content
    [ "$prev" = --init-weights ] && init=" init=$(cksum < "$a" | cut -d' ' -f1)"
    prev=$a
  done
  inner+=$init
  printf 'trace=A epi=all arm=%s seed=%s fold=%s steps=%s labels=%s train=%s test=%s weights=%s extra=[%s]%s' \
    "$arm" "$seed" "$fold" "${steps:-default}" "$labels" \
    "$(cksum < "$tr" | cut -d' ' -f1)" "$(cksum < "$tst" | cut -d' ' -f1)" "$(basename "$WEIGHTS")" \
    "$*" "$inner"
}

out_dir() {  # arm seed fold tag
  local name
  if [ "$1" = pretrained ]; then name=pretrained; else name="A_all_$1"; fi
  echo "$OUT/$name${4:+_$4}/seed$2/fold$3"
}

train_one() {  # arm seed fold [steps] [tag] [trainer flags...]
  local arm=$1 seed=$2 fold=$3 steps=${4:-} tag=${5:-} dir fp gpu rc
  shift $(( $# < 5 ? $# : 5 ))
  dir=$(out_dir "$arm" "$seed" "$fold" "$tag")
  [ -f "$(lists "$seed" "$fold" | cut -d' ' -f2)" ] || { echo "FATAL: run 'build' first"; return 1; }
  fp=$(fingerprint "$arm" "$seed" "$fold" "$steps" "$@")
  if [ -f "$dir/TRAIN.done" ] && [ "$(cat "$dir/TRAIN.done")" = "$fp" ] \
     && [ -n "$(ls "$dir"/pred/pred_*.npy 2>/dev/null | head -1)" ]; then
    echo "-- $arm seed $seed fold $fold: already done on these inputs — skipping"
    return 0
  fi
  gpu=$(pick_gpu) || return 1
  # An empty value would set CUDA_VISIBLE_DEVICES="" and silently train on CPU for days.
  [[ "$gpu" =~ ^GPU- ]] || { echo "FATAL: no usable GPU ('$gpu')"; return 1; }
  echo "-- $arm${tag:+ [$tag]} seed $seed fold $fold on $gpu (steps=${steps:-arm default}${*:+ $*}) — $(date) --"
  # Re-enter the project by its absolute path: pixi needs getcwd(), which failed with ENOENT
  # after 4 h of training on 2026-12-10 (03:13, fold 4 of stage2b_mcsdc), most likely because
  # the NFS mount under the old working directory had been replaced.
  cd "$PROJ" || return 1
  # Grow GPU memory on demand instead of TF grabbing the whole card: the node is shared.
  TF_FORCE_GPU_ALLOW_GROWTH=true CUDA_VISIBLE_DEVICES="$gpu" pixi run -e deepmreye python scripts/stageB_gm_train.py \
    --arm "$arm" --seed "$seed" --fold "$fold" --cv-dir "$CV" ${steps:+--steps "$steps"} ${tag:+--tag "$tag"} "$@"
  rc=$?
  [ "$rc" -eq 0 ] || { echo "   $arm${tag:+ [$tag]} seed $seed fold $fold FAILED (rc=$rc)"; return 1; }
  printf '%s' "$fp" > "$dir/TRAIN.done"
  echo "-- $arm${tag:+ [$tag]} seed $seed fold $fold done — $(date) --"
}

case "${1:-}" in
  build) uv run python scripts/build_gm_cv.py ;;
  train)
    arm=${2:?arm}; seed=${3:?seed}; fold=${4:?fold}; steps=${5:-}; tag=${6:-}
    shift $(( $# < 6 ? $# : 6 ))
    if [ "$fold" = cv ]; then folds="0 1 2 3 4"; else folds=$fold; fi
    for f in $folds; do train_one "$arm" "$seed" "$f" "$steps" "$tag" "$@" || exit 1; done ;;
  score) uv run python scripts/score_gm_cv.py ;;
  stage1)
    train_one A 0 0 200 smoke || exit 1
    for f in 0 1 2 3 4; do train_one pretrained 0 "$f" || exit 1; done
    for f in 0 1 2 3 4; do train_one A 0 "$f" || exit 1; done
    uv run python scripts/score_gm_cv.py ;;
  stage2a)
    # docs/superpowers/plans/2026-12-06-gm-training-regime.md §5: fold 0, decided on its
    # INNER split only (the outer test runs are predicted but not looked at for the choice).
    A5="--inner --loader ram --epochs 5 --steps 1000"  # = arm A's 1 x 5000 at constant lr
    train_one R 0 0 "" "" || exit 1                                         # a2: the regime
    train_one A 0 0 "" inner_flip $A5 --flip-y || exit 1                    # a1: A + y flip
    train_one R 0 0 "" noflip --no-flip-y || exit 1                         # a4: regime, no flip
    train_one R 0 0 "" lr6e-5 --lr 6e-5 || exit 1                           # a3: higher lr
    train_one A 0 0 "" inner $A5 || exit 1                                  # a0: stage-1 A, inner
    uv run python scripts/summarize_gm_val.py --seed 0 --fold 0 ;;
  stage2b)
    # 2a winner (2026-12-07): R at lr 6e-5 (inner-val r 0.678 vs 0.662 at 2e-5; the flip is
    # neutral at this lr but kept). Fold 0 of seed 0 is stage 2a's a3 and is reused as is.
    seed=${2:-0}
    for f in 0 1 2 3 4; do train_one R "$seed" "$f" "" lr6e-5 --lr 6e-5 || exit 1; done
    uv run python scripts/score_gm_cv.py --trained A_all_R_lr6e-5 ;;
  stage2b_mcsdc)
    # docs/preproc7t.md (2026-12-08): stage 2b's recipe on the realigned + topup-corrected boxes
    # (stageB_all_mcsdc), same frozen folds (gm_cv_mcsdc, built by build_gm_cv.py --box-arm
    # mcsdc). Pretrained deepMReye is re-predicted on the same boxes so both baselines see them.
    seed=${2:-0}; CV=data/generated/gm_cv_mcsdc
    for f in 0 1 2 3 4; do train_one R "$seed" "$f" "" lr6e-5_mcsdc --lr 6e-5 || exit 1; done
    for f in 0 1 2 3 4; do train_one pretrained "$seed" "$f" "" mcsdc || exit 1; done
    uv run python scripts/score_gm_cv.py --cv-dir "$CV" --trained A_all_R_lr6e-5_mcsdc \
      --pretrained pretrained_mcsdc --html results/dashboard/dash_gm_cv_mcsdc.html ;;
  stage2c)
    # Leave one movie out on fold 0 (seed 0): train on three movies, predict the fourth for
    # the outer test subjects; compared with the in-movie fold-0 model (stage 2a's a3).
    uv run python scripts/build_gm_lomo.py --seed 0 --fold 0 || exit 1
    for mv in MOVIE1 MOVIE2 MOVIE3 MOVIE4; do
      ( CV="data/generated/gm_cv_lomo/$mv"; train_one R 0 0 "" "lr6e-5_lomo_$mv" --lr 6e-5 ) || exit 1
    done
    uv run python scripts/score_gm_lomo.py --ref A_all_R_lr6e-5 --seed 0 --fold 0 ;;
  stage2d)
    # Per-encoding check (PI round 9, 2026-12-07; decisions_to_review ★★23). Fold 0, inner
    # split, decided on the inner-validation PA subjects only (scripts/compare_gm_val.py):
    #   d1 PAonly  R at lr 6e-5 on PA runs only, checkpoint picked on PA
    #   d2 PAft    a3's fold-0 checkpoint + 6k steps on PA runs only (lr 2e-5), picked on PA
    #   d3 ALLft   the control for d2: the same 6k steps on all runs, picked on all
    INIT=data/generated/stageB_gm/A_all_R_lr6e-5/seed0/fold0/model_inference.weights.h5
    FT="--no-flip-y --init-weights $INIT --lr 2e-5 --epochs 3"
    train_one R 0 0 "" PAonly --lr 6e-5 --train-encoding PA --select PA || exit 1
    train_one R 0 0 "" PAft $FT --train-encoding PA --select PA || exit 1
    train_one R 0 0 "" ALLft $FT || exit 1
    uv run python scripts/summarize_gm_val.py --seed 0 --fold 0 || exit 1
    for enc in PA AP all; do
      uv run python scripts/compare_gm_val.py --ref A_all_R_lr6e-5 \
        --models A_all_R_PAonly A_all_R_PAft A_all_R_ALLft --encoding "$enc" || exit 1
    done
    # d2 must also beat its own control (same steps on all runs) on PA
    uv run python scripts/compare_gm_val.py --ref A_all_R_ALLft --models A_all_R_PAft \
      --encoding PA --out "$CV/scores/stage2d_seed0_fold0_PA_vs_ALLft.tsv" ;;
  stage2d_mcsdc)
    # Stage 2d repeated on the realigned + topup boxes (PI, 2026-12-09), against 2b_mcsdc's
    # fold-0 model and decided by the same pre-registered rule (compare_gm_val.py). Adds d4, an
    # AP-only model, so that both encodings get a model of their own:
    #   d1 PAonly  R at lr 6e-5 on PA runs only, checkpoint picked on PA
    #   d2 PAft    2b_mcsdc's fold-0 checkpoint + 6k steps on PA runs only (lr 2e-5), picked on PA
    #   d3 ALLft   the control for d2: the same 6k steps on all runs, picked on all
    #   d4 APonly  R at lr 6e-5 on AP runs only, checkpoint picked on AP
    # gm_cv_mcsdc's inner split differs from gm_cv's by one subject, so these models are
    # compared only with the mcsdc reference, never with the raw-box 2d models.
    CV=data/generated/gm_cv_mcsdc; REF=A_all_R_lr6e-5_mcsdc
    INIT=$OUT/$REF/seed0/fold0/model_inference.weights.h5
    [ -f "$INIT" ] || { echo "FATAL: run stage2b_mcsdc first ($INIT is missing)"; exit 1; }
    FT="--no-flip-y --init-weights $INIT --lr 2e-5 --epochs 3"
    train_one R 0 0 "" PAonly_mcsdc --lr 6e-5 --train-encoding PA --select PA || exit 1
    train_one R 0 0 "" PAft_mcsdc $FT --train-encoding PA --select PA || exit 1
    train_one R 0 0 "" ALLft_mcsdc $FT || exit 1
    train_one R 0 0 "" APonly_mcsdc --lr 6e-5 --train-encoding AP --select AP || exit 1
    CMP=(uv run python scripts/compare_gm_val.py --cv-dir "$CV")
    for enc in PA AP all; do
      "${CMP[@]}" --ref $REF --encoding "$enc" \
        --models A_all_R_PAonly_mcsdc A_all_R_PAft_mcsdc A_all_R_ALLft_mcsdc A_all_R_APonly_mcsdc \
        || exit 1
    done
    # d2 must also beat its own control (same steps on all runs) on PA
    "${CMP[@]}" --ref A_all_R_ALLft_mcsdc --models A_all_R_PAft_mcsdc \
      --encoding PA --out "$CV/scores/stage2d_seed0_fold0_PA_vs_ALLft.tsv" ;;
  *) sed -n '2,26p' "$0"; exit 2 ;;
esac
