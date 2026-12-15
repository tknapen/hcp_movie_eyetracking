#!/bin/bash
# One regime training unit as a Snellius (SURF) GPU job: the unit's trainer args come from
# its json spec, exactly as a local worker would run it. The runner (claims, decisions) stays
# on the lab server; results are copied back there (docs/superpowers/plans/
# 2026-12-10-per-encoding-training-regime.md §4, "Snellius").
#
# On Snellius, from the project copy (/scratch-shared/tknapen/hcpet, mode 700: HCP data):
#   sbatch --job-name=<unit id> scripts/gm_regime_snellius.sh <unit id>
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=08:00:00
#SBATCH --output=logs/regime/snellius_%x_%j.log
set -euo pipefail
uid=$1
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HCPET_GM_SCRATCH="${TMPDIR:-/tmp}/hcpet_gm"  # node-local disk for the npz loader
export TF_FORCE_GPU_ALLOW_GROWTH=true
mapfile -t args < <(python3 -c 'import json, sys
print("\n".join(json.load(open(f"data/generated/gm_regime/units/{sys.argv[1]}.json"))["args"]))' "$uid")
echo "=== $(date '+%F %T') ${SLURM_JOB_ID:-} $(hostname) ${uid}"
exec "$HOME/.pixi/bin/pixi" run -e deepmreye python scripts/stageB_gm_train.py "${args[@]}"
