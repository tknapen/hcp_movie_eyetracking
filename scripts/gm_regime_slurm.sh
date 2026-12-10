#!/usr/bin/env bash
# One regime-plan worker on a cluster GPU (docs/superpowers/plans/2026-12-10-per-encoding-training-regime.md).
# The PI approved scaling out with Slurm on 2026-12-10. Each array task claims units from the
# shared queue until --until, or leaves after 20 idle minutes so the GPU goes back to others.
#   sbatch --array=0-3 scripts/gm_regime_slurm.sh 2026-12-14T09:00
#SBATCH -J hcpet-regime
#SBATCH -p defq-gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 3-12:00:00
#SBATCH -o /net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking/logs/slurm/regime_%A_%a.out
set -uo pipefail
UNTIL=${1:?until, e.g. 2026-12-14T09:00}
P=/net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking
cd "$P" || exit 1
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
# the trainer's RAM loader writes nothing to scratch, but keep any scratch use node-local
export HCPET_GM_SCRATCH="${TMPDIR:-/tmp}/hcpet_gm_${SLURM_JOB_ID:-x}"
echo "== $(date) $(hostname) job ${SLURM_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID:-0} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
exec uv run --no-sync python scripts/gm_regime.py worker --name "slurm-${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}" \
  --slurm --until "$UNTIL"
