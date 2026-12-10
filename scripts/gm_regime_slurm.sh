#!/usr/bin/env bash
# One regime-plan worker on a cluster GPU (docs/superpowers/plans/2026-12-10-per-encoding-training-regime.md).
# The PI approved scaling out with Slurm on 2026-12-10. Each job claims units from the
# shared queue until --until, or leaves after 20 idle minutes so the GPU goes back to others.
#   sbatch scripts/gm_regime_slurm.sh 2026-12-15T09:00   (gm_regime.py slurm-keeper submits these)
# A job takes new units for 8 hours (then finishes its unit; the 12 h limit leaves room), so short
# jobs backfill into the queue; a unit cut off anyway resumes elsewhere from its rolling state.
#SBATCH -J hcpet-regime
#SBATCH -p defq-gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking/logs/slurm/regime_%j.out
set -uo pipefail
UNTIL=${1:?until, e.g. 2026-12-15T09:00}
STOP=$(date -d "+8 hours" +%FT%H:%M)
[[ $STOP < $UNTIL ]] && UNTIL=$STOP
P=/net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking
cd "$P" || exit 1
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
# the trainer's RAM loader writes nothing to scratch, but keep any scratch use node-local
export HCPET_GM_SCRATCH="${TMPDIR:-/tmp}/hcpet_gm_${SLURM_JOB_ID:-x}"
echo "== $(date) $(hostname) job ${SLURM_JOB_ID:-?} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader
exec uv run --no-sync python scripts/gm_regime.py worker --name "slurm-${SLURM_JOB_ID:-x}" \
  --slurm --until "$UNTIL"
