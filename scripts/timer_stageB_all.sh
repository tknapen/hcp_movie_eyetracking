#!/usr/bin/env bash
# Delayed launcher for the full-725 deepMReye batch. Sleeps until a target epoch, then runs
# stageB_run_all.py (deepmreye env) once. Detached via setsid so it survives this shell/session.
# Usage:  setsid nohup bash scripts/timer_stageB_all.sh <TARGET_EPOCH> >> logs/timer_stageB_all.log 2>&1 &
set -u
TARGET="${1:?need target epoch as arg1}"
PROJ="/net/sys/pvsst000/data/FGB-CognitivePsychology-Knapen/tkn219/projects/hcp_movie_eyetracking"
export PATH="$HOME/.pixi/bin:$PATH"
cd "$PROJ" || exit 1

echo "[timer] armed at $(date) — will launch full-725 deepMReye at epoch $TARGET ($(date -d "@$TARGET"))"
while [ "$(date +%s)" -lt "$TARGET" ]; do
  sleep 300
done
echo "[timer] firing at $(date) — launching stageB_run_all.py"
mkdir -p logs
pixi run -e deepmreye python scripts/stageB_run_all.py >> "logs/stageB_all_$(date +%Y%m%d).log" 2>&1
echo "[timer] batch returned at $(date)"
