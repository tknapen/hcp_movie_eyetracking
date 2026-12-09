#!/usr/bin/env bash
# Rigid realignment of every volume of one run to its SBRef (same gradient-echo contrast).
#   Usage: moco_run.sh BOLD SBREF MATDIR_PARENT KEEPDIR
# Writes MATDIR_PARENT/mcf.mat/MAT_NNNN (transient, for resample_run.sh) and KEEPDIR/motion.par.
# The realigned series mcflirt insists on writing is discarded: resample_run.sh resamples once.
set -euo pipefail
source "$(dirname "$0")/fsl_env.sh"
BOLD=$1 SBREF=$2 W=$3 KEEP=$4
mkdir -p "$W" "$KEEP"
# A killed earlier attempt can leave mcf.mat/ behind; mcflirt then writes to mcf.mat+/ instead.
rm -f "$W"/mcf.mat/MAT_* "$W"/mcf.mat+/MAT_* 2>/dev/null || true
rmdir "$W"/mcf.mat "$W"/mcf.mat+ 2>/dev/null || true
FSLOUTPUTTYPE=NIFTI mcflirt -in "$BOLD" -reffile "$SBREF" -mats -plots -out "$W/mcf"
rm -f "$W/mcf.nii"
cp "$W/mcf.par" "$KEEP/motion.par"
n=$(ls "$W"/mcf.mat/MAT_* | wc -l)
[ "$n" -eq "$(dim "$BOLD" 4)" ] || { echo "mcflirt wrote $n matrices"; exit 1; }
tar -C "$W" -czf "$KEEP/mcf_mats.tar.gz" mcf.mat
touch "$W/MOCO_DONE"
