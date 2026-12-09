#!/usr/bin/env bash
# One run -> realigned + distortion-corrected 4D in its session's undistorted SE space, with ONE
# interpolation per volume (HCP OneStepResampling, kept in native space; the per-volume
# applywarp loop is done in memory by resample_series.py, validated against applywarp):
#   vol_t --mcflirt MAT_t--> SBRef --flirt 6 dof--> first SE volume of the same phase encoding
#   (same distortion) --topup rbm_k + warp_k--> undistorted SE space; then x Jacobian_k.
#   Usage: resample_run.sh BOLD SBREF ENC TOPUPDIR MOCODIR KEEPDIR OUT4D [INTERP]
# MOCODIR holds mcf.mat/ from moco_run.sh. KEEPDIR gets sbref2se.mat, sbref2warp.mat, warp,
# jacobian, sbref_rigid (SBRef rigidly in SE space, still distorted), sbref_dc (corrected), mean.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/fsl_env.sh"
BOLD=$1 SBREF=$2 ENC=$3 TOP=$4 MOCO=$5 KEEP=$6 OUT4D=$7 INTERP=${8:-spline}
[ "$INTERP" = spline ] || { echo "resample_series.py implements spline only"; exit 2; }
case "$ENC" in AP) k=$(cat "$TOP/ap_index") ;; PA) k=$(cat "$TOP/pa_index") ;; *) exit 2 ;; esac
SE=$TOP/se_${ENC}_first.nii.gz
W=$(dirname "$OUT4D")/rs
mkdir -p "$KEEP" "$W"
# The resample rule deletes mcf.mat/ once this script succeeds; if Snakemake then still counts
# the job as incomplete (an interrupted run), the rerun takes the matrices from the kept tarball.
if ! ls "$MOCO"/mcf.mat/MAT_* >/dev/null 2>&1 && [ -f "$KEEP/mcf_mats.tar.gz" ]; then
  tar -xzf "$KEEP/mcf_mats.tar.gz" -C "$MOCO"
fi
t0=$(date +%s)
flirt -dof 6 -interp spline -in "$SBREF" -ref "$SE" -omat "$KEEP/sbref2se.mat" -out "$KEEP/sbref_rigid"
convert_xfm -omat "$KEEP/sbref2warp.mat" -concat "$TOP/rbm_$k.mat" "$KEEP/sbref2se.mat"
convertwarp --relout --rel -r "$SE" --premat="$KEEP/sbref2warp.mat" --warp1="$TOP/warp_$k" --out="$KEEP/warp"
cp "$TOP/jac_$k.nii.gz" "$KEEP/jacobian.nii.gz"
applywarp --rel --interp=spline -i "$SBREF" -r "$SE" -w "$KEEP/warp" -o "$W/sbref_dc"
fslmaths "$W/sbref_dc" -mul "$KEEP/jacobian" "$KEEP/sbref_dc"
"$here/../../.venv/bin/python" "$here/resample_series.py" "$BOLD" "$SE" "$KEEP/warp.nii.gz" \
  "$MOCO/mcf.mat" "$KEEP/jacobian.nii.gz" "$OUT4D" "$KEEP/mean.nii.gz"
n=$(ls "$MOCO"/mcf.mat/MAT_* | wc -l)
rm -f "$W"/sbref_dc.nii.gz
rmdir "$W"
t1=$(date +%s)
printf '{"n_vols": %d, "resample_s": %d}\n' "$n" $((t1 - t0)) > "$KEEP/timing.json"
