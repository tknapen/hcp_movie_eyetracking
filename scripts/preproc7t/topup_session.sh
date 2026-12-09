#!/usr/bin/env bash
# topup for one session's spin-echo fieldmap pair (HCP TopupPreprocessingAll, native space).
#   Usage: topup_session.sh SE_AP SE_PA OUTDIR TOTAL_READOUT_TIME TOPUP_CONFIG
# Merged volume order: all AP volumes, then all PA volumes (AP = "0 -1 0", PA = "0 1 0").
# An odd slice count is padded with one copy of the top (superior) slice, because the 7T
# schedule subsamples by 2; every per-volume output is cropped back to the input grid.
# OUTDIR gets:
#   se_AP_first / se_PA_first   first distorted SE volume per direction (the flirt targets)
#   ap_index / pa_index         their two-digit indices in topup's per-volume outputs
#   warp_NN, jac_NN, rbm_NN.mat topup --dfout / --jacout / --rbmout, per SE volume
#   se_undistorted_mean, se_AP_dc / se_PA_dc (first volume per direction, corrected), field_hz, coef_*, acqparams.txt, topup.log, topup_params.log, DONE
set -euo pipefail
source "$(dirname "$0")/fsl_env.sh"
AP=$1 PA=$2 OUT=$3 TRT=$4 CNF=$5
W=$OUT/work
mkdir -p "$W"
nap=$(dim "$AP" 4); npa=$(dim "$PA" 4); nz=$(dim "$AP" 3)
[ "$(dim "$PA" 3)" = "$nz" ] || { echo "SE AP/PA slice counts differ"; exit 1; }
fslmerge -t "$W/both" "$AP" "$PA"
: > "$OUT/acqparams.txt"
for _ in $(seq "$nap"); do echo "0 -1 0 $TRT" >> "$OUT/acqparams.txt"; done
for _ in $(seq "$npa"); do echo "0 1 0 $TRT" >> "$OUT/acqparams.txt"; done
fslroi "$AP" "$OUT/se_AP_first" 0 1
fslroi "$PA" "$OUT/se_PA_first" 0 1
printf '%02d\n' 1 > "$OUT/ap_index"
printf '%02d\n' $((nap + 1)) > "$OUT/pa_index"
in=$W/both
if (( nz % 2 )); then
  fslroi "$W/both" "$W/top" 0 -1 0 -1 $((nz - 1)) 1
  fslmerge -z "$W/both_pad" "$W/both" "$W/top"
  in=$W/both_pad
fi
topup --imain="$in" --datain="$OUT/acqparams.txt" --config="$CNF" --out="$W/coef" \
  --iout="$W/iout" --fout="$W/field" --dfout="$W/warp" --rbmout="$W/rbm" --jacout="$W/jac" \
  -v > "$OUT/topup.log" 2>&1
crop() { fslroi "$1" "$2" 0 -1 0 -1 0 "$nz"; }
for i in $(seq -f '%02g' 1 $((nap + npa))); do
  crop "$W/warp_$i" "$OUT/warp_$i"
  crop "$W/jac_$i" "$OUT/jac_$i"
  cp "$W/rbm_$i.mat" "$OUT/rbm_$i.mat"
done
crop "$W/field" "$OUT/field_hz"
crop "$W/iout" "$W/iout_crop"
fslmaths "$W/iout_crop" -Tmean "$OUT/se_undistorted_mean"
fslroi "$W/iout_crop" "$OUT/se_AP_dc" 0 1        # topup's own check: these two should agree
fslroi "$W/iout_crop" "$OUT/se_PA_dc" "$nap" 1
cp "$W/coef_fieldcoef.nii.gz" "$W/coef_movpar.txt" "$OUT/"  # on the padded grid
for f in "$W"/*.topup_log; do mv "$f" "$OUT/topup_params.log"; done  # topup's own record
rm -f "$W"/*.nii.gz "$W"/*.mat "$W"/*.txt
rmdir "$W"
touch "$OUT/DONE"
