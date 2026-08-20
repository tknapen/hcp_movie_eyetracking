#!/usr/bin/env bash
# Topup distortion-correct one PA movie run using its SpinEchoFieldMap AP/PA pair.
# Usage: bash scripts/topup_pa.sh <SUBJ> <MOVIE>   e.g. 380036 MOVIE2   (MOVIE2/MOVIE3 are PA)
set -euo pipefail
# /tank is the old lab-server mount; the VU cluster nodes carry the same storage at
# /research/FGB-CognitivePsychology-Knapen. HCPET_TANK overrides both.
TANK=${HCPET_TANK:-/tank}
[ -d "$TANK" ] || TANK=/research/FGB-CognitivePsychology-Knapen
export FSLDIR="$TANK/tkn219/software/fsl"
export FSLOUTPUTTYPE=NIFTI_GZ
source "$FSLDIR/etc/fslconf/fsl.sh" 2>/dev/null || true
# AFTER fslconf: the share/fsl/bin wrappers it prepends hardcode the install-time
# /tank prefix; putting the real ELF binaries first bypasses them.
export PATH="$FSLDIR/bin:$PATH"

SUBJ=$1; MOVIE=$2
ROOT="$TANK/shared/2021/visual/HCP_movie_unprocessed"
RUN="$ROOT/$SUBJ/unprocessed/7T/tfMRI_${MOVIE}_PA"
OUT="data/generated/topup_test/${SUBJ}_${MOVIE}"
mkdir -p "$OUT"

PA="$RUN/${SUBJ}_7T_SpinEchoFieldMap_PA.nii.gz"
AP="$RUN/${SUBJ}_7T_SpinEchoFieldMap_AP.nii.gz"
EPI="$RUN/${SUBJ}_7T_tfMRI_${MOVIE}_PA.nii.gz"
for f in "$PA" "$AP" "$EPI"; do [ -f "$f" ] || { echo "MISSING $f"; exit 1; }; done

echo "[$SUBJ $MOVIE] merging SE field maps (PA then AP) ..."
fslmerge -t "$OUT/se_merged" "$PA" "$AP"
npa=$(fslnvols "$PA"); nap=$(fslnvols "$AP")
TRT=0.0208   # HCP 7T fMRI total readout time (s); jac correction is consistent as long as data matches
: > "$OUT/acqparams.txt"
for i in $(seq 1 "$npa"); do echo "0 1 0 $TRT"  >> "$OUT/acqparams.txt"; done   # PA = +y
for i in $(seq 1 "$nap"); do echo "0 -1 0 $TRT" >> "$OUT/acqparams.txt"; done   # AP = -y

echo "[$SUBJ $MOVIE] topup (b02b0) ..."
topup --imain="$OUT/se_merged" --datain="$OUT/acqparams.txt" --config="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/b02b0_nosub.cnf" \
      --out="$OUT/topup" --fout="$OUT/field" --iout="$OUT/se_unwarped" -v

echo "[$SUBJ $MOVIE] applytopup to the PA movie EPI (inindex=1=PA, jac) ..."
applytopup --imain="$EPI" --inindex=1 --datain="$OUT/acqparams.txt" \
           --topup="$OUT/topup" --method=jac --out="$OUT/movie_corrected"
echo "[$SUBJ $MOVIE] DONE -> $OUT/movie_corrected.nii.gz"
