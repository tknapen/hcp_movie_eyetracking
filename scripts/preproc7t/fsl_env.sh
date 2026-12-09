# Source me: FSL 6.0.7 from the lab software tree.
# The share/fsl/bin wrappers (and scripts such as fslval) hard-code the install-time /tank
# prefix, which the cluster nodes do not mount; putting the real binaries first bypasses them.
export FSLDIR=${HCPET_FSLDIR:-/research/FGB-CognitivePsychology-Knapen/tkn219/software/fsl}
export FSLOUTPUTTYPE=NIFTI_GZ
# shellcheck disable=SC1091
source "$FSLDIR/etc/fslconf/fsl.sh" 2>/dev/null || true
export PATH="$FSLDIR/bin:$PATH"
dim() { fslhd "$1" | awk -v k="dim$2" '$1 == k {print $2}'; }  # fslval needs /tank
