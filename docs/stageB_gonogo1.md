# Stage B GO/NO-GO #1 — eyeball FOV & deepMReye registration QC

**Date:** 2026-06-29 · **Env:** pixi `deepmreye` (TF 2.15 conda-forge, 2× Tesla T4 visible) ·
**Outputs:** `results/figures/stageB_qc/` (everything in one folder) · driver scripts in `scripts/`.

The novel risk (PLAN R1): does the deepMReye eye template land on real eyeball voxels at HCP
7T? This is the gate that decides whether Stage B is viable. Two checks:

## 1. Cheap screen — SBRef orbit FOV (`scripts/stageB_qc.py`, analysis env)

`results/figures/stageB_qc/sbref_eyeballs.png`. The orbits sit in the **lowest (most
inferior) z-slices**, anterior, *below* the much brighter mid-brain — so they are located
as the brightest voxel in the lowest ~22 % of z and the anterior ~40 % of y, and the low-z
axial slices are montaged cropped to the anterior half (zoomed on the orbits), across runs
spanning subjects × movies × AP/PA. (An earlier version searched the whole anterior-inferior
octant and mis-marked frontal brain — corrected after PI feedback; the eyeballs are
genuinely in the lowest slices, e.g. 100610 left orbit ≈ RAS (−39, +113, −21).)

## 2. Authoritative — deepMReye registration (`scripts/stageB_preprocess.py`, deepmreye env)

`get_masks()` + `run_participant()` per EPI → `mask_<base>.p` (the `(X,Y,Z,t)` eyeball box in
template space) + `report_<base>.html` (the eye-on-eyeball registration QC). The HTML reports
are the trusted QC (the PI confirmed the first two look very good). Render the extracted box
(`scripts/stageB_render_eyeballs.py`): temporal **mean** shows two eyeballs, temporal **std**
lights up the eyeball edges with real eye *motion* — a good registration shows two clean,
centred orbits.

### Real API / env corrections (vs the plan's research of newer deepMReye)

- GPU TensorFlow must come from **conda-forge** (`tensorflow = "2.15.*"` as a conda dep, with
  `system-requirements.cuda=12`); pip `tensorflow[and-cuda]==2.15.0` is unresolvable
  (`tensorrt-libs`), even with NVIDIA's index. `build_cuda=True`, both T4s visible.
- `run_participant` (deepmreye 0.3) has **no `save_path`** — it writes next to its input. The
  HCP EPIs are on read-only `/tank`, so we **symlink** the EPI into the writable output dir
  and run there.
- The two envs cannot co-exist (TF needs numpy<2; analysis env numpy≥2.1), so the Stage-B
  step is a standalone script (imports `deepmreye`, not `hcpet`) — a file handoff.

## Runs QC'd

A ~12-EPI sweep (subjects × all 4 movies × AP/PA) is being processed; `mask_*.p` written
without error = registration completed (a necessary, automatable condition; eye-on-eyeball is
then the PI's visual call on the HTMLs). First two: 100610 MOVIE1_AP and 102816 MOVIE2_PA,
both completed, both HTMLs good. Note AP/PA is confounded with movie number (MOVIE1/4 = AP,
MOVIE2/3 = PA), so the sweep spans all four movies to cover both encodings.

### Sweep result (12 EPIs, subjects × all 4 movies × AP/PA)

**12/12 registrations completed** (a `mask_*.p` written without ANTs error — the reliable,
automatable metric). Visual review of the temporal-std MIP
(`results/figures/stageB_qc/eyeball_overview.png`) + the per-run HTMLs:

| outcome | n / 12 | runs |
|---|---|---|
| clean two-eyeball | ~7 | 100610 M1, 102816 M4, 105923 M1, 105923 M4, 111312 M2, 115017 M1, 131217 M4 |
| partial / mis-registered | ~4 | 102816 M2 (one eye), 100610 M3 (asymmetric), 102311 M1 (on brain), 104416 M2 (clipped at box edge) |
| failed (empty box) | 1 | 114823 M3 (temporal-std ≈ 0) |

**Quantification caveat (important):** the per-run "eye-motion energy" (p99 temporal std) is
**confounded** — it mixes registration quality with how much the subject actually moved their
eyes, so it is *not* a clean quality score (104416 M2 has the highest energy yet its orbits are
clipped at the box edge; 102816 M2 has low energy but a real single eyeball). The visual MIP /
HTML is the verdict; the number is only a coarse "is there any eyeball signal" flag (a 0.00 like
114823 M3 does reliably indicate a failed/empty box).

## Verdict

**GO.** deepMReye recovers clean eyeballs at HCP 7T on the **majority at default settings**
(~7/12 textbook), well clear of the descope threshold once the recoverable partials are counted.
The ~5/12 partial/failed runs are the PLAN's "ANTs at 7T oblique is the fragile step" and are the
target of the next step: implement the **SBRef-as-moving-image fallback**
(`run_participant(transforms=...)`, precompute the transform on the cleaner `_SBRef`) and re-run
the partial/failed EPIs, then re-QC. Coverage at default is already a GO; the fallback raises it.
