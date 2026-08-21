"""Pilot: does a richer ANTs transform fix the mis-placed eyeball boxes? (deepmreye env)

Every extraction so far used ``run_participant``'s default ``transforms=None``, i.e. a
linear **Similarity** registration for all three masks. deepMReye's own source comments
recommend ``transforms=['Affine', 'Affine', 'SyNAggro']`` when registration fails QC — we
never tried it. The spatial QA (``hcpet.regqa``) shows 68% of PA boxes clip the orbit at
the z_hi face, and clipped boxes are exactly the runs that fail to recover gaze.

Re-extracts the given runs into data/generated/regfix_pilot/<variant>/ WITHOUT touching the
production masks, so before/after placement can be scored with the analysis env:

    pixi run -e deepmreye python scripts/stageB_regfix_pilot.py affine_syn 406836 MOVIE2 ...
    uv run python -c "from hcpet import regqa; print(regqa.scan(regqa.find_masks('regfix_pilot/affine_syn')))"
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

VARIANTS = {
    # name            -> transforms argument passed to run_participant
    "similarity": None,  # the production default, re-run here as the control
    "affine": ["Affine", "Affine", "Affine"],
    "affine_syn": ["Affine", "Affine", "SyNAggro"],
}
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
OUT = Path("data/generated/regfix_pilot")


def tank_root() -> Path:
    tank = Path(os.environ.get("HCPET_TANK", "/tank"))
    if not tank.is_dir():
        tank = Path("/research/FGB-CognitivePsychology-Knapen")
    return tank / "shared/2021/visual/HCP_movie_unprocessed"


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print(__doc__)
        return 2
    variant = argv[1]
    if variant not in VARIANTS:
        print(f"unknown variant {variant!r}; choose from {list(VARIANTS)}")
        return 2
    pairs = [(argv[i], argv[i + 1]) for i in range(2, len(argv) - 1, 2)]
    root = tank_root()
    outdir = OUT / variant
    outdir.mkdir(parents=True, exist_ok=True)

    from deepmreye import preprocess

    (eyemask_small, eyemask_big, dme_template, _m, x_edges, y_edges, z_edges) = (
        preprocess.get_masks()
    )
    for subj, movie in pairs:
        direction = ENC[movie]
        base = f"{subj}_7T_tfMRI_{movie}_{direction}"
        if (outdir / f"mask_{base}.p").is_file():
            print(f"  {base}: already done; skip", flush=True)
            continue
        epi = root / subj / "unprocessed/7T" / f"tfMRI_{movie}_{direction}" / f"{base}.nii.gz"
        if not epi.is_file():
            print(f"  {base}: EPI not found ({epi}); skip", flush=True)
            continue
        link = outdir / f"{base}.nii.gz"
        if not link.exists():
            link.symlink_to(epi.resolve())
        t0 = time.time()
        print(f"  {base}: extracting with transforms={VARIANTS[variant]} ...", flush=True)
        try:
            preprocess.run_participant(
                str(link),
                dme_template,
                eyemask_big,
                eyemask_small,
                x_edges,
                y_edges,
                z_edges,
                transforms=VARIANTS[variant],
            )
            ok = (outdir / f"mask_{base}.p").is_file()
            print(f"    -> {'ok' if ok else 'NO PICKLE'} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as exc:
            print(f"    -> FAILED {type(exc).__name__}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
