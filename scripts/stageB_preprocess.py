"""deepMReye eyeball extraction + registration QC — RUN IN THE deepmreye ENV.

    pixi run -e deepmreye python scripts/stageB_preprocess.py <out_dir> <epi.nii.gz> ...

Standalone on purpose: it imports ``deepmreye`` directly, **not** ``hcpet`` — the deepmreye
env (numpy<2, TF 2.15) can't co-exist with the analysis env (numpy>=2.1), so Stage A<->B is
a file handoff (docs/stageB_plan.md). Writes, per EPI, ``mask_<base>.p`` (pickled eyeball
voxels) and ``report_<base>.html`` (the eye-on-eyeball registration QC = GO/NO-GO #1). The
library wrapper ``hcpet.deepmreye.preprocess_run`` documents the same call.
"""

import sys
import time
from pathlib import Path

from deepmreye import preprocess


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (eyemask_small, eyemask_big, dme_template, _mask, x_edges, y_edges, z_edges) = (
        preprocess.get_masks()
    )
    for epi in argv[2:]:
        t0 = time.time()
        # run_participant writes mask_*.p / report_*.html next to its input; the HCP EPIs
        # are on read-only /tank, so stage a symlink in the writable out dir and run there.
        link = out / Path(epi).name
        if not link.exists():
            link.symlink_to(Path(epi).resolve())
        print(f"preprocessing {epi} ...", flush=True)
        preprocess.run_participant(
            str(link),
            dme_template,
            eyemask_big,
            eyemask_small,
            x_edges,
            y_edges,
            z_edges,
        )
        base = Path(epi).name.split(".nii")[0]
        p = out / f"mask_{base}.p"
        print(
            f"  -> {p}  ({'OK' if p.is_file() else 'NO PICKLE'})  {time.time() - t0:.0f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
