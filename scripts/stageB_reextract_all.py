"""Re-extract eyeball boxes for the whole cohort with a registration that works (deepmreye env).

The production boxes in data/generated/stageB_all were all cut after deepMReye's default
linear ``Similarity`` registration, which clips the orbit in 68% of PA runs and 11% of AP
runs (see hcpet.regqa / docs/stageB_production.md §5c). A pilot showed
``transforms=['Affine','Affine','SyNAggro']`` — deepMReye's own documented remedy —
repairs every mis-placed box tested (edge_frac 0.194 -> 0.001, 7/7).

Writes to data/generated/stageB_all_syn/ and NEVER touches the production masks, so the
old and new arms can be compared before anything downstream is re-pointed. Resumable,
single-instance (flock), parallel across runs, with a progress manifest.

    pixi run -e deepmreye python scripts/stageB_reextract_all.py --dry-run
    pixi run -e deepmreye python scripts/stageB_reextract_all.py --jobs 12
    pixi run -e deepmreye python scripts/stageB_reextract_all.py --jobs 12 --encoding PA
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=6 pixi run -e deepmreye \
        python scripts/stageB_reextract_all.py --jobs 10 --out data/generated/stageB_all_v050

The deepMReye version that cut the boxes is written to <out>/deepmreye_version.txt. From
deepMReye 0.4 on, run_participant hard-wires Affine/Affine/SyNAggro and ignores ``transforms``.

Memory: under deepMReye 0.5.0 / antspyx 0.6.1 each worker peaks at ~56 GB on a 7T movie run
(30 workers exhausted a 754 GB node), so keep --jobs <= RAM / 60 GB and give each worker
more ITK threads instead (ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS; the script defaults it to 2).

~250 s/run measured; 725 runs at 12-way parallelism is roughly 4-5 h.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

OUT = Path("data/generated/stageB_all_syn")
TRANSFORMS = ["Affine", "Affine", "SyNAggro"]
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}


def tank_root() -> Path:
    tank = Path(os.environ.get("HCPET_TANK", "/tank"))
    if not tank.is_dir():
        tank = Path("/research/FGB-CognitivePsychology-Knapen")
    return tank / "shared/2021/visual/HCP_movie_unprocessed"


def enumerate_epis(encoding: str | None) -> list[Path]:
    root = tank_root()
    out = []
    for epi in sorted(root.glob("*/unprocessed/7T/tfMRI_MOVIE*/*_7T_tfMRI_MOVIE*.nii.gz")):
        if "SBRef" in epi.name:
            continue
        movie = next((p for p in epi.name.split("_") if p.startswith("MOVIE")), None)
        if movie is None:
            continue
        if encoding and ENC.get(movie) != encoding:
            continue
        out.append(epi)
    return out


def _extract(epi_str: str) -> tuple[str, str, float]:
    """One run, in a worker process. Templates are loaded per worker (see _init).

    deepMReye writes its ~88 MB pickle in place and non-atomically, so a job killed mid-dump
    leaves a truncated file that ``is_file()`` would forever treat as done. Each run is
    therefore done in its own scratch dir and published with ``os.replace`` (atomic on the
    same filesystem), mask LAST — the resume sentinel never exists half-written.
    """
    from deepmreye import preprocess

    epi = Path(epi_str)
    base = epi.name.split(".nii")[0]
    t0 = time.time()
    if (OUT / f"mask_{base}.p").is_file():
        return base, "skip", 0.0
    work = OUT / ".work" / base
    try:
        work.mkdir(parents=True, exist_ok=True)
        link = work / epi.name
        if not link.exists():
            link.symlink_to(epi.resolve())
        preprocess.run_participant(str(link), *_MASKS_CACHE, transforms=TRANSFORMS)
        made = work / f"mask_{base}.p"
        if not made.is_file():
            return base, "no_pickle", time.time() - t0
        report = work / f"report_{base}.html"
        if report.is_file():
            report.replace(OUT / f"report_{base}.html")
        made.replace(OUT / f"mask_{base}.p")  # published last
        status = "ok"
    except Exception as exc:
        status = f"error:{type(exc).__name__}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return base, status, time.time() - t0


_MASKS_CACHE: tuple = ()


def _init() -> None:
    """Load the deepMReye templates once per worker and pin ITK threads."""
    global _MASKS_CACHE
    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "2")
    from deepmreye import preprocess

    (eyemask_small, eyemask_big, dme_template, _m, x_edges, y_edges, z_edges) = (
        preprocess.get_masks()
    )
    _MASKS_CACHE = (dme_template, eyemask_big, eyemask_small, x_edges, y_edges, z_edges)


def main(argv: list[str]) -> int:
    global OUT
    dry = "--dry-run" in argv
    if "--out" in argv:
        OUT = Path(argv[argv.index("--out") + 1])  # workers fork after this, so they see it
    jobs = int(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else 8
    encoding = argv[argv.index("--encoding") + 1] if "--encoding" in argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    from importlib.metadata import version

    (OUT / "deepmreye_version.txt").write_text(f"deepmreye {version('deepmreye')}\n")

    epis = enumerate_epis(encoding)
    todo = [e for e in epis if not (OUT / f"mask_{e.name.split('.nii')[0]}.p").is_file()]
    print(
        f"EPIs: {len(epis)} ({encoding or 'AP+PA'}) | already re-extracted: "
        f"{len(epis) - len(todo)} | to do: {len(todo)}",
        flush=True,
    )
    if dry:
        print(f"  ~{len(todo) * 250 / 3600 / max(jobs, 1):.1f} h at 250 s/run with {jobs} jobs")
        return 0
    if not todo:
        return 0

    lock = OUT / ".reextract.lock"
    lf = lock.open("w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another re-extraction is already running (lock held); exiting.", flush=True)
        return 0

    man = OUT / "progress.csv"
    if not man.exists():
        man.write_text("base,status,seconds\n")
    t_start = time.time()
    done = 0
    with Pool(processes=jobs, initializer=_init) as pool:
        for base, status, dt in pool.imap_unordered(_extract, [str(e) for e in todo]):
            done += 1
            with man.open("a") as fh:
                fh.write(f"{base},{status},{dt:.0f}\n")
            eta = (time.time() - t_start) / done * (len(todo) - done) / 3600
            print(
                f"[{done}/{len(todo)}] {base} -> {status} ({dt:.0f}s)  ETA {eta:.1f}h", flush=True
            )
    print(f"done. total {(time.time() - t_start) / 3600:.1f}h -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
