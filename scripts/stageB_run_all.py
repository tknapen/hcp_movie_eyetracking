"""Full-dataset deepMReye eyeball extraction — ALL 725 HCP movie EPIs (deepmreye env).

Resumable + idempotent + single-instance (flock). Enumerates every movie volume EPI under the
raw root, skips any run whose mask already exists (in stageB_all/ or reuses one already computed
in stageB_qc/smoke/prod by symlink), and preprocesses the rest into data/generated/stageB_all/.
Safe to re-run — it only does the outstanding work. Writes a progress.csv manifest.

    pixi run -e deepmreye python scripts/stageB_run_all.py           # do the work
    uv run python scripts/stageB_run_all.py --dry-run               # just report todo/done counts

Launched (delayed) by scripts/timer_stageB_all.sh. ~2.7 min/run * outstanding runs.
"""

import fcntl
import glob
import sys
import time
from pathlib import Path

ROOT = Path("/tank/shared/2021/visual/HCP_movie_unprocessed")
OUT = Path("data/generated/stageB_all")
REUSE = [
    Path("data/generated/stageB_qc"),
    Path("data/generated/stageB_smoke"),
    Path("data/generated/stageB_prod"),
]


def enumerate_epis() -> list[str]:
    pat = str(ROOT / "*/unprocessed/7T/tfMRI_MOVIE*/*_7T_tfMRI_MOVIE*.nii.gz")
    return sorted(e for e in glob.glob(pat) if "SBRef" not in e)  # noqa: PTH207


def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    OUT.mkdir(parents=True, exist_ok=True)
    if "--epi-list" in argv:  # restrict to a caller-supplied list (e.g. the GOOD pool)
        epis = [
            ln.strip()
            for ln in Path(argv[argv.index("--epi-list") + 1]).read_text().splitlines()
            if ln.strip()
        ]
    else:
        epis = enumerate_epis()
    done, reuse, todo = [], [], []
    for epi in epis:
        base = Path(epi).name.split(".nii")[0]
        if (OUT / f"mask_{base}.p").exists():
            done.append(epi)
        elif (
            src := next((d for d in REUSE if (d / f"mask_{base}.p").is_file()), None)
        ) is not None:
            reuse.append((epi, src))
        else:
            todo.append(epi)
    print(
        f"EPIs: {len(epis)} total | {len(done)} already in stageB_all | "
        f"{len(reuse)} reusable from qc/smoke/prod | {len(todo)} to preprocess",
        flush=True,
    )
    if dry:
        for epi in todo[:5]:
            print("  todo:", Path(epi).name, flush=True)
        print(
            f"  ... ({len(todo)} outstanding; ~{len(todo) * 2.7 / 60:.1f} h at 2.7 min/run)",
            flush=True,
        )
        return 0

    # single-instance guard: whoever holds the lock owns the run
    lock = OUT / ".run_all.lock"
    lf = lock.open("w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another stageB_run_all is already running (lock held); exiting.", flush=True)
        return 0

    from deepmreye import preprocess

    for epi, src in reuse:  # cheap: symlink the already-computed mask/report in
        base = Path(epi).name.split(".nii")[0]
        for kind in ("mask", "report"):
            ext = "p" if kind == "mask" else "html"
            s = src / f"{kind}_{base}.{ext}"
            d = OUT / f"{kind}_{base}.{ext}"
            if s.is_file() and not d.exists():
                d.symlink_to(s.resolve())
    print(
        f"linked {len(reuse)} reused masks.\nstarting {len(todo)} preprocessing jobs ...",
        flush=True,
    )

    masks = preprocess.get_masks()
    (eyemask_small, eyemask_big, dme_template, _m, x_edges, y_edges, z_edges) = masks
    man = OUT / "progress.csv"
    if not man.exists():
        man.write_text("base,status,seconds\n")
    t_start = time.time()
    for i, epi in enumerate(todo, 1):
        base = Path(epi).name.split(".nii")[0]
        if (OUT / f"mask_{base}.p").exists():  # re-check (resume safety)
            continue
        link = OUT / Path(epi).name
        if not link.exists():
            link.symlink_to(Path(epi).resolve())
        t0 = time.time()
        try:
            preprocess.run_participant(
                str(link), dme_template, eyemask_big, eyemask_small, x_edges, y_edges, z_edges
            )
            ok = (OUT / f"mask_{base}.p").is_file()
            status = "ok" if ok else "no_pickle"
        except Exception as e:
            status = f"error:{type(e).__name__}"
        dt = time.time() - t0
        with man.open("a") as fh:
            fh.write(f"{base},{status},{dt:.0f}\n")
        eta = (time.time() - t_start) / i * (len(todo) - i) / 3600
        print(f"[{i}/{len(todo)}] {base} -> {status} ({dt:.0f}s)  ETA {eta:.1f}h", flush=True)
    print(f"done. total {(time.time() - t_start) / 3600:.1f}h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
