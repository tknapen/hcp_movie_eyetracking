"""Cut the deepMReye eyeball box from one corrected EPI (deepmreye env).

    extract_box.py CORRECTED_4D BASE BOX_DIR WORK_DIR

deepMReye 0.5.0's run_participant registers the series' mean image to its eye template
(Affine, Affine, SyNAggro) and cuts the fixed box; it names its outputs after the input file,
so the corrected series is linked as <BASE>.nii in WORK_DIR (local scratch) to keep the raw
run's name (mask_<BASE>.p). The pickle is published to BOX_DIR atomically, report first, so a
half-written pickle never looks done.
"""

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "2")


def main(argv: list[str]) -> int:
    src, base, box_dir, work = Path(argv[1]), argv[2], Path(argv[3]), Path(argv[4])
    from deepmreye import preprocess

    small, big, template, _mask, xe, ye, ze = preprocess.get_masks()
    work.mkdir(parents=True, exist_ok=True)
    box_dir.mkdir(parents=True, exist_ok=True)
    link = work / f"{base}.nii"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(src.resolve())
    preprocess.run_participant(str(link), template, big, small, xe, ye, ze)
    made = work / f"mask_{base}.p"
    if not made.is_file():
        raise SystemExit(f"deepMReye wrote no box for {base}")
    report = work / f"report_{base}.html"
    if report.is_file():
        shutil.copyfile(report, box_dir / report.name)
        report.unlink()
    part = box_dir / f".mask_{base}.p.part"
    shutil.copyfile(made, part)
    part.replace(box_dir / f"mask_{base}.p")
    made.unlink()
    link.unlink()
    for leftover in work.iterdir():  # ANTs temporaries, if any
        if leftover.is_file():
            leftover.unlink()
    work.rmdir()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
