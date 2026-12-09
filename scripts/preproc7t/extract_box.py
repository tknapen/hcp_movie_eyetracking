"""Cut the deepMReye eyeball box from one corrected EPI (deepmreye env).

    extract_box.py CORRECTED_4D BASE BOX_DIR WORK_DIR

deepMReye 0.5.0's run_participant registers the series' mean image to its eye template
(Affine, Affine, SyNAggro) and cuts the fixed box; it names its outputs after the input file,
so the corrected series is linked as <BASE>.nii in WORK_DIR (local scratch) to keep the raw
run's name (mask_<BASE>.p). The pickle is published to BOX_DIR atomically, report first, so a
half-written pickle never looks done.

Memory: after each registration deepMReye resamples the whole series with
ants.apply_transforms(imagetype=3), and ANTsPy clones the moving 4D to float64 twice (input and
output buffer) and writes a float64 output: about 67 GB for a 921-volume 7T run. Each volume is
resampled independently (antsApplyTransforms -e 3), so the same call made HCPET_DME_CHUNK
volumes at a time, reassembled with the first chunk's header, returns the identical series,
and the next registration sees the identical mean. The box is identical too: bit for bit
against the stock path on a 100-volume run (2026-12-09). HCPET_DME_CHUNK=0 runs the stock path.
"""

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "2")
CHUNK = int(os.environ.get("HCPET_DME_CHUNK", "100"))


def chunk_time_series_resampling(chunk: int) -> None:
    """Make ants.apply_transforms(imagetype=3) resample a 4D series `chunk` volumes at a time."""
    import ants
    import numpy as np

    whole = ants.apply_transforms

    def apply_transforms(fixed, moving, transformlist, *args, imagetype=0, **kwargs):
        n = moving.shape[-1] if moving.dimension == 4 else 0
        if imagetype != 3 or n <= chunk:
            return whole(fixed, moving, transformlist, *args, imagetype=imagetype, **kwargs)
        data = moving.numpy()
        out = head = None
        for a in range(0, n, chunk):
            piece = ants.from_numpy(
                np.ascontiguousarray(data[..., a : a + chunk]),
                origin=moving.origin,
                spacing=moving.spacing,
                direction=moving.direction,
            )
            warped = whole(fixed, piece, transformlist, *args, imagetype=3, **kwargs)
            arr = warped.numpy()
            if out is None:
                out = np.empty((*arr.shape[:3], n), dtype=arr.dtype)
                head = warped
            out[..., a : a + chunk] = arr
        return ants.from_numpy(
            out, origin=head.origin, spacing=head.spacing, direction=head.direction
        )

    ants.apply_transforms = apply_transforms


def main(argv: list[str]) -> int:
    src, base, box_dir, work = Path(argv[1]), argv[2], Path(argv[3]), Path(argv[4])
    if CHUNK > 0:
        chunk_time_series_resampling(CHUNK)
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
