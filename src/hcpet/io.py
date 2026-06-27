"""Reading EyeLink ``.asc``/``.edf`` and writing/reading BIDS.

Parsing standardizes on ``pymovements`` (+ ``hedfpy`` for blink/pupil). The cheap,
high-value header inspection (eye config + ``DISPLAY_COORDS``) is implemented here
because the design hinges on auto-detecting it per file rather than trusting any config
(HCP is monocular ~1024x768; the offline rig is binocular 1920x1080).
"""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import structlog

from hcpet.errors import HcpetError

log = structlog.get_logger()

_DISPLAY_RE = re.compile(r"DISPLAY_COORDS\s+\d+\s+\d+\s+(\d+)\s+(\d+)")
_SAMPLES_RE = re.compile(r"^SAMPLES\s+.*?\b(LEFT|RIGHT)\b", re.IGNORECASE)
_RATE_RE = re.compile(r"\bRATE\s+([\d.]+)")


@dataclass(frozen=True, slots=True)
class AscHeader:
    """What an EyeLink ``.asc`` header tells us before full parsing.

    Attributes
    ----------
    display_width_px, display_height_px : int or None
        From ``DISPLAY_COORDS`` (HCP example: 1024x768; offline: 1920x1080).
    eyes : tuple of str
        Detected recorded eyes, subset of ``("left", "right")``.
    sampling_rate_hz : float or None
        From the ``SAMPLES ... RATE`` line.
    binocular : bool
        Whether both eyes are present.
    """

    display_width_px: int | None
    display_height_px: int | None
    eyes: tuple[str, ...]
    sampling_rate_hz: float | None

    @property
    def binocular(self) -> bool:
        return len(self.eyes) == 2


def detect_asc_header(path: Path, *, max_lines: int = 400) -> AscHeader:
    """Scan the head of an ``.asc`` for display coords, eye config, and sample rate.

    Parameters
    ----------
    path : Path
        Path to the ``.asc`` file.
    max_lines : int
        How many leading lines to scan (the recording header is near the top).

    Returns
    -------
    AscHeader

    Raises
    ------
    HcpetError
        If the file cannot be read.
    """
    if not path.is_file():
        raise HcpetError(f"asc file not found: {path}")
    width = height = None
    eyes: list[str] = []
    rate: float | None = None
    with path.open("r", errors="replace") as fh:
        for _, line in zip(range(max_lines), fh, strict=False):
            if (m := _DISPLAY_RE.search(line)) and width is None:
                width, height = int(m.group(1)), int(m.group(2))
            if line.startswith("SAMPLES"):
                left = re.search(r"\bLEFT\b", line) is not None
                right = re.search(r"\bRIGHT\b", line) is not None
                eyes = [e for e, present in (("left", left), ("right", right)) if present]
                if (m := _RATE_RE.search(line)) and rate is None:
                    rate = float(m.group(1))
    return AscHeader(width, height, tuple(eyes), rate)


def edf_to_asc(edf_path: Path, asc_path: Path, *, flags: tuple[str, ...] = ("-y",)) -> Path:
    """Convert an EyeLink ``.edf`` to ``.asc`` via the SR Research ``edf2asc`` tool.

    Parameters
    ----------
    edf_path : Path
        Input ``.edf`` (or truncated ``.edf.tmp`` for salvage).
    asc_path : Path
        Output ``.asc`` path.
    flags : tuple of str
        Extra ``edf2asc`` flags (``-y`` overwrites without prompting).

    Returns
    -------
    Path
        The written ``.asc`` path.

    Raises
    ------
    HcpetError
        If ``edf2asc`` is not on PATH or returns nonzero.

    Notes
    -----
    ``edf2asc`` ships with the SR Research EyeLink Developers Kit; install it and put it
    on PATH (see CLAUDE.md). Truncated files (sub-005/sub-010 run-1) convert only
    partially — mark those runs ``partial`` (docs/PLAN.md Stage C).
    """
    cmd = ["edf2asc", *flags, str(edf_path), str(asc_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    except FileNotFoundError as exc:
        raise HcpetError("edf2asc not found on PATH (install the SR Research Dev Kit)") from exc
    if proc.returncode != 0:
        log.warning("edf2asc_nonzero", returncode=proc.returncode, stderr=proc.stderr[-500:])
        raise HcpetError(f"edf2asc failed for {edf_path} (rc={proc.returncode})")
    return asc_path


def read_asc(path: Path):
    """Parse an ``.asc`` into samples + events via pymovements.

    Notes
    -----
    Stub. TODO(tknapen, 2026-06): wrap ``pymovements.gaze.from_asc(path, patterns=...)``
    (lift ``TRIALID`` for HCP / ``start_type-...`` for offline) into a tidy
    samples/events pair; see docs/PLAN.md Stage A/C.
    """
    raise NotImplementedError("pymovements .asc parsing — see docs/PLAN.md Stage A.")
