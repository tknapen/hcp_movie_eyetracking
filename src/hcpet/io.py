"""Reading EyeLink ``.asc``/``.edf`` and writing/reading BIDS.

Parsing standardizes on ``pymovements`` (+ ``hedfpy`` for blink/pupil). The cheap,
high-value header inspection (eye config + ``DISPLAY_COORDS``) is implemented here
because the design hinges on auto-detecting it per file rather than trusting any config
(HCP is monocular ~1024x768; the offline rig is binocular 1920x1080).
"""

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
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
    htarget : bool
        Whether the samples carry the remote-mode head-target columns (``SAMPLES ...
        HTARGET``: target x, y, distance and a status-flag word after the usual fields;
        68 HCP 500 Hz runs).
    """

    display_width_px: int | None
    display_height_px: int | None
    eyes: tuple[str, ...]
    sampling_rate_hz: float | None
    htarget: bool = False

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
    htarget = False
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
                htarget = htarget or re.search(r"\bHTARGET\b", line) is not None
    return AscHeader(width, height, tuple(eyes), rate, htarget)


# HTARGET appends 4 whitespace-separated tokens to every sample line: target x, y,
# distance (each "." when lost) and the 13-character head-target status word.
_HTARGET_TOKENS = 4


def strip_htarget(src: Path, dst: Path) -> Path:
    """Copy an ``.asc`` without its remote-mode ``HTARGET`` columns.

    ``pymovements`` 0.27 reads the ``SAMPLES`` line's ``RATE`` from a fixed token pattern
    and fails on ``SAMPLES GAZE LEFT HTARGET RATE 500.00 ...``; the extra sample columns
    would not match its sample regex either. Gaze, pupil, messages and events are copied
    unchanged; only the ``HTARGET`` token and the last four tokens of each sample line go.
    """
    with Path(src).open("r", errors="replace") as fin, Path(dst).open("w") as fout:
        for line in fin:
            if line[:1].isdigit() and len(tok := line.split()) > 2 * _HTARGET_TOKENS:
                line = "\t".join(tok[:-_HTARGET_TOKENS]) + "\n"
            elif line.startswith(("SAMPLES", "EVENTS", "START")):
                line = re.sub(r"\tHTARGET\b", "", line)
            fout.write(line)
    return Path(dst)


_CAL_RESULT_RE = re.compile(r"^MSG\s+(\d+)\s+!CAL CALIBRATION (\S+) \S+ \S+\s+(\S+)")
_CAL_NUM_RES = {
    "resolution": re.compile(r"Resolution \(upd\) at screen center: X=([\d.]+), Y=([\d.]+)"),
    "gain_change": re.compile(r"Gain Change Proportion: X: ([\d.]+) Y: ([\d.]+)"),
    "cross_gain": re.compile(r"Cross-Gain Ratios: X=([\d.]+), Y=([\d.]+)"),
}
_GAIN_RATIO_RE = re.compile(r"Gain Ratio \(Gy/Gx\) = ([\d.]+)")
_TRIAL1_RE = re.compile(r"^MSG\s+(\d+)\s+TRIALID 1\s*$")


def calibration_info(path: Path) -> dict[str, float | int | str | None]:
    """The EyeLink calibration record in an ``.asc`` header, up to ``TRIALID 1``.

    HCP files hold no validation (no accuracy in degrees); what they do hold per
    calibration is its type (``HV5``), EyeLink's verdict (``GOOD``/``FAIR``/``POOR``) and
    the fit diagnostics. Returns, for the LAST calibration before ``TRIALID 1``:
    ``n_calibrations``, ``cal_type``, ``cal_result``, ``resolution_x/y`` (upd at the
    screen centre), ``gain_change_x/y``, ``cross_gain_x/y``, ``gain_ratio_yx``, and
    ``cal_to_trial1_s`` (seconds from that calibration to ``TRIALID 1``). Absent values
    are ``None``.
    """
    out: dict[str, float | int | str | None] = {
        "n_calibrations": 0,
        "cal_type": None,
        "cal_result": None,
        "resolution_x": None,
        "resolution_y": None,
        "gain_change_x": None,
        "gain_change_y": None,
        "cross_gain_x": None,
        "cross_gain_y": None,
        "gain_ratio_yx": None,
        "cal_to_trial1_s": None,
    }
    cal_t: float | None = None
    with Path(path).open("r", errors="replace") as fh:
        for line in fh:
            if not line.startswith("MSG"):
                continue
            if (m := _TRIAL1_RE.match(line)) is not None:
                if cal_t is not None:
                    out["cal_to_trial1_s"] = (float(m.group(1)) - cal_t) / 1000.0
                break
            if "!CAL" not in line:
                continue
            if (m := _CAL_RESULT_RE.match(line)) is not None:
                out["n_calibrations"] = int(out["n_calibrations"] or 0) + 1
                cal_t = float(m.group(1))
                out["cal_type"], out["cal_result"] = m.group(2), m.group(3)
                continue
            for key, rx in _CAL_NUM_RES.items():
                if (m := rx.search(line)) is not None:
                    out[f"{key}_x"], out[f"{key}_y"] = float(m.group(1)), float(m.group(2))
            if (m := _GAIN_RATIO_RE.search(line)) is not None:
                out["gain_ratio_yx"] = float(m.group(1))
    return out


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
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise HcpetError("edf2asc not found on PATH (install the SR Research Dev Kit)") from exc
    if proc.returncode != 0:
        log.warning("edf2asc_nonzero", returncode=proc.returncode, stderr=proc.stderr[-500:])
        raise HcpetError(f"edf2asc failed for {edf_path} (rc={proc.returncode})")
    return asc_path


@dataclass(frozen=True, slots=True)
class AscRecording:
    """A parsed EyeLink ``.asc``: tidy samples + events + the detected header.

    Attributes
    ----------
    samples : polars.DataFrame
        One row per sample. Columns: ``time_ms`` (int), ``x_px``/``y_px`` (float, top-
        left origin, +y down; ``NaN`` when the eye was lost), ``pupil`` (float), plus any
        message-pattern columns requested (e.g. ``tr`` from ``TRIALID``, forward-filled to
        the current value and ``null`` before the first marker).
    events : polars.DataFrame
        EyeLink events (``name`` in ``{fixation,saccade,blink}_eyelink``, ``eye``,
        ``onset``/``offset`` in ms, ``duration``). Empty frame if none.
    header : AscHeader
        Display coords / eye config / sample rate from :func:`detect_asc_header`.
    """

    samples: pl.DataFrame
    events: pl.DataFrame
    header: "AscHeader"


def read_asc(
    path: Path,
    *,
    patterns: list[dict[str, Any]] | None = None,
    trialid: bool = False,
) -> AscRecording:
    """Parse an ``.asc`` into tidy samples + events via pymovements.

    Parameters
    ----------
    path : Path
        The ``.asc`` file.
    patterns : list of dict, optional
        Extra ``pymovements`` message patterns to lift into sample columns (e.g. the
        offline ``start_type-stim_...`` onset). Each is ``{"pattern": <regex with named
        group>, "column": <name>}``.
    trialid : bool
        If ``True``, also lift the HCP ``TRIALID <n>`` marker into a ``tr`` column.

    Returns
    -------
    AscRecording

    Raises
    ------
    HcpetError
        If the file does not exist or cannot be parsed.

    Notes
    -----
    Remote-mode files (``HTARGET``) are parsed from a temporary copy without the
    head-target columns (:func:`strip_htarget`).

    ``pixel`` is split into ``x_px``/``y_px``; the EyeLink ``EBLINK`` events come through
    in ``events`` (so no ``hedfpy`` is needed for blink masking). Pupil is the raw
    EyeLink area; physiological pupil bandpass is deferred to ``hedfpy`` in the heavy env.
    """
    path = Path(path)
    if not path.is_file():
        raise HcpetError(f"asc file not found: {path}")
    import pymovements as pm  # local import: heavy, and keeps the header-only path light

    pats: list[dict[str, Any] | str] = []
    if patterns:
        pats.extend(patterns)
    if trialid:
        pats.append({"pattern": r"TRIALID (?P<tr>\d+)", "column": "tr"})
    header = detect_asc_header(path)
    try:
        if header.htarget:
            with tempfile.TemporaryDirectory(prefix="hcpet_asc_") as tmp:
                clean = strip_htarget(path, Path(tmp) / path.name)
                gaze = pm.gaze.from_asc(str(clean), patterns=pats or None, events=True)
        else:
            gaze = pm.gaze.from_asc(str(path), patterns=pats or None, events=True)
    except Exception as exc:
        raise HcpetError(f"pymovements failed to parse {path}: {exc}") from exc

    samples = gaze.samples
    if "pixel" in samples.columns:
        # monocular pixel is [x, y]; binocular is [xL, yL, xR, yR]. Right-eye columns are
        # null for monocular recordings (HCP); Stage C uses them for the offline rig.
        samples = samples.with_columns(
            pl.col("pixel").list.get(0, null_on_oob=True).alias("x_px"),
            pl.col("pixel").list.get(1, null_on_oob=True).alias("y_px"),
            pl.col("pixel").list.get(2, null_on_oob=True).alias("x_px_right"),
            pl.col("pixel").list.get(3, null_on_oob=True).alias("y_px_right"),
        ).drop("pixel")
    if "time" in samples.columns:
        samples = samples.rename({"time": "time_ms"})

    events = gaze.events.frame if getattr(gaze, "events", None) is not None else pl.DataFrame()
    return AscRecording(samples=samples, events=events, header=header)
