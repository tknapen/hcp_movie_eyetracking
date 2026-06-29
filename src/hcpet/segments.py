"""Per-movie clip / REST / validation-clip timeline.

A shared upstream dependency for Stages A, C, and D: a per-movie segment table
(clip onsets, ~20 s REST text screens, the repeated ~83 s validation clip) on the
canonical 1 Hz (TR) movie clock. Built once here so the stages don't re-invent it
inconsistently (docs/PLAN.md, Stage 0c).

**Ground truth = the stimulus mp4s** (``/tank/shared/2020/hcp_movie/movies/``). The HCP
runs show 4-5 clips separated by 20 s of REST (the word "REST" in white on black), with
the final clip always the ~83 s validation montage (identical across the four runs). REST
is therefore trivially detectable as sustained near-black frames; clips are everything
between. We cut the boundaries straight from the video (``detect_segments_from_video``),
commit them per movie to ``configs/movie_segments/``, expand to a per-TR table
(``build_segment_table``), and empirically confirm them against the offline-C̄ gaze
(``verify_boundaries``). The Pre/Post (v1/v2) versions differ only by a sub-200 ms shift
of the validation onset, i.e. <=1 TR — negligible at the 1 Hz grid.
"""

import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from hcpet.errors import HcpetError
from hcpet.gaze import Segment, clip_label

# Per-TR segment table columns.
SEGMENT_COLUMNS = ("tr", "time_s", "segment", "clip_index")
# Cut-list (boundary) table columns.
CUTLIST_COLUMNS = ("segment", "onset_s", "offset_s")

_MOVIES_ROOT = Path("/tank/shared/2020/hcp_movie/movies")
_SEGMENTS_DIR = Path(__file__).resolve().parents[2] / "configs" / "movie_segments"
# The repeated validation montage is ~83 s; accept a tolerance to label it.
VALIDATION_DURATION_S = 83.0
VALIDATION_TOL_S = 12.0


# --- cut the boundaries from the stimulus video ----------------------------------


def _frame_luminance(
    mp4: Path,
    *,
    fps: float = 4.0,
    width: int = 64,
    height: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean per-frame luminance (0-255) sampled at ``fps`` via ffmpeg, plus frame times (s).

    Decodes downscaled grayscale frames over a pipe (no Python video dependency; needs the
    ``ffmpeg`` binary on PATH).
    """
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-i",
        str(mp4),
        "-vf",
        f"fps={fps},scale={width}:{height},format=gray",
        "-f",
        "rawvideo",
        "-loglevel",
        "error",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise HcpetError("ffmpeg not found on PATH (needed to cut movie segments)") from exc
    if proc.returncode != 0:
        raise HcpetError(f"ffmpeg failed on {mp4} (rc={proc.returncode}): {proc.stderr[-300:]!r}")
    frames = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = frames.size // (width * height)
    if n == 0:
        raise HcpetError(f"no frames decoded from {mp4}")
    lum = (
        frames[: n * width * height].reshape(n, height, width).astype(np.float64).mean(axis=(1, 2))
    )
    times = np.arange(n) / fps
    return lum, times


def _rest_blocks(
    lum: np.ndarray,
    times: np.ndarray,
    *,
    lum_thresh: float,
    min_rest_s: float,
) -> list[tuple[float, float]]:
    """Contiguous near-black (REST) intervals lasting at least ``min_rest_s`` seconds."""
    dark = lum < lum_thresh
    blocks: list[tuple[float, float]] = []
    i, n = 0, dark.size
    while i < n:
        if dark[i]:
            j = i
            while j < n and dark[j]:
                j += 1
            if times[j - 1] - times[i] >= min_rest_s:
                blocks.append((float(times[i]), float(times[j - 1])))
            i = j
        else:
            i += 1
    return blocks


def _label_segments(
    rest_blocks: list[tuple[float, float]],
    total_s: float,
    *,
    min_clip_s: float = 10.0,
    validation_dur_s: float = VALIDATION_DURATION_S,
    validation_tol_s: float = VALIDATION_TOL_S,
) -> list[tuple[str, float, float]]:
    """Turn REST blocks into a labelled ``(segment, onset_s, offset_s)`` timeline.

    Clips are the gaps between/around REST blocks (longer than ``min_clip_s``); they are
    numbered ``clip_0, clip_1, ...`` in order, except the final clip — if its duration is
    within ``validation_tol_s`` of ``validation_dur_s`` — which is tagged
    ``validation_clip`` (the repeated montage). Pure function (no I/O), so it is unit-tested
    with synthetic blocks.
    """
    rest_blocks = sorted(rest_blocks)
    raw: list[tuple[str, float, float]] = []  # (kind, onset, offset); kind in {rest,clip}
    cursor = 0.0
    for onset, offset in rest_blocks:
        if onset - cursor > min_clip_s:
            raw.append(("clip", cursor, onset))
        raw.append(("rest", onset, offset))
        cursor = offset
    if total_s - cursor > min_clip_s:
        raw.append(("clip", cursor, total_s))

    clip_positions = [i for i, (kind, _, _) in enumerate(raw) if kind == "clip"]
    validation_idx: int | None = None
    if clip_positions:
        last = clip_positions[-1]
        _, s, e = raw[last]
        if abs((e - s) - validation_dur_s) <= validation_tol_s:
            validation_idx = last

    out: list[tuple[str, float, float]] = []
    clip_k = 0
    for i, (kind, onset, offset) in enumerate(raw):
        if kind == "rest":
            out.append((str(Segment.REST), onset, offset))
        elif i == validation_idx:
            out.append((str(Segment.VALIDATION_CLIP), onset, offset))
        else:
            out.append((clip_label(clip_k), onset, offset))
            clip_k += 1
    return out


def detect_segments_from_video(
    mp4: Path,
    *,
    fps: float = 4.0,
    lum_thresh: float = 12.0,
    min_rest_s: float = 15.0,
    min_clip_s: float = 10.0,
) -> pl.DataFrame:
    """Cut a movie's clip/REST/validation boundaries directly from its mp4.

    Returns
    -------
    polars.DataFrame
        Columns ``(segment, onset_s, offset_s)`` covering the whole run.

    Raises
    ------
    HcpetError
        If ffmpeg is unavailable / fails, or no ~83 s validation clip is found.
    """
    lum, times = _frame_luminance(mp4, fps=fps)
    total_s = float(times[-1])
    rests = _rest_blocks(lum, times, lum_thresh=lum_thresh, min_rest_s=min_rest_s)
    labelled = _label_segments(rests, total_s, min_clip_s=min_clip_s)
    if not any(seg == str(Segment.VALIDATION_CLIP) for seg, _, _ in labelled):
        raise HcpetError(f"no ~{VALIDATION_DURATION_S:.0f}s validation clip found in {mp4.name}")
    return pl.DataFrame(
        {
            "segment": [s for s, _, _ in labelled],
            "onset_s": [o for _, o, _ in labelled],
            "offset_s": [e for _, _, e in labelled],
        }
    )


def write_cut_list(boundaries: pl.DataFrame, path: Path) -> Path:
    """Write a ``(segment, onset_s, offset_s)`` cut list to a committed TSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    boundaries.select(list(CUTLIST_COLUMNS)).write_csv(path, separator="\t")
    return path


def read_cut_list(path: Path) -> pl.DataFrame:
    """Read a committed cut-list TSV."""
    if not path.is_file():
        raise HcpetError(f"cut list not found: {path}")
    return pl.read_csv(path, separator="\t")


# --- expand to the per-TR table --------------------------------------------------


def build_segment_table(movie: str, n_tr: int, *, cut_list: Path | None = None) -> pl.DataFrame:
    """Build the per-TR segment table for one HCP movie run.

    Each TR ``t`` (covering ``[t, t+1)`` s; TR = 1 s so ``time_s == tr``) is labelled by
    the cut-list segment containing its midpoint ``t + 0.5``.

    Parameters
    ----------
    movie : str
        Movie key, e.g. ``"MOVIE3"`` (selects ``configs/movie_segments/<movie>.tsv``).
    n_tr : int
        Number of TRs in the run (921/918/915/901).
    cut_list : Path, optional
        Explicit cut-list TSV; defaults to ``configs/movie_segments/<movie>.tsv``.

    Returns
    -------
    polars.DataFrame
        One row per TR in ``[0, n_tr)`` with ``(tr, time_s, segment, clip_index)``
        (``clip_index`` is the integer ``k`` for ``clip_k``, else null).

    Raises
    ------
    HcpetError
        If the cut list is missing.
    """
    path = cut_list or (_SEGMENTS_DIR / f"{movie}.tsv")
    cuts = read_cut_list(path)
    seg = cuts["segment"].to_list()
    cuts["onset_s"].to_numpy()
    offset = cuts["offset_s"].to_numpy()

    trs = np.arange(n_tr)
    mid = trs + 0.5
    labels: list[str] = []
    for m in mid:
        idx = np.searchsorted(offset, m, side="right")  # first segment whose offset > m
        idx = min(int(idx), len(seg) - 1)
        labels.append(seg[idx])
    clip_index = [int(s.split("_")[1]) if s.startswith("clip_") else None for s in labels]
    return pl.DataFrame(
        {
            "tr": trs,
            "time_s": trs.astype(np.float64),
            "segment": labels,
            "clip_index": clip_index,
        },
        schema_overrides={"tr": pl.Int64, "clip_index": pl.Int64},
    )


def content_tr_mask(segments: pl.DataFrame, *, include_validation: bool = True) -> pl.Series:
    """Boolean per-TR mask of movie-content TRs (clips; optionally the validation clip).

    Excludes REST. Used to restrict QA / cross-method metrics to content TRs.
    """
    is_clip = pl.col("segment").str.starts_with("clip_")
    if include_validation:
        is_clip = is_clip | (pl.col("segment") == str(Segment.VALIDATION_CLIP))
    return segments.select(is_clip.alias("content"))["content"]


# --- empirical verification against gaze -----------------------------------------


def verify_boundaries(segments: pl.DataFrame, normative: pl.DataFrame) -> dict[str, float]:
    """Empirically confirm the REST/clip boundaries against the offline normative C̄.

    The discriminator is the **group-median (C̄) gaze speed**: during a clip the median
    gaze tracks the shared, stimulus-driven trajectory and moves a lot; during REST the
    blank screen pins everyone to the centred "REST" text, so the median sits still. Clip
    TRs should therefore have markedly *higher* C̄ speed than REST TRs (empirically ~4-5x
    on MOVIE2).

    Note this must be fed the **group median**, not a single subject: a lone subject
    free-views the blank REST screen and can move *more* during rest, and cross-subject
    *dispersion* doesn't separate either (REST pins everyone to centre → low dispersion,
    clips spread gaze across the scene → higher). Only the group-median *speed* cleanly
    inverts at the boundaries.

    Parameters
    ----------
    segments : polars.DataFrame
        Per-TR table from :func:`build_segment_table`.
    normative : polars.DataFrame
        The offline C̄ (``tr``, ``gaze_x_dva``, ``gaze_y_dva``) from
        :func:`hcpet.offline.build_normative`.

    Returns
    -------
    dict
        ``rest_mean_speed``, ``clip_mean_speed`` (dva/TR), ``speed_ratio`` (clip/rest), and
        ``separated`` (1.0 if clips move clearly more than rest, else 0.0).
    """
    df = (
        segments.select("tr", "segment")
        .join(normative.select("tr", "gaze_x_dva", "gaze_y_dva"), on="tr", how="inner")
        .sort("tr")
    )
    x = df["gaze_x_dva"].to_numpy()
    y = df["gaze_y_dva"].to_numpy()
    speed = np.full(x.shape, np.nan)
    speed[1:] = np.hypot(np.diff(x), np.diff(y))
    seg = np.array(df["segment"].to_list())
    is_rest = seg == str(Segment.REST)
    is_clip = np.array([s.startswith("clip_") or s == str(Segment.VALIDATION_CLIP) for s in seg])
    rest_speed = float(np.nanmean(speed[is_rest])) if is_rest.any() else float("nan")
    clip_speed = float(np.nanmean(speed[is_clip])) if is_clip.any() else float("nan")
    ratio = (
        clip_speed / rest_speed
        if rest_speed and np.isfinite(rest_speed) and rest_speed > 0
        else float("nan")
    )
    return {
        "rest_mean_speed": rest_speed,
        "clip_mean_speed": clip_speed,
        "speed_ratio": ratio,
        "separated": float(np.isfinite(ratio) and ratio > 1.5),
    }


__all__ = [
    "CUTLIST_COLUMNS",
    "SEGMENT_COLUMNS",
    "Segment",
    "build_segment_table",
    "clip_label",
    "content_tr_mask",
    "detect_segments_from_video",
    "read_cut_list",
    "verify_boundaries",
    "write_cut_list",
]
