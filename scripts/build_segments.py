"""Cut the per-movie clip/REST/validation timeline from the stimulus mp4s.

Ground truth = the HCP 7T movie files. Writes ``configs/movie_segments/MOVIE{1..4}.tsv``
(committed). Cuts from the **Pre** version (the version the offline rig and 147/184 HCP
subjects saw); v2 differs only by a <=1 TR shift of the validation onset. Run:

    uv run python scripts/build_segments.py

See docs/PLAN.md Stage 0c and src/hcpet/segments.py.
"""

from pathlib import Path

from hcpet.segments import detect_segments_from_video, write_cut_list

MOVIES_ROOT = Path("/tank/shared/2020/hcp_movie/movies/Pre_20140821_version")
OUT_DIR = Path(__file__).resolve().parents[1] / "configs" / "movie_segments"
MOVIES = {
    "MOVIE1": "7T_MOVIE1_CC1.mp4",
    "MOVIE2": "7T_MOVIE2_HO1.mp4",
    "MOVIE3": "7T_MOVIE3_CC2.mp4",
    "MOVIE4": "7T_MOVIE4_HO2.mp4",
}


def main() -> int:
    for movie, fname in MOVIES.items():
        mp4 = MOVIES_ROOT / fname
        boundaries = detect_segments_from_video(mp4)
        out = write_cut_list(boundaries, OUT_DIR / f"{movie}.tsv")
        n_clip = boundaries.filter(boundaries["segment"].str.starts_with("clip_")).height
        val = boundaries.filter(boundaries["segment"] == "validation_clip")
        vdur = float((val["offset_s"] - val["onset_s"])[0]) if val.height else float("nan")
        print(
            f"{movie}: {boundaries.height} segments ({n_clip} clips + validation {vdur:.1f}s) -> {out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
