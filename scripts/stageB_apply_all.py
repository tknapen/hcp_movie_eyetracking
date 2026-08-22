"""Apply a trained model to EVERY run that has no usable EyeLink, all four movies (deepmreye env).

Supersedes stageB_apply_ap.py, which was AP-only because PA recovery was broken — that turned
out to be a registration failure (docs/stageB_production.md §5c), so PA is now in scope too.
Predict-only: rebuilds the architecture from the model's own training set, loads the saved
weights, and predicts per-TR gaze for every run WITHOUT a Stage-A GOOD label.

Reads the re-registered boxes (data/generated/stageB_all_syn) and refuses any run whose box
is mis-placed, using the placement metric that predicts recovery — the gate the released
`euc`-only product lacked, which let 10 wrong traces ship.

    pixi run -e deepmreye python scripts/stageB_apply_all.py --model data/generated/stageB_mm_syn
    pixi run -e deepmreye python scripts/stageB_apply_all.py --model ... --encoding PA
"""

from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

import numpy as np

GEN = Path("data/generated")
BOXES = GEN / "stageB_all_syn"
LABELS = GEN / "labels_all"
OUT = GEN / "salvage_syn"
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
ENC = {"MOVIE1": "AP", "MOVIE2": "PA", "MOVIE3": "PA", "MOVIE4": "AP"}
#: Placement gate — share of eyeball-bright voxels on the box boundary (hcpet.regqa).
EDGE_FRAC_GATE = 0.05
#: Fallback QC when the placement table is unavailable.
MIN_NONZERO_FRAC = 0.05


#: Placement table, exported as plain CSV by scripts/export_placement_table.py. Parquet is
#: not readable here — polars needs numpy>=2, which the deepmreye env pins below.
PLACEMENT_CSV = GEN / "regqa" / "placement.csv"


def placement_table() -> dict[tuple[str, str], float]:
    """(subject, movie) -> edge_frac for the re-registered boxes.

    Raises rather than returning an empty dict: a safety gate that silently disables itself
    is worse than one that fails, and an earlier ``except ImportError: return {}`` did
    exactly that — it turned the placement gate into a no-op without saying so.
    """
    if not PLACEMENT_CSV.is_file():
        raise FileNotFoundError(
            f"{PLACEMENT_CSV} missing — run `uv run python scripts/export_placement_table.py` "
            "(analysis env) first, or pass --no-placement-gate to predict without it."
        )
    with PLACEMENT_CSV.open(newline="") as fh:
        return {
            (row["subject"], row["movie"]): float(row["edge_frac"])
            for row in csv.DictReader(fh)
            if row.get("edge_frac") not in (None, "", "nan")
        }


def salvage_runs(encoding: str | None) -> list[tuple[str, str, str]]:
    """Every re-registered run lacking a Stage-A GOOD label -> (subject, movie, base)."""
    runs = []
    for mask in sorted(BOXES.glob("mask_*.p")):
        base = mask.name[len("mask_") : -len(".p")]
        parts = base.split("_")
        subject = parts[0]
        movie = next((p for p in parts if p.startswith("MOVIE")), None)
        if movie is None or movie not in NTR:
            continue
        if encoding and ENC[movie] != encoding:
            continue
        if (LABELS / f"{movie}_{subject}.npy").is_file():
            continue  # has usable EyeLink — Tier 1, not a salvage target
        runs.append((subject, movie, base))
    return runs


def main(argv: list[str]) -> int:
    model_dir = Path(
        argv[argv.index("--model") + 1] if "--model" in argv else GEN / "stageB_mm_syn"
    )
    encoding = argv[argv.index("--encoding") + 1] if "--encoding" in argv else None
    weights = model_dir / "model_inference.weights.h5"
    if not weights.is_file():
        print(f"FATAL: no weights at {weights}")
        return 1

    from deepmreye import architecture, preprocess
    from deepmreye.util import data_generator, model_opts

    evald, pred_dir = OUT / "dataset_eval", OUT / "pred"
    evald.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    opts = model_opts.get_opts()
    gens = data_generator.create_holdout_generators(
        [f"{model_dir}/dataset_train/"], train_split=0.85
    )
    ((x_batch, _y), _) = next(gens[0])
    _model, model_inference = architecture.create_standard_model(x_batch.shape[1:], opts)
    model_inference.load_weights(str(weights))

    if "--no-placement-gate" in argv:
        placement: dict[tuple[str, str], float] = {}
        print("WARNING: predicting WITHOUT the placement gate (--no-placement-gate)", flush=True)
    else:
        placement = placement_table()
    runs = salvage_runs(encoding)
    print(
        f"model={model_dir.name} | {len(runs)} runs without usable EyeLink"
        f"{f' ({encoding})' if encoding else ''} | placement table: {len(placement)} entries",
        flush=True,
    )

    manifest = OUT / "applied.csv"
    write_header = not manifest.is_file()
    fh_man = manifest.open("a", newline="")
    writer = csv.writer(fh_man)
    if write_header:
        writer.writerow(["subject", "movie", "encoding", "status", "edge_frac", "model"])

    done = predicted = skipped = 0
    for subject, movie, base in runs:
        rid = f"{subject}_{movie}"
        if (pred_dir / f"pred_{rid}.npy").is_file():
            done += 1
            continue
        edge = placement.get((subject, movie))
        if edge is not None and edge > EDGE_FRAC_GATE:
            writer.writerow(
                [subject, movie, ENC[movie], "reject_placement", f"{edge:.4f}", model_dir.name]
            )
            skipped += 1
            continue
        with (BOXES / f"mask_{base}.p").open("rb") as fh:
            box = pickle.load(fh)
        nz = float((box != 0).mean())
        if nz < MIN_NONZERO_FRAC or float(np.nanstd(box)) == 0.0:
            writer.writerow([subject, movie, ENC[movie], "reject_degenerate", "", model_dir.name])
            skipped += 1
            continue
        nt = min(box.shape[-1], NTR[movie])
        norm = preprocess.normalize_img(box[..., :nt])
        preprocess.save_data(
            rid,
            [norm],
            [np.full((nt, 10, 2), np.nan)],
            [np.array([[rid] * nt])],
            f"{evald}/",
            center_labels=True,
        )
        x, _r = data_generator.get_all_subject_data(str(evald / f"{rid}.npz"))
        pred, euc = model_inference.predict(x, batch_size=16, verbose=0)
        np.save(pred_dir / f"pred_{rid}.npy", np.nanmedian(pred, axis=1))
        np.save(pred_dir / f"euc_{rid}.npy", np.nanmedian(euc, axis=1))
        writer.writerow(
            [
                subject,
                movie,
                ENC[movie],
                "ok",
                f"{edge:.4f}" if edge is not None else "",
                model_dir.name,
            ]
        )
        fh_man.flush()
        predicted += 1
        done += 1
        if predicted % 25 == 0:
            print(f"  predicted {predicted} ...", flush=True)
    fh_man.close()
    print(
        f"done: {done} covered ({predicted} newly predicted), {skipped} rejected "
        f"(mis-placed or degenerate) -> {pred_dir}",
        flush=True,
    )
    print("next: uv run python scripts/dash_salvage_all.py (analysis env)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
