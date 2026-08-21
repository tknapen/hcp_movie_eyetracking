"""Stage B production — MULTI-MOVIE fine-tune, predict held-out + salvage (deepmreye env).

    pixi run -e deepmreye python scripts/stageB_production_mm.py

Pools GOOD runs from ALL FOUR movies (role=train in cohort_mm.csv, leave-SUBJECT-out) into one
fine-tuning set — the power-hypothesis test after the 24-subject MOVIE2 run gave salvage r≈0.02.
Fine-tunes ONE model from the OSF weights, then predicts per-TR gaze for held-out GOOD (accuracy
vs own A+) and the no-EyeLink salvage subjects (vs the offline C̄). Masks are read from any
stageB_* dir (stageB_all gets the freshly-preprocessed GOOD masks); labels from labels_all/.
Saves pred_<subj>_<movie>.npy (n_TR,2 dva, +y up) + euc_<subj>_<movie>.npy (confidence).
Validation vs C̄ is scripts/stageB_validate_mm.py (analysis env).
"""

import csv
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from deepmreye import architecture, preprocess, train
from deepmreye.util import data_generator, model_opts

MM = Path(os.environ.get("HCPET_MM_DIR", "data/generated/stageB_mm"))
COHORT = Path(os.environ.get("HCPET_MM_COHORT", str(MM / "cohort_mm.csv")))
TRAIN_DS, EVAL_DS, PRED = MM / "dataset_train", MM / "dataset_eval", MM / "pred"
LABELS = Path("data/generated/labels_all")
MASK_DIRS = [
    Path(f"data/generated/{d}") for d in ("stageB_all", "stageB_prod", "stageB_qc", "stageB_smoke")
]
WEIGHTS = "data/generated/deepmreye_weights/datasets_1to6.h5"
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
EPOCHS = int(os.environ.get("HCPET_MM_EPOCHS", "10"))  # 5x the data -> fewer epochs converge; ~4h
# Everything stochastic here is global-state random: deepMReye's create_holdout_generators
# shuffles the run list with np.random, and the augmentation draws from it too. Without a
# seed, two nominally-identical trainings differ in their 85/15 split AND every draw, so an
# A/B comparison of two arms confounds the manipulation with retrain noise (docs §5b).
SEED = int(os.environ.get("HCPET_MM_SEED", "0"))
# Opt-in: reuse an existing dataset_train + fine-tuned weights and only redo the predictions
# (for resuming a run that died after training but during the predict loop). Never automatic.
PREDICT_ONLY = os.environ.get("HCPET_MM_PREDICT_ONLY") == "1"


def _mask(base: str) -> Path | None:
    return next((d / f"mask_{base}.p" for d in MASK_DIRS if (d / f"mask_{base}.p").is_file()), None)


def _build(runs: list[dict], dsdir: Path, *, dummy_label: bool) -> list[str]:
    dsdir.mkdir(parents=True, exist_ok=True)
    ok: list[str] = []
    for r in runs:
        subj, movie, direction = r["subject"], r["movie"], r["direction"]
        base = f"{subj}_7T_tfMRI_{movie}_{direction}"
        mp = _mask(base)
        if mp is None:
            print(f"  no mask for {base}; skip", flush=True)
            continue
        with mp.open("rb") as fh:
            box = pickle.load(fh)
        nz = float((box != 0).mean())  # mask-QC gate: reject empty / all-zero / constant boxes
        if nz < 0.05 or float(np.nanstd(box)) == 0.0:
            print(
                f"  QC-REJECT {base}: empty/degenerate eyeball box (nonzero_frac={nz:.3f}); skip",
                flush=True,
            )
            continue
        if dummy_label:
            label = np.full((box.shape[-1], 10, 2), np.nan)
        else:
            lp = LABELS / f"{movie}_{subj}.npy"
            if not lp.exists():
                print(f"  no label for {movie}_{subj}; skip", flush=True)
                continue
            label = np.load(lp)
        nt = min(box.shape[-1], label.shape[0], NTR[movie])
        box = preprocess.normalize_img(box[..., :nt])
        rid = f"{subj}_{movie}"
        ids = np.array([[rid] * nt])
        preprocess.save_data(rid, [box], [label[:nt]], [ids], f"{dsdir}/", center_labels=True)
        ok.append(rid)
    return ok


def main() -> int:
    rows = list(csv.DictReader(COHORT.open()))
    train_runs = [r for r in rows if r["role"] == "train"]
    heldout = [r for r in rows if r["role"] == "heldout_good"]
    salvage = [r for r in rows if r["role"] == "salvage_noeyelink"]

    import random as _random

    import tensorflow as tf

    _random.seed(SEED)
    # legacy global seeding is REQUIRED: deepMReye's generators call np.random.* directly,
    # so a local Generator would not make their shuffle/augmentation reproducible.
    np.random.seed(SEED)  # noqa: NPY002
    tf.random.set_seed(SEED)
    print(f"seed={SEED} (train/val split and augmentation are reproducible)", flush=True)

    weights_path = MM / "model_inference.weights.h5"
    if PREDICT_ONLY and weights_path.is_file() and list(TRAIN_DS.glob("*.npz")):
        print("PREDICT-ONLY: reusing existing dataset_train and fine-tuned weights", flush=True)
        tr_ok = [p.stem for p in TRAIN_DS.glob("*.npz")]
    else:
        tr_ok = _build(train_runs, TRAIN_DS, dummy_label=False)
    print(f"\ntraining runs pooled: {len(tr_ok)} (from all movies)", flush=True)
    opts = model_opts.get_opts()
    opts["epochs"] = EPOCHS
    gens = data_generator.create_holdout_generators([f"{TRAIN_DS}/"], train_split=0.85)
    ((x_batch, _y), _) = next(gens[0])
    model, model_inference = architecture.create_standard_model(x_batch.shape[1:], opts)
    if PREDICT_ONLY and weights_path.is_file():
        model_inference.load_weights(str(weights_path))
        print(f"loaded fine-tuned weights <- {weights_path}", flush=True)
    else:
        model_inference.load_weights(WEIGHTS, by_name=True, skip_mismatch=True)
        print(f"fine-tuning from datasets_1to6.h5 for {EPOCHS} epochs ...", flush=True)
        model, model_inference = train.train_model(
            dataset="hcpet_mm",
            generators=gens,
            opts=opts,
            models=(model, model_inference),
            verbose=0,
        )
        try:
            model_inference.save_weights(str(weights_path))  # for predict-only reuse
            print(f"saved model weights -> {weights_path}", flush=True)
        except Exception as exc:
            print(f"  (weight save failed: {exc})", flush=True)

    ho_ok = _build(heldout, EVAL_DS, dummy_label=False)
    sv_ok = _build(salvage, EVAL_DS, dummy_label=True)
    PRED.mkdir(parents=True, exist_ok=True)
    for rid in ho_ok + sv_ok:
        x, _real = data_generator.get_all_subject_data(str(EVAL_DS / f"{rid}.npz"))
        pred, euc = model_inference.predict(x, batch_size=16, verbose=0)
        np.save(PRED / f"pred_{rid}.npy", np.nanmedian(pred, axis=1))  # (n_TR,2) dva
        np.save(PRED / f"euc_{rid}.npy", np.nanmedian(euc, axis=1))  # (n_TR,) confidence
        print(f"  predicted {rid}: {pred.shape[0]} TR", flush=True)
    print(f"\nheld-out GOOD predicted: {len(ho_ok)} | salvage predicted: {len(sv_ok)}", flush=True)
    print("-> run scripts/stageB_validate_mm.py (analysis env)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
