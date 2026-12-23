"""Stage B production — fine-tune deepMReye on GOOD subjects, predict held-out + salvage.

RUN IN THE deepmreye ENV (standalone):

    pixi run -e deepmreye python scripts/stageB_production.py

The GOOD MOVIE2 subjects (role=train in cohort.csv) are the labeled training set; fine-tunes
ONE model from the OSF pretrained weights, then predicts per-TR gaze for the held-out GOOD
subjects (accuracy vs their own A+) and the **no-EyeLink salvage** subjects (the real target —
can we recover their gaze?). Saves per-subject predicted gaze `pred_<subj>.npy` (n_TR, 2 dva,
+y up) + the predicted-error confidence `euc_<subj>.npy`. Validation vs the offline C̄ is done
by scripts/stageB_validate.py (analysis env).
"""

import csv
import pickle
import sys
from pathlib import Path

import numpy as np
from deepmreye import architecture, preprocess, train
from deepmreye.util import data_generator, model_opts

PROD = Path("data/generated/stageB_prod")
TRAIN_DS, EVAL_DS, PRED = PROD / "dataset_train", PROD / "dataset_eval", PROD / "pred"
WEIGHTS = "data/generated/deepmreye_weights/datasets_1to6.h5"
BASE = "7T_tfMRI_MOVIE2_PA"


def _build(subjects, dsdir: Path, *, dummy_label: bool) -> list[str]:
    dsdir.mkdir(parents=True, exist_ok=True)
    ok = []
    for s in subjects:
        mp = PROD / f"mask_{s}_{BASE}.p"
        if not mp.exists():
            print(f"  no mask for {s}; skip", flush=True)
            continue
        with mp.open("rb") as fh:
            box = pickle.load(fh)
        if dummy_label:
            label = np.full((box.shape[-1], 10, 2), np.nan)
        else:
            lp = PROD / f"{s}_MOVIE2.labels.npy"
            if not lp.exists():
                print(f"  no label for {s}; skip", flush=True)
                continue
            label = np.load(lp)
        nt = min(box.shape[-1], label.shape[0])
        box = preprocess.normalize_img(box[..., :nt])
        ids = np.array([[s] * nt])
        preprocess.save_data(s, [box], [label[:nt]], [ids], f"{dsdir}/", center_labels=True)
        ok.append(s)
    return ok


def main() -> int:
    rows = list(csv.DictReader((PROD / "cohort.csv").open()))
    train_s = [r["subject"] for r in rows if r["role"] == "train"]
    heldout = [r["subject"] for r in rows if r["role"] == "heldout_good"]
    salvage = [r["subject"] for r in rows if r["role"] == "salvage_noeyelink"]

    tr_ok = _build(train_s, TRAIN_DS, dummy_label=False)
    print(f"\ntraining subjects: {len(tr_ok)}", flush=True)
    opts = model_opts.get_opts()
    opts["epochs"] = 25
    gens = data_generator.create_holdout_generators([f"{TRAIN_DS}/"], train_split=0.85)
    ((x_batch, _y), _) = next(gens[0])
    model, model_inference = architecture.create_standard_model(x_batch.shape[1:], opts)
    model_inference.load_weights(WEIGHTS, by_name=True, skip_mismatch=True)
    print("fine-tuning from datasets_1to6.h5 ...", flush=True)
    model, model_inference = train.train_model(
        dataset="hcpet_prod", generators=gens, opts=opts, models=(model, model_inference), verbose=0
    )

    ho_ok = _build(heldout, EVAL_DS, dummy_label=False)
    sv_ok = _build(salvage, EVAL_DS, dummy_label=True)
    PRED.mkdir(parents=True, exist_ok=True)
    for s in ho_ok + sv_ok:
        x, _real = data_generator.get_all_subject_data(str(EVAL_DS / f"{s}.npz"))
        pred, euc = model_inference.predict(x, batch_size=16, verbose=0)
        np.save(PRED / f"pred_{s}.npy", np.nanmedian(pred, axis=1))  # (n_TR, 2) dva
        np.save(PRED / f"euc_{s}.npy", np.nanmedian(euc, axis=1))  # (n_TR,) confidence
        print(f"  predicted {s}: {pred.shape[0]} TR", flush=True)
    print(f"\nheld-out GOOD predicted: {len(ho_ok)}  | salvage predicted: {len(sv_ok)}", flush=True)
    print(
        "-> run scripts/stageB_validate.py (analysis env) to score vs the offline C-bar", flush=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
