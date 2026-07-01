"""Stage B GO/NO-GO #2 — deepMReye leave-one-subject-out training (smoke / fine-tune).

RUN IN THE deepmreye ENV (standalone; imports deepmreye, not hcpet):

    # fine-tune from a pretrained model (recommended; deepMReye is meant to be fine-tuned):
    pixi run -e deepmreye python scripts/stageB_train.py \
        --pretrained data/generated/deepmreye_weights/datasets_1to6.h5
    # ...or train from scratch (underpowered for a small cohort):
    pixi run -e deepmreye python scripts/stageB_train.py

Pairs each GOOD subject's deepMReye eyeball box (``mask_*.p`` from stageB_preprocess) with
its in-scanner-EyeLink label tensor (``<sub>_<movie>.labels.npy`` from stageB_prep_labels),
assembles a per-subject ``.npz`` (``preprocess.save_data``), and trains leave-one-subject-out
(``create_cv_generators`` with ``num_cvs = n_subjects``). With ``--pretrained`` the model is
initialised from the OSF weights and **fine-tuned**. The held-out subject's predicted gaze is
scored against its own EyeLink (r, median Euclidean error). Smoke target: held-out
r > ~0.6 / EE < ~4 deg (docs/stageB_plan.md, configs/deepmreye.yaml).
"""

import argparse
import gc
import pickle
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from deepmreye import architecture, preprocess, train
from deepmreye.util import data_generator, model_opts

SMOKE = Path("data/generated/stageB_smoke")
DATASET = SMOKE / "dataset"


def _movie(base: str) -> str:
    return next(t for t in base.split("_") if t.startswith("MOVIE"))


def build_dataset() -> list[str]:
    DATASET.mkdir(parents=True, exist_ok=True)
    subjects = []
    for mp in sorted(SMOKE.glob("mask_*.p")):
        base = mp.name[len("mask_") : -2]  # e.g. 100610_7T_tfMRI_MOVIE2_PA
        subj = base.split("_")[0]
        label_p = SMOKE / f"{subj}_{_movie(base)}.labels.npy"
        if not label_p.exists():
            print(f"  no label for {base}; skip", flush=True)
            continue
        with mp.open("rb") as fh:
            box = pickle.load(fh)  # (X,Y,Z,t)
        label = np.load(label_p)  # (n_TR,10,2)
        nt = min(box.shape[-1], label.shape[0])
        box = preprocess.normalize_img(box[..., :nt])
        # participant_ids: a (1, n_TR) 2-D id array (save_data does concatenate(axis=1).T)
        ids = np.array([[base] * nt])
        preprocess.save_data(subj, [box], [label[:nt]], [ids], f"{DATASET}/", center_labels=True)
        subjects.append(subj)
        print(f"  dataset += {subj} ({base}) box{box.shape} label{label[:nt].shape}", flush=True)
    return subjects


def _init_from_pretrained(fold, opts, pretrained: Path):
    """Build the standard model and load the pretrained OSF weights into it (fine-tune init).

    The eyeball-box input shape comes from the fold's training generator; consuming one batch
    is harmless (the generator is infinite). Weights load by-name with skip_mismatch so a
    head/opts difference degrades gracefully instead of crashing.
    """
    ((x_batch, _y), _) = next(fold[0])
    model, model_inference = architecture.create_standard_model(x_batch.shape[1:], opts)
    model_inference.load_weights(str(pretrained), by_name=True, skip_mismatch=True)
    return model, model_inference


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", type=Path, default=None, help="OSF .h5 to fine-tune from")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    if args.pretrained and not args.pretrained.is_file():
        print(f"pretrained weights not found: {args.pretrained}")
        return 2

    subjects = build_dataset()
    n = len(subjects)
    mode = f"fine-tune from {args.pretrained.name}" if args.pretrained else "from scratch"
    print(f"\n{n} subjects: {subjects}  | {mode}", flush=True)
    if n < 3:
        print("need >=3 subjects for LSO")
        return 1
    opts = model_opts.get_opts()
    opts["epochs"] = args.epochs
    opts["steps_per_epoch"] = 250
    # create_cv_generators returns ONE 8-tuple fold-bundle per CV; num_cvs=n => leave-one-
    # subject-out. Train a model per fold and score its held-out subject.
    folds = data_generator.create_cv_generators(f"{DATASET}/", num_cvs=n)
    print(f"\n=== GO/NO-GO #2 ({mode}): leave-one-subject-out over {len(folds)} folds ===", flush=True)
    for i, fold in enumerate(folds):
        held_out = fold[3]  # single_testing_names
        # fine-tune: pass a pretrained-initialised model into train_model via `models=`.
        models = _init_from_pretrained(fold, opts, args.pretrained) if args.pretrained else None
        # train_model -> (model, model_inference); evaluate_model needs the INFERENCE model
        # (it does model.predict(X) -> (pred_gaze, predicted_error)).
        _model, model_inference = train.train_model(
            dataset="hcpet_smoke", generators=fold, opts=opts, models=models, verbose=0
        )
        _evaluation, scores = train.evaluate_model(
            "hcpet_smoke", model_inference, fold, verbose=1
        )
        print(f"\n--- fold {i + 1}/{len(folds)} held-out {held_out} ---", flush=True)
        print(scores, flush=True)
        # release GPU memory between folds (sequential model builds otherwise OOM)
        del model_inference, _model
        tf.keras.backend.clear_session()
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
