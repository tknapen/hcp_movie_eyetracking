"""Re-extract eyeball box from a topup-corrected PA EPI and predict with the PA model (deepmreye env).

For each <SUBJ> <MOVIE> given (PA runs), takes data/generated/topup_test/<SUBJ>_<MOVIE>/movie_corrected.nii.gz,
runs deepMReye extraction on it, and predicts gaze with the trained PA model
(data/generated/stageB_pa/model_inference.weights.h5). Saves the corrected mask + pred_corrected +
euc_corrected next to it. The UNCORRECTED prediction for the same run is read from the PA pipeline
(stageB_pa/pred or re-predicted here). -> scripts/topup_compare.py (analysis env) scores both vs A+.

    pixi run -e deepmreye python scripts/topup_reextract_predict.py <SUBJ> <MOVIE> [<SUBJ> <MOVIE> ...]
"""

import pickle
import sys
from pathlib import Path

import numpy as np
from deepmreye import architecture, preprocess
from deepmreye.util import data_generator, model_opts

PA = Path("data/generated/stageB_pa")
MASK_DIRS = [
    Path(f"data/generated/{d}") for d in ("stageB_all", "stageB_prod", "stageB_qc", "stageB_pa")
]
WEIGHTS = str(PA / "model_inference.weights.h5")


def _load_model():
    opts = model_opts.get_opts()
    gens = data_generator.create_holdout_generators([f"{PA}/dataset_train/"], train_split=0.85)
    ((x_batch, _y), _) = next(gens[0])
    _m, model_inference = architecture.create_standard_model(x_batch.shape[1:], opts)
    model_inference.load_weights(WEIGHTS)
    return model_inference


def _predict(model, box, rid, out_dir):
    nt = box.shape[-1]
    box = preprocess.normalize_img(box)
    preprocess.save_data(
        rid,
        [box],
        [np.full((nt, 10, 2), np.nan)],
        [np.array([[rid] * nt])],
        f"{out_dir}/",
        center_labels=True,
    )
    x, _r = data_generator.get_all_subject_data(str(Path(out_dir) / f"{rid}.npz"))
    pred, euc = model.predict(x, batch_size=16, verbose=0)
    return np.nanmedian(pred, axis=1), np.nanmedian(euc, axis=1)


def _uncorrected_mask(subj, movie):
    base = f"{subj}_7T_tfMRI_{movie}_PA"
    return next((d / f"mask_{base}.p" for d in MASK_DIRS if (d / f"mask_{base}.p").is_file()), None)


def main(argv) -> int:
    pairs = [(argv[i], argv[i + 1]) for i in range(1, len(argv) - 1, 2)]
    masks = preprocess.get_masks()
    (eyemask_small, eyemask_big, dme_template, _m, x_edges, y_edges, z_edges) = masks
    model = _load_model()
    for subj, movie in pairs:
        out = Path(f"data/generated/topup_test/{subj}_{movie}")
        cepi = out / "movie_corrected.nii.gz"
        if not cepi.is_file():
            print(f"  {subj} {movie}: no corrected EPI; skip", flush=True)
            continue
        # re-extract from the corrected EPI
        link = out / f"{subj}_{movie}_corrected.nii.gz"
        if not link.exists():
            link.symlink_to(cepi.resolve())
        print(f"  {subj} {movie}: extracting eyeball box from corrected EPI ...", flush=True)
        preprocess.run_participant(
            str(link), dme_template, eyemask_big, eyemask_small, x_edges, y_edges, z_edges
        )
        cmask = out / f"mask_{subj}_{movie}_corrected.p"
        if not cmask.is_file():
            print(f"  {subj} {movie}: extraction produced no mask; skip", flush=True)
            continue
        with cmask.open("rb") as fh:
            cbox = pickle.load(fh)
        cp, ce = _predict(model, cbox, f"{subj}_{movie}_corr", out)
        np.save(out / "pred_corrected.npy", cp)
        np.save(out / "euc_corrected.npy", ce)
        # uncorrected prediction with the SAME model (apples-to-apples)
        ump = _uncorrected_mask(subj, movie)
        if ump is not None:
            with ump.open("rb") as fh:
                ubox = pickle.load(fh)
            up, u_euc = _predict(model, ubox, f"{subj}_{movie}_unc", out)
            np.save(out / "pred_uncorrected.npy", up)
            np.save(out / "euc_uncorrected.npy", u_euc)
        print(
            f"  {subj} {movie}: corrected+uncorrected predictions saved (euc corr {np.nanmedian(ce):.2f})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
