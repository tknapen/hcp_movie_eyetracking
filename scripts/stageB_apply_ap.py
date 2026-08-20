"""Apply the trained AP-only deepMReye model to ALL no-EyeLink AP runs (deepmreye env).

Predict-only (no training): rebuilds the AP architecture and loads the saved weights
data/generated/stageB_ap/model_inference.weights.h5, then predicts per-TR gaze for every no-EyeLink
MOVIE1/MOVIE4 run that has an eyeball mask (list in salvage_all_ap_bases.txt). Mask-QC gated,
resumable (skips already-predicted). Saves pred_<subj>_<movie>.npy + euc_<subj>_<movie>.npy to
data/generated/salvage_ap/pred/. Re-run as more masks arrive. Then scripts/dash_salvage_apply.py
(analysis env) euc-gates and builds the coverage dashboard + salvaged traces.

    pixi run -e deepmreye python scripts/stageB_apply_ap.py
"""

import pickle
from pathlib import Path

import numpy as np
from deepmreye import architecture, preprocess
from deepmreye.util import data_generator, model_opts

AP = Path("data/generated/stageB_ap")
OUT = Path("data/generated/salvage_ap")
EVAL, PRED = OUT / "dataset_eval", OUT / "pred"
MASK_DIRS = [
    Path(f"data/generated/{d}")
    for d in ("stageB_all", "stageB_prod", "stageB_qc", "stageB_smoke", "stageB_ap")
]
NTR = {"MOVIE1": 921, "MOVIE4": 901}
WEIGHTS = str(AP / "model_inference.weights.h5")
BASES = Path("data/generated/salvage_all_ap_bases.txt")


def _mask(base):
    return next((d / f"mask_{base}.p" for d in MASK_DIRS if (d / f"mask_{base}.p").is_file()), None)


def main() -> int:
    bases = [b.strip() for b in BASES.read_text().splitlines() if b.strip()]
    EVAL.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    opts = model_opts.get_opts()
    # rebuild the exact architecture from the training-set shape, then load saved weights
    gens = data_generator.create_holdout_generators([f"{AP}/dataset_train/"], train_split=0.85)
    ((x_batch, _y), _) = next(gens[0])
    _model, model_inference = architecture.create_standard_model(x_batch.shape[1:], opts)
    model_inference.load_weights(WEIGHTS)
    print(f"loaded AP model; {len(bases)} candidate no-EyeLink AP runs", flush=True)
    done = skip = predicted = 0
    for base in bases:
        parts = base.split("_")
        subj = parts[0]
        movie = next(p for p in parts if p.startswith("MOVIE"))
        rid = f"{subj}_{movie}"
        if (PRED / f"pred_{rid}.npy").exists():
            done += 1
            continue
        mp = _mask(base)
        if mp is None:
            skip += 1
            continue
        with mp.open("rb") as fh:
            box = pickle.load(fh)
        nz = float((box != 0).mean())
        if nz < 0.05 or float(np.nanstd(box)) == 0.0:
            print(f"  QC-REJECT {base} (nonzero_frac={nz:.3f})", flush=True)
            skip += 1
            continue
        nt = min(box.shape[-1], NTR[movie])
        box = preprocess.normalize_img(box[..., :nt])
        label = np.full((nt, 10, 2), np.nan)
        ids = np.array([[rid] * nt])
        preprocess.save_data(rid, [box], [label], [ids], f"{EVAL}/", center_labels=True)
        x, _r = data_generator.get_all_subject_data(str(EVAL / f"{rid}.npz"))
        pred, euc = model_inference.predict(x, batch_size=16, verbose=0)
        np.save(PRED / f"pred_{rid}.npy", np.nanmedian(pred, axis=1))
        np.save(PRED / f"euc_{rid}.npy", np.nanmedian(euc, axis=1))
        predicted += 1
        done += 1
        if predicted % 20 == 0:
            print(f"  predicted {predicted} so far ...", flush=True)
    print(
        f"done: {done} covered ({predicted} newly predicted), {skip} skipped (no mask / QC-reject)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
