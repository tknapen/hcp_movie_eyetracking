"""Group-median deepMReye fine-tune for one CV fold, then predict its test runs (deepmreye env).

Runs in the pixi ``deepmreye`` env (deepMReye 0.5.0, Keras 3) and never imports hcpet:
everything it reads was written as csv/npy by scripts/build_gm_cv.py.

    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm A --seed 0 --fold 0
    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm pretrained --seed 0 --fold 0
    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm A --fold 0 --steps 200 --tag smoke

Arms (training schedules; the label is always trace A, the in-scanner GOOD median):
  A           Nau et al. 2025: 1 x 5000 steps, lr 2e-6 constant, no dropout, no noise,
              augmentation rotation 5 deg / shift 5 vox / zoom 0.2, batch 8, mixed batches
  B           production schedule: 10 x 1500 steps, lr 2e-5 decay, dropout 0.1, same
              augmentation (conditional; not in CV stage 1)
  pretrained  no fine-tuning: datasets_1to6.h5 as is (prediction-only baseline)

Reads data/generated/gm_cv/{train_runs/seed<s>/fold<k>_all.csv, test_runs/seed<s>/fold<k>.csv}
(fold "all": train_runs/all_all.csv, and every listed run is also predicted).

Writes data/generated/stageB_gm/<trace>_<epi>_<arm>[_<tag>]/seed<s>/fold<k>/ (pretrained:
stageB_gm/pretrained[_<tag>]/seed<s>/fold<k>/): model_inference.weights.h5,
pred/pred_<subj>_<MOVIE>.npy (n_TR, 2 dva), pred/euc_<subj>_<MOVIE>.npy (n_TR,),
batches.log, run.json. dataset_train/ and dataset_eval/ (~91 MB per run) are built under --scratch
(node-local NVMe) and deleted at the end unless --keep-dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

CV = Path("data/generated/gm_cv")
OUT_ROOT = Path("data/generated/stageB_gm")
WEIGHTS = Path("data/generated/deepmreye_weights/datasets_1to6.h5")
# deepMReye reads a whole run npz (~91 MB; npz cannot be memory-mapped) for every sample, so
# from the network share a batch of 8 costs ~0.7 GB of I/O (1.6 s/step measured on
# 2026-12-06). The transient datasets therefore live on node-local NVMe.
SCRATCH = Path(
    os.environ.get("HCPET_GM_SCRATCH", f"/scratch/{os.environ.get('USER', 'hcpet')}/hcpet_gm")
)
NTR = {"MOVIE1": 921, "MOVIE2": 918, "MOVIE3": 915, "MOVIE4": 901}
TRACE = "A"
EPI = "all"
BATCH = 8
ARMS: dict[str, dict[str, Any]] = {
    "A": {
        "epochs": 1,
        "steps": 5000,
        "lr": 2e-6,
        "dropout_rate": 0.0,
        "decay": False,
        "augment": [[5, 5, 5], 5, 0.2],
    },
    "B": {
        "epochs": 10,
        "steps": 1500,
        "lr": 2e-5,
        "dropout_rate": 0.1,
        "decay": True,
        "augment": [[5, 5, 5], 5, 0.2],
    },
    "pretrained": {
        "epochs": 0,
        "steps": 0,
        "lr": 2e-6,
        "dropout_rate": 0.0,
        "decay": False,
        "augment": [0, 0, 0],
    },
}
RUN_COLUMNS = {"subject", "movie", "encoding", "box", "label"}


def load_runs(path: Path) -> list[dict[str, str]]:
    """Rows of a train_runs/test_runs csv; refuses an empty file or missing columns."""
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no runs")
    missing = RUN_COLUMNS - set(rows[0])
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)}")
    return rows


def run_lists(cv: Path, seed: int, fold: str) -> tuple[Path, Path | None]:
    """(train list, test list) for a fold; fold "all" predicts its own training runs."""
    if fold == "all":
        return cv / "train_runs" / "all_all.csv", None
    return (
        cv / "train_runs" / f"seed{seed}" / f"fold{fold}_{EPI}.csv",
        cv / "test_runs" / f"seed{seed}" / f"fold{fold}.csv",
    )


def out_dir(root: Path, arm: str, tag: str, seed: int, fold: str) -> Path:
    name = "pretrained" if arm == "pretrained" else f"{TRACE}_{EPI}_{arm}"
    return root / (name + (f"_{tag}" if tag else "")) / f"seed{seed}" / f"fold{fold}"


def build_one(row: dict[str, str], dsdir: str, dummy_label: bool) -> str | None:
    """Write one deepMReye npz (normalized box + label); returns the run id or None."""
    from deepmreye import preprocess

    rid = f"{row['subject']}_{row['movie']}"
    dst = Path(dsdir) / f"{rid}.npz"
    if dst.is_file():
        return rid
    with Path(row["box"]).open("rb") as fh:
        box = pickle.load(fh)
    nz = float((box != 0).mean())
    if nz < 0.05 or float(np.nanstd(box)) == 0.0:
        print(f"  QC-REJECT {rid}: degenerate box (nonzero_frac={nz:.3f})", flush=True)
        return None
    if dummy_label:
        label = np.full((box.shape[-1], 10, 2), np.nan, dtype=np.float32)
    else:
        label = np.load(row["label"])
    nt = min(box.shape[-1], label.shape[0], NTR[row["movie"]])
    img = preprocess.normalize_img(box[..., :nt])
    tmp = f"_tmp_{rid}"  # atomic: a killed worker never leaves a half-written <rid>.npz
    ids = np.array([[rid] * nt])
    # Labels are already centred on the movie's median path (build_gm_cv.py), so every
    # run of a movie keeps the identical label: center_labels=False.
    preprocess.save_data(tmp, [img], [label[:nt]], [ids], dsdir, center_labels=False)
    (Path(dsdir) / f"{tmp}.npz").rename(dst)
    return rid


def build(rows: list[dict[str, str]], dsdir: Path, *, dummy_label: bool, jobs: int) -> list[Path]:
    """Build every run's npz in parallel (resumable); returns the files that passed QC."""
    dsdir.mkdir(parents=True, exist_ok=True)
    for stale in dsdir.glob("_tmp_*.npz"):
        stale.unlink()
    n = len(rows)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        rids = list(ex.map(build_one, rows, [str(dsdir)] * n, [dummy_label] * n))
    return [dsdir / f"{r}.npz" for r in rids if r is not None]


def snapshot(model: Any) -> dict[str, list[np.ndarray]]:
    """Copy of every weight-bearing layer's weights, keyed by layer name."""
    return {
        layer.name: [w.copy() for w in layer.get_weights()]
        for layer in model.layers
        if layer.get_weights()
    }


def unchanged_layers(model: Any, before: dict[str, list[np.ndarray]]) -> list[str]:
    """Layers whose weights are bit-identical to ``before`` (i.e. never loaded/updated)."""
    return [
        name
        for name, ws in before.items()
        if all(
            np.array_equal(a, b)
            for a, b in zip(ws, model.get_layer(name).get_weights(), strict=True)
        )
    ]


def logged(gen: Iterator, log_path: Path, every: int = 500) -> Iterator:
    """Pass batches through, logging a hash of X for the first 3 and every ``every``-th."""
    with log_path.open("w") as log:
        for i, batch in enumerate(gen):
            if i < 3 or i % every == 0:
                ((x, y),) = batch
                digest = hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]
                log.write(f"{i}\t{digest}\tnan_labels={int(np.isnan(y).sum())}\n")
                log.flush()
            yield batch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", required=True, help="0..4 or all")
    ap.add_argument("--steps", type=int, default=None, help="override steps/epoch (smoke)")
    ap.add_argument("--tag", default="", help="output-dir suffix, e.g. smoke")
    ap.add_argument("--jobs", type=int, default=16, help="parallel npz builders")
    ap.add_argument("--keep-dataset", action="store_true")
    ap.add_argument("--cv-dir", type=Path, default=CV)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--scratch", type=Path, default=SCRATCH, help="node-local dir for the npz")
    args = ap.parse_args(argv)
    arm = dict(ARMS[args.arm])
    if args.steps is not None:
        arm["steps"] = args.steps
    out = out_dir(args.out_root, args.arm, args.tag, args.seed, args.fold)
    out.mkdir(parents=True, exist_ok=True)
    ds = out_dir(args.scratch, args.arm, args.tag, args.seed, args.fold)

    # Build every npz BEFORE TensorFlow is imported: forking worker processes after TF has
    # started its thread pools can deadlock.
    train_csv, test_csv = run_lists(args.cv_dir, args.seed, args.fold)
    test_rows = load_runs(test_csv if test_csv is not None else train_csv)
    eval_files = build(test_rows, ds / "dataset_eval", dummy_label=True, jobs=args.jobs)
    train_files: list[Path] = []
    if arm["steps"] > 0:
        train_rows = load_runs(train_csv)
        held = {r["subject"] for r in test_rows} if test_csv is not None else set()
        if leak := held & {r["subject"] for r in train_rows}:
            raise SystemExit(f"LEAK: held-out subjects in the training list: {sorted(leak)}")
        train_files = build(train_rows, ds / "dataset_train", dummy_label=False, jobs=args.jobs)
        print(f"training runs: {len(train_files)} of {len(train_rows)}", flush=True)

    import keras
    from deepmreye import architecture
    from deepmreye.util import data_generator, model_opts, util

    keras.utils.set_random_seed(args.seed)  # python, numpy (the generators use it), backend
    print(f"arm={args.arm} seed={args.seed} fold={args.fold} {arm} -> {out}", flush=True)
    x0, _ = data_generator.get_all_subject_data(str(eval_files[0]))
    input_shape = x0.shape[1:]

    opts = model_opts.get_opts()
    opts.update(
        lr=arm["lr"],
        dropout_rate=arm["dropout_rate"],
        gaussian_noise=0,
        inner_timesteps=10,  # the pretrained heads are sized for 10 sub-TR slots
        epochs=max(arm["epochs"], 1),
        steps_per_epoch=max(arm["steps"], 1),
    )
    model, model_inference = architecture.create_standard_model(input_shape, opts)
    before = snapshot(model_inference)
    model_inference.load_weights(str(WEIGHTS))  # strict: Keras 3 has no by_name/skip
    if stale := unchanged_layers(model_inference, before):
        raise SystemExit(f"pretrained weights did not load into {stale}")
    print(f"loaded {WEIGHTS.name} into all {len(before)} weight layers", flush=True)

    fit_s = 0.0
    if arm["steps"] > 0:
        loaded = snapshot(model_inference)
        gen = data_generator.data_generator(
            [str(p) for p in train_files],
            BATCH,
            training=True,
            mixed_batches=True,
            augment_list=arm["augment"],
        )
        callbacks = []
        if arm["decay"]:
            callbacks.append(
                util.step_decay_schedule(
                    initial_lr=arm["lr"], decay_factor=0.9, num_epochs=arm["epochs"]
                )
            )
        t0 = time.time()
        model.fit(
            logged(gen, out / "batches.log"),
            steps_per_epoch=arm["steps"],
            epochs=arm["epochs"],
            callbacks=callbacks,
            verbose=2,
        )
        fit_s = time.time() - t0
        print(
            f"fit: {fit_s:.0f} s, {fit_s / (arm['steps'] * arm['epochs']):.3f} s/step", flush=True
        )
        if frozen := unchanged_layers(model_inference, loaded):
            print(f"WARNING: fine-tuning left {len(frozen)} layers unchanged: {frozen}", flush=True)
    model_inference.save_weights(str(out / "model_inference.weights.h5"))

    pred_dir = out / "pred"
    pred_dir.mkdir(exist_ok=True)
    for f in eval_files:
        x, _ = data_generator.get_all_subject_data(str(f))
        pred, euc = model_inference.predict(x, batch_size=16, verbose=0)
        np.save(pred_dir / f"pred_{f.stem}.npy", np.nanmedian(pred, axis=1))  # (n_TR, 2)
        np.save(pred_dir / f"euc_{f.stem}.npy", np.nanmedian(euc, axis=1))  # (n_TR,)
    print(f"predicted {len(eval_files)} runs -> {pred_dir}", flush=True)
    (out / "run.json").write_text(
        json.dumps(
            {
                "arm": args.arm,
                "trace": TRACE,
                "epi": EPI,
                "seed": args.seed,
                "fold": args.fold,
                "settings": arm,
                "n_train": len(train_files),
                "n_pred": len(eval_files),
                "fit_s": fit_s,
                "train_list": str(train_csv),
                "test_list": str(test_csv) if test_csv else "",
            },
            indent=1,
        )
    )
    if not args.keep_dataset:
        for d in ("dataset_train", "dataset_eval"):
            shutil.rmtree(ds / d, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
