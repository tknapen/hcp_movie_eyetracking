"""Group-median deepMReye fine-tune for one CV fold, then predict its test runs (deepmreye env).

Runs in the pixi ``deepmreye`` env (deepMReye 0.5.0, Keras 3) and never imports hcpet:
everything it reads was written as csv/npy by scripts/build_gm_cv.py.

    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm A --seed 0 --fold 0
    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm pretrained --seed 0 --fold 0
    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm R --seed 0 --fold 0
    pixi run -e deepmreye python scripts/stageB_gm_train.py --arm A --fold 0 --steps 200 --tag smoke

Arms (training schedules; the label is always trace A, the in-scanner GOOD median):
  A           Nau et al. 2025: 1 x 5000 steps, lr 2e-6 constant, no dropout, no noise,
              augmentation rotation 5 deg / shift 5 vox / zoom 0.2, batch 8, mixed batches
              (CV stage 1)
  R           the recommended regime (docs/superpowers/plans/2026-12-06-gm-training-regime.md,
              PI-approved 2026-12-06): y output negated at init; 10 x 2000 steps; lr 2e-5 peak,
              500-step linear warm-up, per-step cosine decay to 0; dropout 0.1; weight EMA 0.999;
              same augmentation; in-RAM sampler; inner-validation learning curve with the best
              checkpoint kept; per-axis calibration fitted on the inner-validation subjects
  B           production schedule: 10 x 1500 steps, lr 2e-5 poly decay, dropout 0.1
  pretrained  no fine-tuning: datasets_1to6.h5 as is (prediction-only baseline)

Every arm setting can be overridden (--lr, --epochs, --steps, --flip-y/--no-flip-y,
--inner/--no-inner, --loader, --ema, --dropout); overrides need a --tag, so a tagged
directory never masquerades as the arm itself.

Inner validation (--inner; arm R's default) trains on gm_cv/inner/seed<s>/fold<k>/train.csv,
whose labels are the GOOD median WITHOUT the outer test and the inner-validation subjects,
and scores inner/.../val.csv (those subjects' GOOD runs vs their own gaze) after every epoch.
The outer test runs are only predicted, never used to choose anything.

Writes data/generated/stageB_gm/<trace>_<epi>_<arm>[_<tag>]/seed<s>/fold<k>/ (pretrained:
stageB_gm/pretrained[_<tag>]/seed<s>/fold<k>/): model_inference.weights.h5,
pred/pred_<subj>_<MOVIE>.npy (n_TR, 2 dva), pred/euc_<subj>_<MOVIE>.npy (n_TR,),
pred_cal/ (calibrated, inner mode), pred_val/ (inner-validation runs), val_curve.json,
loss.tsv, batches.log, run.json. The npz loader builds dataset_train/ and dataset_eval/ (~91 MB
per run) under --scratch (node-local NVMe) and deletes them unless --keep-dataset; the RAM
loader holds the normalized runs in memory (~58 GB per fold) and writes nothing there.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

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
SUBTR = 10  # deepMReye inner_timesteps; the pretrained heads are sized for 10 sub-TR slots
_BASE: dict[str, Any] = {
    "warmup": 0,
    "schedule": "constant",
    "flip_y": False,
    "ema": 0.0,
    "inner": False,
    "loader": "npz",
}
ARMS: dict[str, dict[str, Any]] = {
    "A": _BASE
    | {
        "epochs": 1,
        "steps": 5000,
        "lr": 2e-6,
        "dropout_rate": 0.0,
        "decay": False,
        "augment": [[5, 5, 5], 5, 0.2],
    },
    "R": {
        "epochs": 10,
        "steps": 2000,
        "lr": 2e-5,
        "warmup": 500,
        "schedule": "cosine",
        "dropout_rate": 0.1,
        "decay": False,
        "augment": [[5, 5, 5], 5, 0.2],
        "flip_y": True,
        "ema": 0.999,
        "inner": True,
        "loader": "ram",
    },
    "B": _BASE
    | {
        "epochs": 10,
        "steps": 1500,
        "lr": 2e-5,
        "dropout_rate": 0.1,
        "decay": True,
        "augment": [[5, 5, 5], 5, 0.2],
    },
    "pretrained": _BASE
    | {
        "epochs": 0,
        "steps": 0,
        "lr": 2e-6,
        "dropout_rate": 0.0,
        "decay": False,
        "augment": [0, 0, 0],
    },
}
RUN_COLUMNS = {"subject", "movie", "encoding", "box", "label"}
VAL_COLUMNS = RUN_COLUMNS | {"own", "null", "content"}


def load_runs(path: Path, columns: set[str] = RUN_COLUMNS) -> list[dict[str, str]]:
    """Rows of a train_runs/test_runs csv; refuses an empty file or missing columns."""
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no runs")
    missing = columns - set(rows[0])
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


def inner_lists(cv: Path, seed: int, fold: str) -> tuple[Path, Path]:
    """(inner train list, inner validation list) of an outer fold (build_gm_cv.py)."""
    if fold == "all":
        raise SystemExit("inner validation needs an outer fold (0..4), not 'all'")
    d = cv / "inner" / f"seed{seed}" / f"fold{fold}"
    return d / "train.csv", d / "val.csv"


def out_dir(root: Path, arm: str, tag: str, seed: int, fold: str) -> Path:
    name = "pretrained" if arm == "pretrained" else f"{TRACE}_{EPI}_{arm}"
    return root / (name + (f"_{tag}" if tag else "")) / f"seed{seed}" / f"fold{fold}"


# Settings every arm shares unless a flag overrides them (stage 2d, per-encoding check).
RUN_DEFAULTS: dict[str, Any] = {"train_encoding": None, "select": "all", "init_weights": None}


def resolve_arm(arm: str, overrides: dict[str, Any]) -> dict[str, Any]:
    """The arm's settings with the non-None ``overrides`` applied."""
    out = RUN_DEFAULTS | dict(ARMS[arm])
    out.update({k: v for k, v in overrides.items() if v is not None})
    return out


def select_key(select: str) -> str:
    """The val_scores() key whose maximum picks the best inner-validation checkpoint."""
    if select not in ("all", "AP", "PA"):
        raise ValueError(f"select must be all, AP or PA, not {select!r}")
    return "r_own" if select == "all" else f"r_own_{select}"


# ------------------------------------------------------------------ data: npz (stage 1)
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
        label = np.full((box.shape[-1], SUBTR, 2), np.nan, dtype=np.float32)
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


# ------------------------------------------------------------------ data: RAM (stage 2)
def load_one(row: dict[str, str], with_label: bool) -> tuple[str, np.ndarray, np.ndarray] | None:
    """One run as deepMReye would store it: X ``[n_TR, x, y, z]`` float32 (normalize_img,
    time first, exactly save_data's ``data_<i>``) and y ``[n_TR, 10, 2]`` float32."""
    from deepmreye import preprocess

    rid = f"{row['subject']}_{row['movie']}"
    with Path(row["box"]).open("rb") as fh:
        box = pickle.load(fh)
    nz = float((box != 0).mean())
    if nz < 0.05 or float(np.nanstd(box)) == 0.0:
        print(f"  QC-REJECT {rid}: degenerate box (nonzero_frac={nz:.3f})", flush=True)
        return None
    label = (
        np.load(row["label"]).astype(np.float32)
        if with_label
        else np.full((box.shape[-1], SUBTR, 2), np.nan, dtype=np.float32)
    )
    nt = min(box.shape[-1], label.shape[0], NTR[row["movie"]])
    img = preprocess.normalize_img(box[..., :nt])
    x = np.ascontiguousarray(np.transpose(img, (3, 0, 1, 2)), dtype=np.float32)
    return rid, x, label[:nt]


def load_all(
    rows: list[dict[str, str]], *, with_label: bool, jobs: int
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``{run id: (X, y)}`` for every run that passes QC, loaded in parallel processes."""
    n = len(rows)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        got = list(ex.map(load_one, rows, [with_label] * n, chunksize=1))
    return {r[0]: (r[1], r[2]) for r in got if r is not None}


def nonan_indices(y: np.ndarray) -> np.ndarray:
    """TRs whose label is finite in every sub-TR slot (deepMReye's get_nonan_indices)."""
    return np.flatnonzero(~np.isnan(y).any(axis=(1, 2)))


class RamSampler:
    """deepMReye's mixed-batch sampler over in-RAM runs, with a prefetching worker thread.

    Each sample draws a run uniformly, then one of its finite-label TRs uniformly (as
    ``data_generator(mixed_batches=True, training=True)``), and the batch is augmented by
    ``augment`` (deepMReye's ``util.augment_input``) in the worker. Yields ``((X, y),)``
    with X ``[batch, x, y, z, 1]``: the tuple Keras needs when the loss is added inside the
    model. One worker keeps the batch order reproducible from ``seed``.
    """

    def __init__(
        self,
        xs: list[np.ndarray],
        ys: list[np.ndarray],
        batch: int,
        *,
        seed: int,
        augment: Callable[[np.ndarray], np.ndarray] | None = None,
        prefetch: int = 16,
    ) -> None:
        if len(xs) != len(ys) or not xs:
            raise ValueError("need one label array per run, and at least one run")
        keep = [i for i, y in enumerate(ys) if nonan_indices(y).size]
        self.xs = [xs[i] for i in keep]
        self.ys = [ys[i] for i in keep]
        self.idx = [nonan_indices(y) for y in self.ys]
        self.batch = batch
        self.rng = np.random.default_rng(seed)
        self.augment = augment
        self.q: queue.Queue = queue.Queue(maxsize=prefetch)
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None

    def draw(self) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        runs = self.rng.integers(0, len(self.xs), size=self.batch)
        picks = [(int(r), int(self.rng.choice(self.idx[r]))) for r in runs]
        x = np.stack([self.xs[r][t] for r, t in picks])[..., np.newaxis]
        y = np.stack([self.ys[r][t] for r, t in picks])
        if self.augment is not None:
            x = self.augment(x)
        return x, y, picks

    def _work(self) -> None:
        while not self.stop.is_set():
            try:
                item: Any = ((*self.draw()[:2],),)
            except BaseException as e:
                item = e
            while not self.stop.is_set():
                try:
                    self.q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue
            if isinstance(item, BaseException):
                return

    def __iter__(self) -> Iterator:
        """Batches until ``close()``; an error in the worker is raised here, not swallowed."""
        if self.thread is None:
            self.thread = threading.Thread(target=self._work, daemon=True)
            self.thread.start()
        while not self.stop.is_set():
            try:
                item = self.q.get(timeout=1.0)
            except queue.Empty:
                continue
            if isinstance(item, BaseException):
                raise RuntimeError("RamSampler worker failed") from item
            yield item

    def close(self) -> None:
        self.stop.set()


# ------------------------------------------------------------------ model surgery
def flip_y_output(kernel: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Negate the y unit of a ``Dense(2)`` gaze output: the layer then predicts -y."""
    if kernel.shape[-1] != 2 or bias.shape != (2,):
        raise ValueError(f"not a 2-unit output layer: {kernel.shape}, {bias.shape}")
    k, b = kernel.copy(), bias.copy()
    k[..., 1] *= -1
    b[1] *= -1
    return k, b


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


# ------------------------------------------------------------------ inner-validation scores
def _r(a: np.ndarray, b: np.ndarray, m: np.ndarray, min_n: int) -> float:
    ok = m & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _fz(v: list[float]) -> float:
    a = np.array([x for x in v if np.isfinite(x)])
    return (
        float(np.tanh(np.mean(np.arctanh(np.clip(a, -0.999999, 0.999999))))) if a.size else np.nan
    )


def val_scores(
    items: list[dict[str, Any]], preds: dict[str, np.ndarray], *, min_n: int = 100
) -> dict[str, float]:
    """Inner-validation scores, for all runs and per encoding. ``r_own`` and ``r_null`` are
    computed as the outer scorer does (r per axis, mean of x and y, Fisher-z mean per
    subject, median over subjects); ``r_null`` uses the inner median as the prediction.
    ``gain`` is the median over subjects of (Fisher-z mean r - Fisher-z mean null r), which
    is close to, but not identical with, the outer scorer's per-run mean difference.
    ``amp_x``/``amp_y``: SD of the prediction over SD of the inner median (median over runs).

    ``items``: per run ``rid, subject, encoding, own [n,2], null [n,2], content [n] bool``.
    """
    per: dict[str, dict[str, list[float]]] = {"all": {}, "AP": {}, "PA": {}}
    nul: dict[str, dict[str, list[float]]] = {"all": {}, "AP": {}, "PA": {}}
    amp: list[tuple[float, float]] = []
    for it in items:
        p = preds.get(it["rid"])
        if p is None:
            continue
        n = min(len(p), len(it["own"]), len(it["null"]), len(it["content"]))
        p, own, null, m = p[:n], it["own"][:n], it["null"][:n], it["content"][:n].astype(bool)
        r = float(np.mean([_r(p[:, a], own[:, a], m, min_n) for a in (0, 1)]))
        r0 = float(np.mean([_r(null[:, a], own[:, a], m, min_n) for a in (0, 1)]))
        for enc in ("all", it["encoding"]):
            per[enc].setdefault(it["subject"], []).append(r)
            nul[enc].setdefault(it["subject"], []).append(r0)
        ok = m & np.isfinite(p).all(1) & np.isfinite(null).all(1)
        if ok.sum() >= min_n:
            sd0 = np.std(null[ok], axis=0)
            amp.append(tuple(np.std(p[ok], axis=0) / np.where(sd0 > 0, sd0, np.nan)))
    out: dict[str, float] = {}
    for enc in ("all", "AP", "PA"):
        sfx = "" if enc == "all" else f"_{enc}"
        subj = {s: _fz(v) for s, v in per[enc].items()}
        subj0 = {s: _fz(v) for s, v in nul[enc].items()}
        out[f"r_own{sfx}"] = float(np.nanmedian(list(subj.values()))) if subj else float("nan")
        out[f"r_null{sfx}"] = float(np.nanmedian(list(subj0.values()))) if subj0 else float("nan")
        diffs = [subj[s] - subj0[s] for s in subj if np.isfinite(subj[s]) and np.isfinite(subj0[s])]
        out[f"gain{sfx}"] = float(np.median(diffs)) if diffs else float("nan")
        out[f"n_subjects{sfx}"] = float(len(subj))
    a = np.array(amp) if amp else np.full((1, 2), np.nan)
    out["amp_x"], out["amp_y"] = (float(v) for v in np.nanmedian(a, axis=0))
    return out


def fit_calibration(
    items: list[dict[str, Any]], preds: dict[str, np.ndarray]
) -> dict[str, list[float]]:
    """Per-axis gain that restores own-gaze amplitude, fitted on the inner-validation runs'
    content TRs (each run median-centred first; own gaze is run-centred, so there is no
    offset to learn). ``slope`` = SD(own) / SD(pred), pooled: the spec's amplitude
    calibration (regime plan §3). A positive gain never changes r. ``slope_ols`` is the
    least-squares slope r * SD(own) / SD(pred), the gain with the least dva error, recorded
    for reference. Uses no outer-test data."""
    px: list[list[np.ndarray]] = [[], []]
    ox: list[list[np.ndarray]] = [[], []]
    for it in items:
        p = preds.get(it["rid"])
        if p is None:
            continue
        n = min(len(p), len(it["own"]), len(it["content"]))
        p, own, m = p[:n], it["own"][:n], it["content"][:n].astype(bool)
        ok = m & np.isfinite(p).all(1) & np.isfinite(own).all(1)
        if ok.sum() < 2:
            continue
        for a in (0, 1):
            px[a].append(p[ok, a] - np.median(p[ok, a]))
            ox[a].append(own[ok, a] - np.median(own[ok, a]))
    slope, slope_ols = [], []
    for a in (0, 1):
        if not px[a]:
            slope.append(1.0)
            slope_ols.append(float("nan"))
            continue
        x, y = np.concatenate(px[a]), np.concatenate(ox[a])
        xc, yc = x - x.mean(), y - y.mean()
        slope.append(float(np.std(y) / np.std(x)) if np.std(x) > 0 else 1.0)
        slope_ols.append(float(np.dot(xc, yc) / np.dot(xc, xc)) if np.dot(xc, xc) > 0 else np.nan)
    return {"slope": slope, "slope_ols": slope_ols}


def apply_calibration(pred: np.ndarray, cal: dict[str, list[float]]) -> np.ndarray:
    """Scale each axis about the run's median by ``cal["slope"]``."""
    med = np.nanmedian(pred, axis=0)
    return med + np.asarray(cal["slope"]) * (pred - med)


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", required=True, help="0..4 or all")
    ap.add_argument("--steps", type=int, default=None, help="override steps per epoch")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs")
    ap.add_argument("--lr", type=float, default=None, help="override the (peak) learning rate")
    ap.add_argument("--dropout", type=float, default=None, help="override dropout_rate")
    ap.add_argument("--ema", type=float, default=None, help="weight-EMA momentum (0 = off)")
    ap.add_argument("--flip-y", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--inner", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--loader", choices=("npz", "ram"), default=None)
    ap.add_argument(
        "--train-encoding",
        choices=("AP", "PA"),
        default=None,
        help="train on this phase-encoding's runs only (the validation keeps both)",
    )
    ap.add_argument(
        "--select",
        choices=("all", "AP", "PA"),
        default=None,
        help="inner-validation score that picks the best checkpoint (default: all runs)",
    )
    ap.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="start from these model_inference weights instead of pretrained datasets_1to6 "
        "(e.g. a trained R checkpoint; needs --no-flip-y, the y sign is already ours)",
    )
    ap.add_argument("--tag", default="", help="output-dir suffix, e.g. smoke")
    ap.add_argument("--jobs", type=int, default=16, help="parallel npz builders / RAM loaders")
    ap.add_argument("--keep-dataset", action="store_true")
    ap.add_argument("--cv-dir", type=Path, default=CV)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--scratch", type=Path, default=SCRATCH, help="node-local dir for the npz")
    args = ap.parse_args(argv)
    overrides = {
        "steps": args.steps,
        "epochs": args.epochs,
        "lr": args.lr,
        "dropout_rate": args.dropout,
        "ema": args.ema,
        "flip_y": args.flip_y,
        "inner": args.inner,
        "loader": args.loader,
        "train_encoding": args.train_encoding,
        "select": args.select,
        "init_weights": str(args.init_weights) if args.init_weights else None,
    }
    if any(v is not None for v in overrides.values()) and not args.tag:
        raise SystemExit("overriding an arm's settings needs a --tag")
    arm = resolve_arm(args.arm, overrides)
    if arm["ema"] and arm["loader"] != "ram":
        raise SystemExit("EMA and inner validation are implemented for --loader ram only")
    if arm["inner"] and arm["loader"] != "ram":
        raise SystemExit("inner validation needs --loader ram")
    if arm["select"] != "all" and not arm["inner"]:
        raise SystemExit("--select needs inner validation")
    if arm["init_weights"] and arm["flip_y"]:
        raise SystemExit(
            "--init-weights starts from a model already in our y convention: pass --no-flip-y"
        )
    if arm["init_weights"] and not Path(arm["init_weights"]).is_file():
        raise SystemExit(f"--init-weights: no such file {arm['init_weights']}")
    out = out_dir(args.out_root, args.arm, args.tag, args.seed, args.fold)
    out.mkdir(parents=True, exist_ok=True)
    ds = out_dir(args.scratch, args.arm, args.tag, args.seed, args.fold)
    total_steps = arm["steps"] * arm["epochs"]

    # Load or build every run BEFORE TensorFlow is imported: forking worker processes after
    # TF has started its thread pools can deadlock.
    train_csv, test_csv = run_lists(args.cv_dir, args.seed, args.fold)
    val_csv = None
    if arm["inner"]:
        train_csv, val_csv = inner_lists(args.cv_dir, args.seed, args.fold)
    test_rows = load_runs(test_csv if test_csv is not None else train_csv)
    held = {r["subject"] for r in test_rows} if test_csv is not None else set()
    train_rows = load_runs(train_csv) if arm["steps"] > 0 else []
    if arm["train_encoding"]:
        n_all = len(train_rows)
        train_rows = [r for r in train_rows if r["encoding"] == arm["train_encoding"]]
        if arm["steps"] > 0 and not train_rows:
            raise SystemExit(f"no {arm['train_encoding']} runs in {train_csv}")
        print(f"training on {arm['train_encoding']} runs only: {len(train_rows)} of {n_all}")
    val_rows = load_runs(val_csv, VAL_COLUMNS) if val_csv is not None else []
    if leak := held & {r["subject"] for r in train_rows + val_rows}:
        raise SystemExit(
            f"LEAK: outer-test subjects in the training/validation lists: {sorted(leak)}"
        )
    if leak := {r["subject"] for r in val_rows} & {r["subject"] for r in train_rows}:
        raise SystemExit(
            f"LEAK: inner-validation subjects in the inner training list: {sorted(leak)}"
        )

    t_load = time.time()
    eval_files: list[Path] = []
    train_files: list[Path] = []
    ram_test: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ram_train: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ram_val: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if arm["loader"] == "ram":
        ram_test = load_all(test_rows, with_label=False, jobs=args.jobs)
        if val_rows:
            ram_val = load_all(val_rows, with_label=False, jobs=args.jobs)
        if train_rows:
            ram_train = load_all(train_rows, with_label=True, jobs=args.jobs)
            print(f"training runs: {len(ram_train)} of {len(train_rows)} (in RAM)", flush=True)
        gb = sum(x.nbytes for d in (ram_test, ram_val, ram_train) for x, _ in d.values()) / 1e9
        print(
            f"loaded {len(ram_test) + len(ram_val) + len(ram_train)} runs into RAM "
            f"({gb:.1f} GB) in {time.time() - t_load:.0f} s",
            flush=True,
        )
    else:
        eval_files = build(test_rows, ds / "dataset_eval", dummy_label=True, jobs=args.jobs)
        if train_rows:
            train_files = build(train_rows, ds / "dataset_train", dummy_label=False, jobs=args.jobs)
            print(f"training runs: {len(train_files)} of {len(train_rows)}", flush=True)

    import keras
    from deepmreye import architecture
    from deepmreye.util import data_generator, model_opts, util

    keras.utils.set_random_seed(args.seed)  # python, numpy (the generators use it), backend
    print(f"arm={args.arm} seed={args.seed} fold={args.fold} {arm} -> {out}", flush=True)
    if arm["loader"] == "ram":
        input_shape = (*next(iter(ram_test.values()))[0].shape[1:], 1)
    else:
        x0, _ = data_generator.get_all_subject_data(str(eval_files[0]))
        input_shape = x0.shape[1:]

    opts = model_opts.get_opts()
    opts.update(
        lr=arm["lr"],
        dropout_rate=arm["dropout_rate"],
        gaussian_noise=0,
        inner_timesteps=SUBTR,
        epochs=max(arm["epochs"], 1),
        steps_per_epoch=max(arm["steps"], 1),
    )
    model, model_inference = architecture.create_standard_model(input_shape, opts)
    before = snapshot(model_inference)
    init = Path(arm["init_weights"]) if arm["init_weights"] else WEIGHTS
    model_inference.load_weights(str(init))  # strict: Keras 3 has no by_name/skip
    if stale := unchanged_layers(model_inference, before):
        raise SystemExit(f"initial weights did not load into {stale}")
    print(f"loaded {init} into all {len(before)} weight layers", flush=True)

    def predict(x: np.ndarray, bs: int = 128) -> tuple[np.ndarray, np.ndarray]:
        # Zero-pad to whole batches: every run length would otherwise leave a differently
        # shaped last batch, and XLA recompiles (~25 s) for each new shape. GroupNormalization
        # works per sample, so the padding cannot change the real samples' outputs.
        n = len(x)
        if pad := (-n) % bs:
            x = np.concatenate([x, np.zeros((pad, *x.shape[1:]), x.dtype)])
        pred, euc = model_inference.predict(x[..., np.newaxis], batch_size=bs, verbose=0)
        return np.nanmedian(pred[:n], axis=1), np.nanmedian(euc[:n], axis=1)

    if arm["flip_y"]:
        heads = [
            lay
            for lay in model_inference.layers
            if isinstance(lay, keras.layers.Dense) and lay.units == 2
        ]
        if len(heads) != SUBTR:
            raise SystemExit(f"expected {SUBTR} Dense(2) gaze heads, found {len(heads)}")
        probe = (
            next(iter(ram_test.values()))[0][:16]
            if ram_test
            else data_generator.get_all_subject_data(str(eval_files[0]))[0][:16, ..., 0]
        )
        p0 = predict(probe)[0]
        for lay in heads:
            lay.set_weights(list(flip_y_output(*lay.get_weights())))
        p1 = predict(probe)[0]
        if not (
            np.allclose(p1[:, 0], p0[:, 0], atol=1e-4)
            and np.allclose(p1[:, 1], -p0[:, 1], atol=1e-4)
        ):
            raise SystemExit("y flip self-check failed")
        print(f"y output negated in {len(heads)} heads (self-check passed)", flush=True)

    val_items: list[dict[str, Any]] = []
    for r in val_rows:
        rid = f"{r['subject']}_{r['movie']}"
        if rid in ram_val:
            val_items.append(
                {
                    "rid": rid,
                    "subject": r["subject"],
                    "encoding": r["encoding"],
                    "own": np.load(r["own"]),
                    "null": np.load(r["null"]),
                    "content": np.load(r["content"]),
                }
            )
    curve: list[dict[str, float]] = []
    best: dict[str, Any] = {"r": -np.inf, "step": -1, "preds": {}}
    best_path = ds / "best.weights.h5"
    best_path.unlink(missing_ok=True)  # never restore a checkpoint left by an earlier run

    def evaluate(step: int, tag: str) -> None:
        t_eval = time.time()
        preds = {rid: predict(x)[0] for rid, (x, _) in ram_val.items()}
        sc = val_scores(val_items, preds) | {"step": float(step)}
        curve.append(sc)
        (out / "val_curve.json").write_text(json.dumps(curve, indent=1))
        line = (
            f"val step {step:>6d} ({tag}): r_own {sc['r_own']:.3f} [AP {sc['r_own_AP']:.3f} PA "
            f"{sc['r_own_PA']:.3f}] null {sc['r_null']:.3f} gain {sc['gain']:+.3f} "
            f"amp {sc['amp_x']:.2f}/{sc['amp_y']:.2f} ({time.time() - t_eval:.0f} s)"
        )
        key = select_key(arm["select"])
        if np.isfinite(sc[key]) and sc[key] > best["r"]:
            best.update(r=sc[key], step=step, preds=preds)
            best_path.parent.mkdir(parents=True, exist_ok=True)
            model_inference.save_weights(str(best_path))
            line += "  * best"
        print(line, flush=True)

    def swap_ema() -> bool:
        """Swap the model's weights with the optimizer's EMA copies (Keras 3); False if none."""
        opt = model.optimizer
        avgs = getattr(opt, "_model_variables_moving_average", None)
        if not arm["ema"] or not avgs:
            return False
        for var, avg in zip(model.trainable_variables, avgs, strict=True):
            tmp = keras.ops.copy(var.value)
            var.assign(avg)
            avg.assign(tmp)
        return True

    class InnerVal(keras.callbacks.Callback):
        def on_train_begin(self, logs: dict | None = None) -> None:
            evaluate(0, "init")

        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            swapped = swap_ema()
            try:
                evaluate((epoch + 1) * arm["steps"], "ema" if swapped else "raw")
            finally:
                if swapped:
                    swap_ema()

    class LossLog(keras.callbacks.Callback):
        def __init__(self, path: Path, every: int = 100) -> None:
            super().__init__()
            self.fh = path.open("w")
            self.fh.write("step\tlr\tloss_epoch_mean\ts_per_step\n")
            self.every, self.step, self.n, self.t0 = every, 0, 0, time.time()

        def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
            self.n, self.t0 = 0, time.time()  # validation time is not training time

        def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
            self.step += 1
            self.n += 1
            if self.step % self.every == 0 and logs:
                lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
                sps = (time.time() - self.t0) / self.n
                self.fh.write(
                    f"{self.step}\t{lr:.3e}\t{float(logs.get('loss', np.nan)):.5f}\t{sps:.3f}\n"
                )
                self.fh.flush()
                self.n, self.t0 = 0, time.time()

        def on_train_end(self, logs: dict | None = None) -> None:
            self.fh.close()

    fit_s = 0.0
    sampler: RamSampler | None = None
    if arm["steps"] > 0:
        loaded = snapshot(model_inference)
        if arm["schedule"] == "cosine":
            lr: Any = keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=0.0,
                decay_steps=max(total_steps - arm["warmup"], 1),
                alpha=0.0,
                warmup_target=arm["lr"],
                warmup_steps=arm["warmup"],
            )
        else:
            lr = arm["lr"]
        if arm["schedule"] != "constant" or arm["ema"]:
            model.compile(
                optimizer=keras.optimizers.Adam(
                    learning_rate=lr, use_ema=bool(arm["ema"]), ema_momentum=arm["ema"] or 0.99
                )
            )
        if arm["loader"] == "ram":
            aug = arm["augment"]
            sampler = RamSampler(
                [x for x, _ in ram_train.values()],
                [y for _, y in ram_train.values()],
                BATCH,
                seed=args.seed,
                augment=(
                    lambda x: util.augment_input(x, rotation=aug[0], shift=aug[1], zoom=aug[2])
                )
                if any(aug)
                else None,
            )
            gen: Any = iter(sampler)
        else:
            gen = data_generator.data_generator(
                [str(p) for p in train_files],
                BATCH,
                training=True,
                mixed_batches=True,
                augment_list=arm["augment"],
            )
        callbacks: list[Any] = [LossLog(out / "loss.tsv")]
        if arm["decay"]:
            callbacks.append(
                util.step_decay_schedule(
                    initial_lr=arm["lr"], decay_factor=0.9, num_epochs=arm["epochs"]
                )
            )
        if val_items:
            callbacks.append(InnerVal())
        t0 = time.time()
        model.fit(
            logged(gen, out / "batches.log"),
            steps_per_epoch=arm["steps"],
            epochs=arm["epochs"],
            callbacks=callbacks,
            verbose=2,
        )
        fit_s = time.time() - t0
        if sampler is not None:
            sampler.close()
        print(f"fit: {fit_s:.0f} s, {fit_s / total_steps:.3f} s/step", flush=True)
        if frozen := unchanged_layers(model_inference, loaded):
            print(f"WARNING: fine-tuning left {len(frozen)} layers unchanged: {frozen}", flush=True)
        # fit() ends by writing the EMA weights into the model (Keras 3); keep the best
        # inner-validation checkpoint if an earlier one beat the final weights.
        if val_items and 0 <= best["step"] != total_steps and best_path.is_file():
            # keep the final (EMA) weights too: the spec keeps both best and last
            model_inference.save_weights(str(out / "model_inference_last.weights.h5"))
            model_inference.load_weights(str(best_path))
            print(
                f"restored the best inner-validation checkpoint (step {best['step']})", flush=True
            )
    elif val_items:
        evaluate(0, "init")
    model_inference.save_weights(str(out / "model_inference.weights.h5"))

    cal: dict[str, list[float]] | None = None
    if val_items:
        cal = fit_calibration(val_items, best["preds"])
        print(
            f"calibration (inner val, step {best['step']}): amplitude gain {cal['slope']}, "
            f"OLS slope {cal['slope_ols']}",
            flush=True,
        )
        (out / "pred_val").mkdir(exist_ok=True)
        for rid, p in best["preds"].items():
            np.save(out / "pred_val" / f"pred_{rid}.npy", p)

    pred_dir = out / "pred"
    pred_dir.mkdir(exist_ok=True)
    if cal is not None:
        (out / "pred_cal").mkdir(exist_ok=True)
    if arm["loader"] == "ram":
        items = [(rid, x) for rid, (x, _) in ram_test.items()]
    else:
        items = [
            (f.stem, data_generator.get_all_subject_data(str(f))[0][..., 0]) for f in eval_files
        ]
    for rid, x in items:
        pred, euc = predict(x)
        np.save(pred_dir / f"pred_{rid}.npy", pred)  # (n_TR, 2)
        np.save(pred_dir / f"euc_{rid}.npy", euc)  # (n_TR,)
        if cal is not None:
            np.save(out / "pred_cal" / f"pred_{rid}.npy", apply_calibration(pred, cal))
    print(f"predicted {len(items)} runs -> {pred_dir}", flush=True)
    (out / "run.json").write_text(
        json.dumps(
            {
                "arm": args.arm,
                "tag": args.tag,
                "trace": TRACE,
                "epi": EPI,
                "seed": args.seed,
                "fold": args.fold,
                "settings": arm,
                "total_steps": total_steps,
                "n_train": len(ram_train) or len(train_files),
                "n_val": len(val_items),
                "n_pred": len(items),
                "fit_s": fit_s,
                "best_step": best["step"] if val_items else None,
                "best_val_r": best["r"] if val_items else None,
                "calibration": cal,
                "train_list": str(train_csv),
                "val_list": str(val_csv) if val_csv else "",
                "test_list": str(test_csv) if test_csv else "",
            },
            indent=1,
            default=float,
        )
    )
    if not args.keep_dataset:
        for d in ("dataset_train", "dataset_eval"):
            shutil.rmtree(ds / d, ignore_errors=True)
        best_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
