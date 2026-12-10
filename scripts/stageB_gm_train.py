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


# Settings every arm shares unless a flag overrides them: stage 2d (per-encoding check), then
# the per-encoding regime plan (docs/superpowers/plans/2026-12-10-per-encoding-training-regime.md).
# Every default here reproduces the arms as they ran before those flags existed.
RUN_DEFAULTS: dict[str, Any] = {
    "train_encoding": None,
    "select": "all",
    "init_weights": None,
    "train_seed": None,  # None: --seed (which also picks the CV split)
    "sampler": "replace",  # replace: deepMReye's draw; epoch: each volume once per pass
    "decay_start": None,  # wsd: step ("12000") or passes ("2p") where the cooldown starts
    "decay_steps": "0",  # wsd: cooldown length: steps, passes ("1p") or x decay_start ("0.2x")
    "save_at": "",  # comma list of steps/passes at which to save a full, resumable state
    "resume": None,  # a saved state directory, or "auto" (this run's rolling state, if any)
    "val_every": None,  # steps/passes between inner validations (default: the arm's epochs)
    "pick": "best",  # best: the best inner-validation checkpoint; last: the final weights
    "lr_range": None,  # "LO:HI": exponential lr ramp over the run, loss logged, no prediction
    "precision": "float32",  # or mixed16 (Keras mixed_float16)
    "wd_to_init": 0.0,  # decoupled pull of the kernels toward their starting values (x lr)
    "exclude_runs": None,  # file of <subject>_<MOVIE> training runs to leave out
    "tta": 0,  # >1: average predictions over this many fixed shifted copies of each volume
}
ROLLING_EVERY = 10_000  # steps between the rolling (crash-resume) states of an epoch-sampler run
TTA_SHIFTS = [
    (0, 0, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (1, 1, 1),
]


def parse_steps(
    spec: str | int | None, *, n_samples: int, batch: int, base: int | None = None
) -> int | None:
    """A step count from ``12000``, ``"12000"``, passes ``"2p"`` (whole batches covering
    2 x n_samples draws) or ``"0.2x"`` (0.2 x ``base``, rounded). None/"" stays None."""
    if spec is None or spec == "":
        return None
    s = str(spec).strip()
    if s.endswith("p"):
        return int(np.ceil(float(s[:-1]) * n_samples / batch))
    if s.endswith("x"):
        if base is None:
            raise ValueError(f"{s!r} is relative to a base step count, and none was given")
        return round(float(s[:-1]) * base)
    v = float(s)
    if v != int(v) or v < 0:
        raise ValueError(f"not a step count: {s!r}")
    return int(v)


def wsd_lr(step: float, *, peak: float, warmup: int, decay_start: int, decay_steps: int) -> float:
    """Warm-up / stable / decay: linear 0 -> peak over ``warmup`` steps, constant, then
    peak * (1 - sqrt(t / decay_steps)) from ``decay_start`` (Hagele et al. 2024's 1-sqrt
    cooldown), 0 at the end. The step is global, so a resumed branch continues it."""
    if warmup > 0 and step < warmup:
        return peak * step / warmup
    if decay_steps <= 0 or step < decay_start:
        return peak
    t = min(step - decay_start, decay_steps) / decay_steps
    return peak * (1.0 - float(np.sqrt(t)))


def range_lr(step: float, *, lo: float, hi: float, steps: int) -> float:
    """The lr range test: lo at step 0, hi at the last step, exponential in between."""
    return lo * (hi / lo) ** (min(step, steps - 1) / max(steps - 1, 1))


def batch_losses(epoch_means: list[float]) -> list[float]:
    """Per-batch losses from Keras's running epoch means m_1..m_n: b*m_b - (b-1)*m_(b-1)."""
    out, prev = [], 0.0
    for b, m in enumerate(epoch_means, start=1):
        out.append(b * m - (b - 1) * prev)
        prev = m
    return out


def shift_zero(x: np.ndarray, off: tuple[int, int, int]) -> np.ndarray:
    """Shift volumes ``[n, x, y, z]`` by whole voxels along the three spatial axes, zero-filled."""
    out = np.zeros_like(x)
    src: list[slice] = [slice(None)]
    dst: list[slice] = [slice(None)]
    for o, n in zip(off, x.shape[1:4], strict=True):
        src.append(slice(max(-o, 0), n - max(o, 0)))
        dst.append(slice(max(o, 0), n - max(-o, 0)))
    out[tuple(dst)] = x[tuple(src)]
    return out


def parse_augment(spec: str) -> list[Any]:
    """``"ROT,SHIFT,ZOOM"`` -> deepMReye's augment list ``[[rot]*3, shift, zoom]``."""
    try:
        rot, shift, zoom = (float(v) for v in spec.split(","))
    except ValueError:
        raise SystemExit(f"--augment needs ROT,SHIFT,ZOOM, not {spec!r}") from None
    if shift != int(shift) or min(rot, shift, zoom) < 0:
        raise SystemExit(f"--augment: shift must be whole voxels and nothing negative: {spec!r}")
    return [[rot, rot, rot], int(shift), zoom]


def check_regime_flags(arm: dict[str, Any]) -> None:
    """Refuse combinations of the regime-plan flags that would silently do something else."""
    if arm["sampler"] == "epoch" and arm["loader"] != "ram":
        raise SystemExit("--sampler epoch needs --loader ram")
    if arm["schedule"] == "wsd":
        if arm["decay_start"] in (None, ""):
            raise SystemExit("--schedule wsd needs --decay-start")
        if arm["loader"] != "ram":
            raise SystemExit("--schedule wsd needs --loader ram")
    elif arm["decay_start"] not in (None, "") or str(arm["decay_steps"]) not in ("0", ""):
        raise SystemExit("--decay-start/--decay-steps belong to --schedule wsd")
    if (arm["save_at"] or arm["resume"]) and (
        arm["schedule"] != "wsd" or arm["sampler"] != "epoch"
    ):
        raise SystemExit(
            "saving or resuming a state needs --schedule wsd and --sampler epoch: their lr "
            "and batches are functions of the global step, so a resumed run continues exactly"
        )
    if arm["resume"] not in (None, "auto") and not (Path(arm["resume"]) / "state.json").is_file():
        raise SystemExit(f"--resume: no saved state in {arm['resume']}")
    if arm["lr_range"]:
        try:
            lo, hi = (float(v) for v in str(arm["lr_range"]).split(":"))
        except ValueError:
            raise SystemExit(f"--lr-range needs LO:HI, not {arm['lr_range']!r}") from None
        if not 0 < lo < hi:
            raise SystemExit("--lr-range needs 0 < LO < HI")
        if arm["schedule"] == "wsd" or arm["save_at"] or arm["resume"]:
            raise SystemExit("--lr-range is a schedule of its own: no wsd, save or resume")
    if arm["pick"] == "last" and not arm["inner"]:
        raise SystemExit("--pick last needs inner validation")
    if arm["tta"] < 0 or arm["tta"] > len(TTA_SHIFTS):
        raise SystemExit(f"--tta must be 0..{len(TTA_SHIFTS)}")
    if arm["wd_to_init"] < 0:
        raise SystemExit("--wd-to-init must be >= 0")
    if arm["exclude_runs"] and not Path(arm["exclude_runs"]).is_file():
        raise SystemExit(f"--exclude-runs: no such file {arm['exclude_runs']}")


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


class EpochSampler(RamSampler):
    """Without replacement: each pass is a permutation of every finite-label (run, TR) pair,
    seeded by (seed, pass), and batches read the concatenated passes in order, so a pass
    boundary may fall inside a batch. Batch ``b`` and its augmentation depend only on
    (seed, b), so a run resumed at batch ``start`` yields exactly the batches the
    uninterrupted run would have.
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
        start: int = 0,
    ) -> None:
        super().__init__(xs, ys, batch, seed=seed, augment=augment, prefetch=prefetch)
        self.pairs = np.concatenate(
            [np.stack([np.full(len(ix), r), ix], 1) for r, ix in enumerate(self.idx)]
        )
        self.n = len(self.pairs)
        self.seed = seed
        self.next_batch = start
        self._perms: dict[int, np.ndarray] = {}

    def perm(self, p: int) -> np.ndarray:
        if p not in self._perms:
            self._perms = {k: v for k, v in self._perms.items() if k >= p - 1}
            self._perms[p] = np.random.default_rng([self.seed, p]).permutation(self.n)
        return self._perms[p]

    def picks_of(self, b: int) -> list[tuple[int, int]]:
        out = []
        for i in range(b * self.batch, (b + 1) * self.batch):
            p, pos = divmod(i, self.n)
            r, t = self.pairs[self.perm(p)[pos]]
            out.append((int(r), int(t)))
        return out

    def draw(self) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        b = self.next_batch
        self.next_batch += 1
        picks = self.picks_of(b)
        x = np.stack([self.xs[r][t] for r, t in picks])[..., np.newaxis]
        y = np.stack([self.ys[r][t] for r, t in picks])
        if self.augment is not None:
            # deepMReye's augment_input draws from numpy's global RNG; only this worker uses it
            np.random.seed((self.seed * 1_000_003 + b) % 2**32)  # noqa: NPY002
            x = self.augment(x)
        return x, y, picks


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
    g = ap.add_argument_group(
        "regime plan (2026-12-10); every default reproduces the arm as it ran before"
    )
    g.add_argument("--train-seed", type=int, default=None, help="RNG seed (default --seed)")
    g.add_argument("--sampler", choices=("replace", "epoch"), default=None)
    g.add_argument("--schedule", choices=("constant", "cosine", "wsd"), default=None)
    g.add_argument("--warmup", type=int, default=None, help="linear warm-up steps")
    g.add_argument("--decay-start", default=None, help="wsd: steps or passes (e.g. 2p)")
    g.add_argument("--decay-steps", default=None, help="wsd: steps, passes or 0.2x")
    g.add_argument("--save-at", default=None, help="comma list of steps/passes to save states at")
    g.add_argument("--resume", default=None, help="a saved state dir, or auto")
    g.add_argument("--val-every", default=None, help="steps/passes between validations")
    g.add_argument("--pick", choices=("best", "last"), default=None)
    g.add_argument("--lr-range", default=None, help="LO:HI: lr range test over the run")
    g.add_argument("--precision", choices=("float32", "mixed16"), default=None)
    g.add_argument("--augment", default=None, help="ROT,SHIFT,ZOOM (deg, voxels, factor)")
    g.add_argument("--wd-to-init", type=float, default=None, help="decoupled pull to start")
    g.add_argument("--exclude-runs", type=Path, default=None, help="file of subject_MOVIE ids")
    g.add_argument("--tta", type=int, default=None, help="shifted copies averaged at prediction")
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
        "train_seed": args.train_seed,
        "sampler": args.sampler,
        "schedule": args.schedule,
        "warmup": args.warmup,
        "decay_start": args.decay_start,
        "decay_steps": args.decay_steps,
        "save_at": args.save_at,
        "resume": args.resume,
        "val_every": args.val_every,
        "pick": args.pick,
        "lr_range": args.lr_range,
        "precision": args.precision,
        "augment": parse_augment(args.augment) if args.augment is not None else None,
        "wd_to_init": args.wd_to_init,
        "exclude_runs": str(args.exclude_runs) if args.exclude_runs else None,
        "tta": args.tta,
    }
    if any(v is not None for v in overrides.values()) and not args.tag:
        raise SystemExit("overriding an arm's settings needs a --tag")
    arm = resolve_arm(args.arm, overrides)
    check_regime_flags(arm)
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
    if arm["exclude_runs"]:
        drop = set(Path(arm["exclude_runs"]).read_text().split())
        n_before = len(train_rows)
        train_rows = [r for r in train_rows if f"{r['subject']}_{r['movie']}" not in drop]
        print(f"--exclude-runs: left out {n_before - len(train_rows)} training runs", flush=True)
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

    train_seed = args.seed if arm["train_seed"] is None else arm["train_seed"]
    keras.utils.set_random_seed(train_seed)  # python, numpy (the generators use it), backend
    if arm["precision"] == "mixed16":
        keras.mixed_precision.set_global_policy("mixed_float16")
    print(f"arm={args.arm} seed={args.seed} fold={args.fold} {arm} -> {out}", flush=True)
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    device = (
        tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
        if gpus
        else "CPU"
    )
    print(f"device: {device}; precision {arm['precision']}; train seed {train_seed}", flush=True)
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
        preds, eucs = [], []
        # --tta K: the mean over K fixed whole-voxel shifts of the volume (K = 0/1: none)
        for off in TTA_SHIFTS[: max(arm["tta"], 1)]:
            xs = shift_zero(x, off) if any(off) else x
            pred, euc = model_inference.predict(xs[..., np.newaxis], batch_size=bs, verbose=0)
            pred = np.asarray(pred, np.float32)  # float16 under --precision mixed16
            preds.append(np.nanmedian(pred[:n], axis=1))
            eucs.append(np.nanmedian(np.asarray(euc, np.float32)[:n], axis=1))
        if len(preds) == 1:
            return preds[0], eucs[0]
        return np.mean(preds, axis=0), np.mean(eucs, axis=0)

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
    last: dict[str, Any] = {"r": float("nan"), "step": -1, "preds": {}}
    best_path = ds / "best.weights.h5"
    best_path.unlink(missing_ok=True)  # never restore a checkpoint left by an earlier run

    # The run's step plan. Without the regime flags it is the arm's epochs x steps from 0.
    n_samples = sum(len(nonan_indices(y)) for _, y in ram_train.values())
    steps_kw: dict[str, int] = {"n_samples": max(n_samples, 1), "batch": BATCH}
    resume_dir: Path | None = None
    if arm["resume"] == "auto":
        rolling = out / "ckpt" / "rolling"
        resume_dir = rolling if (rolling / "state.json").is_file() else None
    elif arm["resume"]:
        resume_dir = Path(arm["resume"])
    resume_info = json.loads((resume_dir / "state.json").read_text()) if resume_dir else None
    start = int(resume_info["step"]) if resume_info else 0
    if resume_info and int(resume_info["n_samples"]) != n_samples:
        raise SystemExit(
            f"--resume: the state was trained on {resume_info['n_samples']} samples, this run "
            f"has {n_samples}: not the same training set"
        )
    if arm["schedule"] == "wsd":
        decay_start = parse_steps(arm["decay_start"], **steps_kw)
        assert decay_start is not None  # check_regime_flags
        decay_steps = parse_steps(arm["decay_steps"], **steps_kw, base=decay_start) or 0
        if decay_start < arm["warmup"]:
            raise SystemExit(f"--decay-start {decay_start} falls inside the warm-up")
        end = decay_start + decay_steps
    else:
        end = total_steps
        decay_start, decay_steps = end, 0
    val_every = parse_steps(arm["val_every"], **steps_kw)
    if arm["schedule"] == "wsd" or arm["lr_range"] or val_every:
        spe = val_every or max(end - start, 1)
        n_epochs = max(-(-(end - start) // spe), 1)
    else:  # the arms as they always ran
        spe, n_epochs = arm["steps"], arm["epochs"]
    save_steps = {
        lab.strip(): parse_steps(lab.strip(), **steps_kw)
        for lab in str(arm["save_at"]).split(",")
        if lab.strip()
    }
    if arm["steps"] > 0 and start >= end:
        raise SystemExit(f"nothing to train: the state is at step {start}, the run ends at {end}")
    if arm["steps"] > 0:
        print(
            f"steps {start} -> {end} ({n_samples} training samples, one pass = "
            f"{n_samples / BATCH:.0f} steps); validation every {spe}; saves at {save_steps}",
            flush=True,
        )
    pos = {"step": start}  # the global step: batches trained, over every resumed segment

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
        last.update(r=sc[key], step=step, preds=preds)
        if np.isfinite(sc[key]) and sc[key] > best["r"]:
            best.update(r=sc[key], step=step, preds=preds)
            if arm["pick"] == "best":
                best_path.parent.mkdir(parents=True, exist_ok=True)
                model_inference.save_weights(str(best_path))
            line += "  * best"
        print(line, flush=True)

    def optimizer_core() -> Any:
        opt = model.optimizer
        return getattr(opt, "inner_optimizer", opt)  # LossScaleOptimizer under mixed16

    def swap_ema() -> bool:
        """Swap the model's weights with the optimizer's EMA copies (Keras 3); False if none."""
        avgs = getattr(optimizer_core(), "_model_variables_moving_average", None)
        if not arm["ema"] or not avgs:
            return False
        for var, avg in zip(model.trainable_variables, avgs, strict=True):
            tmp = keras.ops.copy(var.value)
            var.assign(avg)
            avg.assign(tmp)
        return True

    def save_state(path: Path, step: int) -> None:
        """Weights, every optimizer variable (Adam moments, iterations, EMA, loss scale) and the
        step, written to a temporary directory that is renamed into place when complete, so a
        state.json under ``path`` always belongs to a whole state."""
        t_save = time.time()
        tmp = path.parent / f".{path.name}.tmp"
        old = path.parent / f".{path.name}.old"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        model_inference.save_weights(str(tmp / "weights.weights.h5"))
        ov = model.optimizer.variables
        np.savez(tmp / "optimizer.npz", *[keras.ops.convert_to_numpy(v.value) for v in ov])
        info = {
            "step": step,
            "n_samples": n_samples,
            "train_seed": train_seed,
            "optimizer_paths": [v.path for v in ov],
            "optimizer_shapes": [list(v.shape) for v in ov],
            "settings": arm,
            "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (tmp / "state.json").write_text(json.dumps(info, indent=1, default=str))
        shutil.rmtree(old, ignore_errors=True)
        if path.exists():
            path.rename(old)
        tmp.rename(path)
        shutil.rmtree(old, ignore_errors=True)
        print(
            f"saved the state at step {step} -> {path} ({time.time() - t_save:.0f} s)", flush=True
        )

    def load_state(path: Path) -> None:
        model.optimizer.build(model.trainable_variables)
        model_inference.load_weights(str(path / "weights.weights.h5"))
        ov = model.optimizer.variables
        with np.load(path / "optimizer.npz") as data:
            arrs = [data[f"arr_{i}"] for i in range(len(data.files))]
        if len(arrs) != len(ov) or any(
            a.shape != tuple(v.shape) for a, v in zip(arrs, ov, strict=True)
        ):
            raise SystemExit(f"--resume: the optimizer state in {path} does not fit this model")
        if moved := [
            (a, v.path)
            for a, v in zip(resume_info["optimizer_paths"], ov, strict=True)
            if a != v.path
        ]:
            print(f"note: {len(moved)} optimizer variables were renamed, e.g. {moved[0]}")
        for v, a in zip(ov, arrs, strict=True):
            v.assign(a)
        print(
            f"resumed from {path} at step {start} (optimizer iterations "
            f"{int(keras.ops.convert_to_numpy(optimizer_core().iterations))})",
            flush=True,
        )

    class StepCount(keras.callbacks.Callback):
        """Counts global steps; stops fit() at the run's last step (a resumed or wsd run's
        last epoch may be shorter than the others)."""

        def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
            pos["step"] += 1
            if pos["step"] >= end:
                self.model.stop_training = True

    class SaveStates(keras.callbacks.Callback):
        def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
            s = pos["step"]
            for label, at in save_steps.items():
                if s == at:
                    save_state(out / "ckpt" / label, s)
            if s % ROLLING_EVERY == 0 and s < end:
                save_state(out / "ckpt" / "rolling", s)

    class PullToInit(keras.callbacks.Callback):
        """Decoupled weight decay toward the starting kernels: every ``every`` steps,
        w -= every * lr * rate * (w - w_start)."""

        every = 10

        def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
            if pos["step"] % self.every:
                return
            lr_now = float(keras.ops.convert_to_numpy(model.optimizer.learning_rate))
            f = self.every * lr_now * arm["wd_to_init"]
            for v, v0 in pull_pairs:
                v.assign(v.value - f * (v.value - v0))

    class InnerVal(keras.callbacks.Callback):
        def on_train_begin(self, logs: dict | None = None) -> None:
            if start == 0:
                evaluate(0, "init")

        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            swapped = swap_ema()
            try:
                evaluate(pos["step"], "ema" if swapped else "raw")
            finally:
                if swapped:
                    swap_ema()

    class LossLog(keras.callbacks.Callback):
        def __init__(self, path: Path, every: int = 100) -> None:
            super().__init__()
            keep = ""
            if start > 0 and path.is_file():  # a resumed run in its own directory continues
                rows = path.read_text().splitlines()[1:]
                keep = "".join(f"{r}\n" for r in rows if r and int(r.split("\t")[0]) <= start)
            self.fh = path.open("w")
            # loss_window: the mean loss of the steps since the row before (Keras's running
            # mean since the epoch began, differenced), so curves need no epoch bookkeeping
            head = "step\tlr\tloss_epoch_mean\ts_per_step\tloss_window\n"
            self.fh.write(head + keep)
            self.every, self.step, self.n, self.t0 = every, start, 0, time.time()
            self.k, self.k_prev, self.tot_prev = 0, 0, 0.0

        def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
            self.n, self.t0 = 0, time.time()  # validation time is not training time
            self.k, self.k_prev, self.tot_prev = 0, 0, 0.0

        def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
            self.step += 1
            self.n += 1
            self.k += 1
            if self.step % self.every == 0 and logs:
                lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
                sps = (time.time() - self.t0) / self.n
                m = float(logs.get("loss", np.nan))
                win = (self.k * m - self.tot_prev) / (self.k - self.k_prev)
                self.k_prev, self.tot_prev = self.k, self.k * m
                self.fh.write(f"{self.step}\t{lr:.3e}\t{m:.5f}\t{sps:.3f}\t{win:.5f}\n")
                self.fh.flush()
                self.n, self.t0 = 0, time.time()

        def on_train_end(self, logs: dict | None = None) -> None:
            self.fh.close()

    class RangeLog(keras.callbacks.Callback):
        """lr range test: every batch's loss (from Keras's running mean) and lr."""

        def __init__(self, path: Path) -> None:
            super().__init__()
            self.path, self.means, self.lrs = path, [], []

        def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
            self.means.append(float((logs or {}).get("loss", np.nan)))
            self.lrs.append(float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)))

        def on_train_end(self, logs: dict | None = None) -> None:
            with self.path.open("w") as fh:
                fh.write("step\tlr\tbatch_loss\n")
                for i, (lr_i, loss_i) in enumerate(
                    zip(self.lrs, batch_losses(self.means), strict=True), start=1
                ):
                    fh.write(f"{i}\t{lr_i:.4e}\t{loss_i:.5f}\n")

    class WSD(keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self, peak: float, warmup: int, decay_at: int, decay_len: int) -> None:
            self.peak, self.warmup, self.decay_at, self.decay_len = (
                peak,
                warmup,
                decay_at,
                decay_len,
            )

        def __call__(self, step: Any) -> Any:
            s = keras.ops.cast(step, "float32")
            lr = keras.ops.full_like(s, self.peak)
            if self.warmup > 0:
                lr = keras.ops.where(s < self.warmup, self.peak * s / self.warmup, lr)
            if self.decay_len > 0:
                t = keras.ops.clip((s - self.decay_at) / self.decay_len, 0.0, 1.0)
                lr = keras.ops.where(s >= self.decay_at, self.peak * (1.0 - keras.ops.sqrt(t)), lr)
            return lr

        def get_config(self) -> dict[str, Any]:
            return {
                "peak": self.peak,
                "warmup": self.warmup,
                "decay_at": self.decay_at,
                "decay_len": self.decay_len,
            }

    class RangeLR(keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self, lo: float, hi: float, steps: int) -> None:
            self.lo, self.hi, self.steps = lo, hi, steps

        def __call__(self, step: Any) -> Any:
            s = keras.ops.minimum(keras.ops.cast(step, "float32"), float(self.steps - 1))
            return self.lo * keras.ops.power(self.hi / self.lo, s / max(self.steps - 1, 1))

        def get_config(self) -> dict[str, Any]:
            return {"lo": self.lo, "hi": self.hi, "steps": self.steps}

    fit_s = 0.0
    sampler: RamSampler | None = None
    pull_pairs: list[tuple[Any, Any]] = []
    if arm["steps"] > 0:
        loaded = snapshot(model_inference)
        if arm["wd_to_init"]:
            pull_pairs = [
                (v, keras.ops.copy(v.value)) for v in model.trainable_variables if len(v.shape) >= 2
            ]
        if arm["lr_range"]:
            lo, hi = (float(v) for v in str(arm["lr_range"]).split(":"))
            lr: Any = RangeLR(lo, hi, end)
        elif arm["schedule"] == "wsd":
            lr = WSD(arm["lr"], arm["warmup"], decay_start, decay_steps)
        elif arm["schedule"] == "cosine":
            lr = keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=0.0,
                decay_steps=max(total_steps - arm["warmup"], 1),
                alpha=0.0,
                warmup_target=arm["lr"],
                warmup_steps=arm["warmup"],
            )
        else:
            lr = arm["lr"]
        if arm["schedule"] != "constant" or arm["ema"] or arm["lr_range"]:
            model.compile(
                optimizer=keras.optimizers.Adam(
                    learning_rate=lr, use_ema=bool(arm["ema"]), ema_momentum=arm["ema"] or 0.99
                )
            )
        if resume_dir is not None:
            load_state(resume_dir)
            if start > 0 and resume_dir.parent.parent == out:  # continuing in this directory
                prior = out / "val_curve.json"
                if prior.is_file():
                    curve.extend(c for c in json.loads(prior.read_text()) if c["step"] <= start)
        if arm["loader"] == "ram":
            aug = arm["augment"]
            augment = (
                (lambda x: util.augment_input(x, rotation=aug[0], shift=aug[1], zoom=aug[2]))
                if any(aug)
                else None
            )
            xs_tr = [x for x, _ in ram_train.values()]
            ys_tr = [y for _, y in ram_train.values()]
            if arm["sampler"] == "epoch":
                sampler = EpochSampler(
                    xs_tr, ys_tr, BATCH, seed=train_seed, augment=augment, start=start
                )
            else:
                sampler = RamSampler(xs_tr, ys_tr, BATCH, seed=train_seed, augment=augment)
            gen: Any = iter(sampler)
        else:
            gen = data_generator.data_generator(
                [str(p) for p in train_files],
                BATCH,
                training=True,
                mixed_batches=True,
                augment_list=arm["augment"],
            )
        callbacks: list[Any] = [StepCount()]
        if arm["lr_range"]:
            callbacks.append(RangeLog(out / "lr_range.tsv"))
        else:
            callbacks.append(LossLog(out / "loss.tsv"))
        if arm["decay"]:
            callbacks.append(
                util.step_decay_schedule(
                    initial_lr=arm["lr"], decay_factor=0.9, num_epochs=arm["epochs"]
                )
            )
        if pull_pairs:
            callbacks.append(PullToInit())
        if save_steps or arm["sampler"] == "epoch":
            callbacks.append(SaveStates())
        if val_items and not arm["lr_range"]:
            callbacks.append(InnerVal())
        t0 = time.time()
        model.fit(
            logged(gen, out / "batches.log"),
            steps_per_epoch=spe,
            epochs=n_epochs,
            callbacks=callbacks,
            verbose=2,
        )
        fit_s = time.time() - t0
        if sampler is not None:
            sampler.close()
        print(f"fit: {fit_s:.0f} s, {fit_s / max(pos['step'] - start, 1):.3f} s/step", flush=True)
        if arm["lr_range"]:
            (out / "run.json").write_text(
                json.dumps(
                    {
                        "arm": args.arm,
                        "tag": args.tag,
                        "seed": args.seed,
                        "fold": args.fold,
                        "settings": arm,
                        "train_seed": train_seed,
                        "device": device,
                        "steps": pos["step"],
                        "n_train": len(ram_train),
                        "n_samples": n_samples,
                        "fit_s": fit_s,
                    },
                    indent=1,
                    default=str,
                )
            )
            print(f"lr range test -> {out / 'lr_range.tsv'}", flush=True)
            return 0
        if frozen := unchanged_layers(model_inference, loaded):
            print(f"WARNING: fine-tuning left {len(frozen)} layers unchanged: {frozen}", flush=True)
        # fit() ends by writing the EMA weights into the model (Keras 3). A run whose last
        # epoch was cut short by StepCount is validated here if on_epoch_end did not get to it.
        if val_items and (not curve or curve[-1]["step"] != pos["step"]):
            evaluate(pos["step"], "final")
        # Keep the best inner-validation checkpoint if an earlier one beat the final weights.
        if (
            arm["pick"] == "best"
            and val_items
            and 0 <= best["step"] != pos["step"]
            and best_path.is_file()
        ):
            # keep the final (EMA) weights too: the spec keeps both best and last
            model_inference.save_weights(str(out / "model_inference_last.weights.h5"))
            model_inference.load_weights(str(best_path))
            print(
                f"restored the best inner-validation checkpoint (step {best['step']})", flush=True
            )
        shutil.rmtree(out / "ckpt" / "rolling", ignore_errors=True)  # the run is complete
    elif val_items:
        evaluate(0, "init")
    chosen = best if arm["pick"] == "best" else last
    model_inference.save_weights(str(out / "model_inference.weights.h5"))

    cal: dict[str, list[float]] | None = None
    if val_items:
        cal = fit_calibration(val_items, chosen["preds"])
        print(
            f"calibration (inner val, step {chosen['step']}): amplitude gain {cal['slope']}, "
            f"OLS slope {cal['slope_ols']}",
            flush=True,
        )
        (out / "pred_val").mkdir(exist_ok=True)
        for rid, p in chosen["preds"].items():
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
                "total_steps": end - start if arm["steps"] > 0 else total_steps,
                "start_step": start,
                "end_step": pos["step"],
                "n_samples": n_samples,
                "train_seed": train_seed,
                "device": device,
                "resumed_from": str(resume_dir) if resume_dir else None,
                "n_train": len(ram_train) or len(train_files),
                "n_val": len(val_items),
                "n_pred": len(items),
                "fit_s": fit_s,
                "best_step": chosen["step"] if val_items else None,
                "best_val_r": chosen["r"] if val_items else None,
                "pick": arm["pick"],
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
