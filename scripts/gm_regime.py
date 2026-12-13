"""Runner for the per-encoding training-regime plan (analysis env).

docs/superpowers/plans/2026-12-10-per-encoding-training-regime.md. Every unit of work (a
trainer run or a decision) is a json file under data/generated/gm_regime/units/. Workers claim
ready units with an atomic mkdir (it works across the cluster's NFS), keep the claim alive with
a heartbeat, run the unit, and mark it done. Decide units apply the plan's rules
(hcpet.gmregime), write decisions/<step>.json and create the next step's units, so the plan
runs on unattended. Only inner-validation subjects choose anything.

    uv run python scripts/gm_regime.py plan
    uv run python scripts/gm_regime.py plan-2e   # PI 2026-12-13: PA 4 -> 8 passes (step 2e)
    uv run python scripts/gm_regime.py worker --name gpu1 --gpu GPU-14d582b4-... --until 2026-12-14T09:00
    uv run python scripts/gm_regime.py worker --name gpu0 --gpu GPU-0871c6de-... --idle-only --until ...
    uv run python scripts/gm_regime.py worker --name slurm-<jobid> --slurm --until ...
    uv run python scripts/gm_regime.py status

GPU 0 is the PI's (2026-12-10: "whenever it's idle feel free to use it"): its worker starts a
unit only while no one else has a process on it, and stops its unit as soon as someone does;
the unit goes back to the queue and resumes from its last rolling state.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from hcpet import gmregime as rules

if TYPE_CHECKING:
    from collections.abc import Callable

PROJ = Path(__file__).resolve().parents[1]
ROOT = Path("data/generated/gm_regime")
CV = Path("data/generated/gm_cv_mcsdc")
OUT = Path("data/generated/stageB_gm")
LOGS = Path("logs/regime")
TRAINER = "scripts/stageB_gm_train.py"
POOLED = "A_all_R_lr6e-5_mcsdc"  # stage 2b on the realigned + topup boxes (both encodings)
ENCS = ("AP", "PA")
TUNE_FOLDS = (0, 1, 2)
TUNE_SEED = 0
P_LO = 6e-5
P_FT = (2e-5, 6e-5)
STALE_S = 20 * 60
MAX_ATTEMPTS = 3
SLURM_IDLE_S = 20 * 60
SLURM_NAME = "hcpet-regime"  # gm_regime_slurm.sh's job name
# The trainer flags every regime unit shares: warm-up / stable / decay on the epoch sampler,
# scored on the pipeline's own encoding, final weights kept.
WSD = ["--schedule", "wsd", "--sampler", "epoch", "--pick", "last"]
BRANCH_VAL = ["--val-every", "0.1p"]  # a cooldown's validation curve: every 10 % of a pass


# ----------------------------------------------------------------------------- units
def model_name(tag: str) -> str:
    return f"A_all_R_{tag}"


def out_of(tag: str, seed: int, fold: int) -> Path:
    return OUT / model_name(tag) / f"seed{seed}" / f"fold{fold}"


def train_unit(
    uid: str,
    step: str,
    tag: str,
    fold: int,
    extra: list[str],
    *,
    seed: int = TUNE_SEED,
    needs: list[Path] | None = None,
    after: list[str] | None = None,
    done_if: list[Path] | None = None,
    priority: int = 5,
    local_only: bool = False,
    pin: str | None = None,
    unless_running: str | None = None,
) -> dict[str, Any]:
    out = out_of(tag, seed, fold)
    return {
        "id": uid,
        "step": step,
        "kind": "train",
        "tag": tag,
        "seed": seed,
        "fold": fold,
        "args": [
            *("--arm", "R", "--seed", str(seed), "--fold", str(fold), "--cv-dir", str(CV)),
            *("--tag", tag, *extra),
        ],
        "needs": [str(p) for p in needs or []],
        "after": list(after or []),
        "done_if": [str(p) for p in done_if or [out / "run.json"]],
        "priority": priority,
        "local_only": local_only,
        "pin": pin,
        "unless_running": unless_running,
    }


def decide_unit(uid: str, step: str, decider: str, after: list[str], **kw: Any) -> dict[str, Any]:
    return {
        "id": uid,
        "step": step,
        "kind": "decide",
        "decider": decider,
        "params": kw,
        "needs": [],
        "after": after,
        "done_if": [],
        "priority": 0,
        "local_only": True,
        "pin": None,
    }


def write_units(units: list[dict[str, Any]]) -> int:
    """Write unit specs that do not exist yet (idempotent); returns how many were new."""
    d = ROOT / "units"
    d.mkdir(parents=True, exist_ok=True)
    new = 0
    for u in units:
        f = d / f"{u['id']}.json"
        if not f.exists():
            tmp = d / f".{u['id']}.tmp"
            tmp.write_text(json.dumps(u, indent=1))
            tmp.rename(f)
            new += 1
    return new


def all_units() -> list[dict[str, Any]]:
    d = ROOT / "units"
    return [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))] if d.is_dir() else []


def enc_flags(e: str) -> list[str]:
    return ["--train-encoding", e, "--select", e]


# ----------------------------------------------------------------------------- step 1
def step1_units() -> list[dict[str, Any]]:
    u: list[dict[str, Any]] = []
    # 1a: speed and equivalence of mixed float16, 2k steps on AP fold 0, both on GPU 1
    base = [*WSD, *enc_flags("AP"), "--warmup", "500", "--lr", str(P_LO)]
    base += ["--decay-start", "2000", "--val-every", "500"]
    u.append(train_unit("1a_fp32", "1a", "rg_1a_fp32", 0, base, priority=0, pin="gpu1"))
    u.append(
        train_unit(
            "1a_mixed16",
            "1a",
            "rg_1a_mixed16",
            0,
            [*base, "--precision", "mixed16"],
            priority=0,
            pin="gpu1",
            after=["1a_fp32"],
        )
    )
    # 1b: lr range test per pipeline, from the pretrained model (y flipped), fold 0
    u.extend(
        train_unit(
            f"1b_range_{e}",
            "1b",
            f"rg_1b_range_{e}",
            0,
            [*enc_flags(e), "--lr-range", "1e-6:1e-3", "--steps", "3000", "--epochs", "1"],
            done_if=[out_of(f"rg_1b_range_{e}", 0, 0) / "run.json"],
            priority=1,
        )
        for e in ENCS
    )
    # 1c: the incumbent per pipeline (stage 2d's recipe) on the other tuning folds. The
    # frozen-trainer queue on GPU 0 (logs/regime_1c_gpu0_20261210.sh) may already be at it.
    u.extend(
        train_unit(
            f"1c_{e}_f{k}",
            "1c",
            f"{e}only_mcsdc",
            k,
            ["--lr", str(P_LO), *enc_flags(e)],
            priority=4,
            local_only=True,
            unless_running="regime_1c_gpu0_20261210.sh",
        )
        for e in ENCS
        for k in TUNE_FOLDS
    )
    # 1d: the noise floor, the incumbent again with a second training seed
    u.extend(
        train_unit(
            f"1d_{e}_f{k}",
            "1d",
            f"rg_1d_{e}_ts1",
            k,
            ["--lr", str(P_LO), *enc_flags(e), "--train-seed", "1"],
            priority=4,
        )
        for e in ENCS
        for k in TUNE_FOLDS
    )
    u.append(
        decide_unit(
            "decide_1ab", "1", "decide_1ab", ["1a_fp32", "1a_mixed16", "1b_range_AP", "1b_range_PA"]
        )
    )
    return u


# ----------------------------------------------------------------------------- step 2
def p_label(p: float) -> str:
    """6e-05 -> "6e-5", 0.00012 -> "1.2e-4" (an lr in a directory name)."""
    m, ex = f"{p:.1e}".split("e")
    return f"{m.rstrip('0').rstrip('.')}e{int(ex)}"


def wsd_cells(
    step: str,
    name: str,
    e: str,
    k: int,
    common: list[str],
    lengths: list[str],
    save_extra: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """A stable run to the longest length, saving a state at each length, and one cooldown
    branch (20 % of its length) from each state. Returns the units and the branch ids."""
    stable = f"rg_{step}_{e}_{name}_s"
    so = out_of(stable, TUNE_SEED, k)
    longest = lengths[-1]
    units = [
        train_unit(
            f"{step}_{e}_{name}_s_f{k}",
            step,
            stable,
            k,
            [
                *common,
                *("--decay-start", longest, "--save-at", ",".join(lengths + (save_extra or []))),
                *("--val-every", "0.25p", "--resume", "auto"),
            ],
            done_if=[so / "ckpt" / longest / "state.json"],
            priority=3,
        )
    ]
    ids = []
    for L in lengths:
        bid = f"{step}_{e}_{name}_c{L}_f{k}"
        units.append(
            train_unit(
                bid,
                step,
                f"rg_{step}_{e}_{name}_c{L}",
                k,
                [
                    *common,
                    "--resume",
                    str(so / "ckpt" / L),
                    "--decay-start",
                    L,
                    "--decay-steps",
                    "0.2x",
                    *BRANCH_VAL,
                ],
                needs=[so / "ckpt" / L / "state.json"],
                priority=2,
            )
        )
        ids.append(bid)
    return units, ids


def step2_units(precision: str, p_hi: dict[str, float]) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    branch_ids: list[str] = []
    prec = ["--precision", precision]
    for e in ENCS:
        for k in TUNE_FOLDS:
            for p, w in ((P_LO, 1000), (p_hi[e], 2000)):
                common = [*WSD, *enc_flags(e), *prec, "--warmup", str(w), "--lr", str(p)]
                us, ids = wsd_cells("2a", f"p{p_label(p)}", e, k, common, ["1p", "2p"])
                units += us
                branch_ids += ids
            init = out_of(POOLED.removeprefix("A_all_R_"), TUNE_SEED, k)
            for p in P_FT:
                common = [*WSD, *enc_flags(e), *prec, "--warmup", "500", "--lr", str(p)]
                common += ["--init-weights", str(init / "model_inference.weights.h5")]
                common += ["--no-flip-y"]
                us, ids = wsd_cells("2c", f"ft{p_label(p)}", e, k, common, ["0.5p", "1p"])
                units += us
                branch_ids += ids
    incumbents = [f"1c_{e}_f{k}" for e in ENCS for k in TUNE_FOLDS]
    repeats = [f"1d_{e}_f{k}" for e in ENCS for k in TUNE_FOLDS]
    units.append(decide_unit("decide_2", "2", "decide_2", branch_ids + incumbents + repeats))
    return units


# ----------------------------------------------------------------------------- scoring
def _compare_mod() -> Any:
    spec = importlib.util.spec_from_file_location(
        "compare_gm_val", PROJ / "scripts" / "compare_gm_val.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tuning_scores(tag: str, e: str, folds: tuple[int, ...] = TUNE_FOLDS) -> dict[str, float]:
    """Per-subject inner-validation scores of a cell on pipeline ``e``, pooled over folds."""
    cmp = _compare_mod()
    per = []
    for k in folds:
        val = pl.read_csv(
            CV / "inner" / f"seed{TUNE_SEED}" / f"fold{k}" / "val.csv",
            schema_overrides={"subject": pl.String},
        )
        per.append(cmp.subject_scores(model_name(tag), val, TUNE_SEED, k, e))
    return rules.pool_folds(per)


def mean_score(s: dict[str, float]) -> float:
    v = [x for x in s.values() if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def write_decision(name: str, d: dict[str, Any]) -> None:
    p = ROOT / "decisions" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1, default=float))
    print(f"decision {name}: {json.dumps(d, default=float)[:2000]}", flush=True)


def read_decision(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "decisions" / f"{name}.json").read_text())


# ----------------------------------------------------------------------------- deciders
def _speed(tag: str) -> float:
    rows = (out_of(tag, 0, 0) / "loss.tsv").read_text().splitlines()[1:]
    sps = [float(r.split("\t")[3]) for r in rows if r]
    return float(np.median(sps[1:] if len(sps) > 1 else sps))  # the first holds the tracing


def _finite_loss(tag: str) -> bool:
    rows = (out_of(tag, 0, 0) / "loss.tsv").read_text().splitlines()[1:]
    return all(np.isfinite(float(r.split("\t")[2])) for r in rows if r)


def _last_r(tag: str, key: str) -> float:
    curve = json.loads((out_of(tag, 0, 0) / "val_curve.json").read_text())
    return float(curve[-1][key])


def decide_1ab(u: dict[str, Any]) -> None:
    s32, r32 = _speed("rg_1a_fp32"), _last_r("rg_1a_fp32", "r_own_AP")
    if failed_for_good("1a_mixed16"):  # mixed float16 does not run here: stay in float32
        s16, r16, finite = float("nan"), float("nan"), False
    else:
        s16, r16 = _speed("rg_1a_mixed16"), _last_r("rg_1a_mixed16", "r_own_AP")
        finite = _finite_loss("rg_1a_mixed16")
    mixed = bool(finite and s32 / s16 >= 1.3 and abs(r16 - r32) <= 0.01)
    rng: dict[str, Any] = {}
    for e in ENCS:
        tab = pl.read_csv(out_of(f"rg_1b_range_{e}", 0, 0) / "lr_range.tsv", separator="\t")
        l_star, p_hi = rules.peak_from_range(tab["lr"].to_numpy(), tab["batch_loss"].to_numpy())
        rng[e] = {"L_star": l_star, "P_hi": p_hi}
    d = {
        "s_per_step_fp32": s32,
        "s_per_step_mixed16": s16,
        "speedup": s32 / s16,
        "r_AP_2k_fp32": r32,
        "r_AP_2k_mixed16": r16,
        "mixed16_loss_finite": finite,
        "precision": "mixed16" if mixed else "float32",
        "rule_precision": "mixed16 if >= 1.3x faster, finite losses and |dr| <= 0.01",
        "range": rng,
        "rule_peak": "P_hi = clip(L*/10, 1.2e-4, 3e-4)",
    }
    write_decision("step1ab", d)
    n = write_units(step2_units(d["precision"], {e: rng[e]["P_hi"] for e in ENCS}))
    print(f"created {n} step-2 units", flush=True)


def _noise(e: str) -> rules.Noise:
    return rules.noise_floor(tuning_scores(f"{e}only_mcsdc", e), tuning_scores(f"rg_1d_{e}_ts1", e))


def decide_2(u: dict[str, Any]) -> None:
    d1 = read_decision("step1ab")
    out: dict[str, Any] = {"rule": "hcpet.gmregime.adopt / pick_length (plan §2)"}
    new: list[dict[str, Any]] = []
    for e in ENCS:
        nz = _noise(e)
        p_hi = d1["range"][e]["P_hi"]
        lo1 = tuning_scores(f"rg_2a_{e}_p{p_label(P_LO)}_c1p", e)
        hi1 = tuning_scores(f"rg_2a_{e}_p{p_label(p_hi)}_c1p", e)
        peak_v = rules.adopt(hi1, lo1, nz)
        peak = p_hi if peak_v["adopt"] else P_LO
        c1 = hi1 if peak_v["adopt"] else lo1
        c2 = tuning_scores(f"rg_2a_{e}_p{p_label(peak)}_c2p", e)
        longer_v = rules.adopt(c2, c1, nz)
        out[e] = {
            "noise": nz,
            "peak_hi_vs_lo_at_1p": peak_v,
            "peak": peak,
            "2p_vs_1p": longer_v,
            "extend_to_4p": longer_v["adopt"],
        }
        if longer_v["adopt"]:
            w = 1000 if peak == P_LO else 2000
            prec = ["--precision", d1["precision"]]
            common = [*WSD, *enc_flags(e), *prec, "--warmup", str(w), "--lr", str(peak)]
            name = f"p{p_label(peak)}"
            for k in TUNE_FOLDS:
                stable = f"rg_2a_{e}_{name}_s"
                so = out_of(stable, TUNE_SEED, k)
                new.append(
                    train_unit(
                        f"2b_{e}_{name}_s4p_f{k}",
                        "2b",
                        stable,
                        k,
                        [
                            *(*common, "--resume", str(so / "ckpt" / "2p"), "--decay-start", "4p"),
                            *("--save-at", "4p", "--val-every", "0.25p"),
                        ],
                        needs=[so / "ckpt" / "2p" / "state.json"],
                        done_if=[so / "ckpt" / "4p" / "state.json"],
                        priority=3,
                    )
                )
                new.append(
                    train_unit(
                        f"2b_{e}_{name}_c4p_f{k}",
                        "2b",
                        f"rg_2a_{e}_{name}_c4p",
                        k,
                        [
                            *(*common, "--resume", str(so / "ckpt" / "4p"), "--decay-start", "4p"),
                            *("--decay-steps", "0.2x", *BRANCH_VAL),
                        ],
                        needs=[so / "ckpt" / "4p" / "state.json"],
                        priority=2,
                    )
                )
    write_decision("step2", out)
    after = [x["id"] for x in new if "_c4p_" in x["id"]]
    new.append(decide_unit("decide_2final", "2", "decide_2final", after))
    print(f"created {write_units(new)} units", flush=True)


def decide_2final(u: dict[str, Any]) -> None:
    d2 = read_decision("step2")
    out: dict[str, Any] = {}
    for e in ENCS:
        nz: rules.Noise = d2[e]["noise"]
        peak = d2[e]["peak"]
        name = f"p{p_label(peak)}"
        lengths = {1.0: "1p", 2.0: "2p"} | ({4.0: "4p"} if d2[e]["extend_to_4p"] else {})
        by_len = {L: tuning_scores(f"rg_2a_{e}_{name}_c{lab}", e) for L, lab in lengths.items()}
        L = rules.pick_length(by_len, nz)
        best_a = f"rg_2a_{e}_{name}_c{lengths[L]}"
        cells_c = {
            f"rg_2c_{e}_ft{p_label(p)}_c{lab}": (p, lab) for p in P_FT for lab in ("0.5p", "1p")
        }
        sc_c = {t: tuning_scores(t, e) for t in cells_c}
        best_c = max(sc_c, key=lambda t: mean_score(sc_c[t]))
        init_v = rules.adopt(sc_c[best_c], by_len[L], nz)
        winner = best_c if init_v["adopt"] else best_a
        win_sc = sc_c[best_c] if init_v["adopt"] else by_len[L]
        inc = tuning_scores(f"{e}only_mcsdc", e)
        vs_inc = rules.adopt(win_sc, inc, nz)
        cfg: dict[str, Any]
        if not vs_inc["adopt"]:
            cfg = {"kind": "incumbent", "cell": f"{e}only_mcsdc"}
        elif init_v["adopt"]:
            p, lab = cells_c[best_c]
            cfg = {"kind": "wsd", "init": "pooled", "peak": p, "warmup": 500, "length": lab}
            cfg["cell"] = best_c
        else:
            cfg = {"kind": "wsd", "init": "pretrained", "peak": peak, "length": lengths[L]}
            cfg |= {"warmup": 1000 if peak == P_LO else 2000, "cell": best_a}
        out[e] = {
            "length_means": {str(k): mean_score(v) for k, v in by_len.items()},
            "length": lengths[L],
            "best_2a": best_a,
            "best_2c": best_c,
            "pooled_then_separate_vs_separate": init_v,
            "winner": winner,
            "winner_vs_incumbent": vs_inc,
            "incumbent_mean": mean_score(inc),
            "winner_mean": mean_score(win_sc),
            "carried_into_step3": cfg,
        }
    out["precision"] = read_decision("step1ab")["precision"]
    write_decision("step2final", out)
    print(f"created {write_units(step3_units(out))} step-3 units", flush=True)


# ----------------------------------------------------------------------------- step 2e
# Added by the PI on 2026-12-13, after step 2: PA's validation curve was still rising at 4
# passes (AP's had flattened), so PA's stable run continues to 8 passes and cools down there.
# Step 3 stays at the step-2 length; the length decided here applies from step 4 on.
LONGER: dict[str, tuple[str, str]] = {"PA": ("4p", "8p")}


def step2e_units(d2f: dict[str, Any]) -> list[dict[str, Any]]:
    """Continue the step-2 winner's stable run from its saved state at the picked length to
    the LONGER length, and cool it down there (as step 2b did from 2 to 4 passes)."""
    units: list[dict[str, Any]] = []
    branches: list[str] = []
    prec = ["--precision", d2f["precision"]]
    for e, (have, want) in LONGER.items():
        cfg = d2f[e]["carried_into_step3"]
        if cfg["kind"] != "wsd" or cfg["init"] != "pretrained" or cfg["length"] != have:
            continue  # only the 2a schedule, picked at the length the extension starts from
        peak = float(cfg["peak"])
        name = f"p{p_label(peak)}"
        common = [*WSD, *enc_flags(e), *prec, "--warmup", str(cfg["warmup"]), "--lr", str(peak)]
        stable = f"rg_2a_{e}_{name}_s"
        for k in TUNE_FOLDS:
            so = out_of(stable, TUNE_SEED, k)
            units.append(
                train_unit(
                    f"2e_{e}_{name}_s{want}_f{k}",
                    "2e",
                    stable,
                    k,
                    [
                        *(*common, "--resume", str(so / "ckpt" / have), "--decay-start", want),
                        *("--save-at", want, "--val-every", "0.25p"),
                    ],
                    needs=[so / "ckpt" / have / "state.json"],
                    done_if=[so / "ckpt" / want / "state.json"],
                    priority=3,
                )
            )
            units.append(
                train_unit(
                    f"2e_{e}_{name}_c{want}_f{k}",
                    "2e",
                    f"rg_2a_{e}_{name}_c{want}",
                    k,
                    [
                        *(*common, "--resume", str(so / "ckpt" / want), "--decay-start", want),
                        *("--decay-steps", "0.2x", *BRANCH_VAL),
                    ],
                    needs=[so / "ckpt" / want / "state.json"],
                    priority=2,
                )
            )
            branches.append(units[-1]["id"])
    if units:
        units.append(decide_unit("decide_2e", "2", "decide_2e", branches))
    return units


def decide_2e(u: dict[str, Any]) -> None:
    """The longer length is kept only if it beats the step-2 winner by the adoption rule (the
    same gate as 2 -> 4 passes): it doubles the cost of every later run of that pipeline."""
    d2f = read_decision("step2final")
    out: dict[str, Any] = {"rule": "LONGER length vs the step-2 winner, hcpet.gmregime.adopt"}
    for e, (have, want) in LONGER.items():
        cfg = d2f[e]["carried_into_step3"]
        if cfg["kind"] != "wsd" or cfg["init"] != "pretrained" or cfg["length"] != have:
            out[e] = {"adopt": False, "why": "the step-2 winner is not the 2a schedule at " + have}
            continue
        name = f"p{p_label(float(cfg['peak']))}"
        new_tag = f"rg_2a_{e}_{name}_c{want}"
        try:
            new = tuning_scores(new_tag, e)
        except (SystemExit, FileNotFoundError) as ex:  # a branch that failed for good
            out[e] = {"adopt": False, "why": f"no scores for {new_tag}: {ex}"}
            continue
        ref = tuning_scores(cfg["cell"], e)
        v = rules.adopt(new, ref, _noise(e))
        out[e] = {
            "means": {have: mean_score(ref), want: mean_score(new)},
            f"{want}_vs_{have}": v,
            "adopt": v["adopt"],
            "length": want if v["adopt"] else have,
            "cell": new_tag if v["adopt"] else cfg["cell"],
        }
    write_decision("step2e", out)


def length_extension() -> dict[str, Any]:
    """decisions/step2e.json, or {} if step 2e was never planned or has not been decided."""
    f = ROOT / "decisions" / "step2e.json"
    return json.loads(f.read_text()) if f.is_file() else {}


# ----------------------------------------------------------------------------- step 3
KNOBS: dict[str, list[str]] = {"aug": ["--augment", "2,2,0.1"], "wd": ["--wd-to-init", "0.05"]}
TSNR_DROP = 0.25  # step 3c: the share of a fold's PA training runs left out, lowest tSNR first
LOMO_MOVIE = {"AP": "MOVIE1", "PA": "MOVIE2"}
CONFIRM = [(0, 3), (0, 4)] + [(1, k) for k in range(5)]  # step 4 (seed 0 folds 0-2 exist)


def config_args(cfg: dict[str, Any], e: str, seed: int, fold: int, precision: str) -> list[str]:
    """Trainer flags of a step-2 configuration (decisions/step2final.json) for one cell."""
    if cfg["kind"] == "incumbent":
        return ["--lr", str(P_LO), *enc_flags(e)]
    a = [*WSD, *enc_flags(e), "--precision", precision, "--warmup", str(cfg["warmup"])]
    a += ["--lr", str(cfg["peak"])]
    if cfg["init"] == "pooled":
        init = out_of(POOLED.removeprefix("A_all_R_"), seed, fold) / "model_inference.weights.h5"
        a += ["--init-weights", str(init), "--no-flip-y"]
    a += ["--decay-start", cfg["length"], "--decay-steps", "0.2x", "--val-every", "0.1p"]
    return [*a, "--resume", "auto"]


def config_needs(cfg: dict[str, Any], seed: int, fold: int) -> list[Path]:
    if cfg["kind"] == "wsd" and cfg["init"] == "pooled":
        return [out_of(POOLED.removeprefix("A_all_R_"), seed, fold) / "model_inference.weights.h5"]
    return []


def tsnr_exclusion(seed: int, fold: int) -> Path:
    """The lowest-tSNR quarter of the fold's inner-training PA runs (eyeball tSNR of the
    realigned + topup boxes, regqa/boxes.parquet), as a --exclude-runs file."""
    f = ROOT / "exclude" / f"PA_tsnr25_seed{seed}_fold{fold}.txt"
    if f.exists():
        return f
    tr = pl.read_csv(
        CV / "inner" / f"seed{seed}" / f"fold{fold}" / "train.csv",
        schema_overrides={"subject": pl.String},
    ).filter(pl.col("encoding") == "PA")
    qa = pl.read_parquet("data/generated/regqa/boxes.parquet").filter(pl.col("arm") == "mcsdc")
    j = tr.join(qa.select("subject", "movie", "eyeball_tsnr"), on=["subject", "movie"], how="left")
    if j["eyeball_tsnr"].null_count():
        raise RuntimeError(
            f"no tSNR for {j['eyeball_tsnr'].null_count()} PA runs (seed {seed} fold {fold})"
        )
    n = round(TSNR_DROP * j.height)
    drop = j.sort("eyeball_tsnr").head(n)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(f"{s}_{m}\n" for s, m in drop.select("subject", "movie").iter_rows()))
    return f


def lomo_exclusion(e: str, extra: Path | None = None) -> Path:
    """Every run of the pipeline's left-out movie (all subjects), plus ``extra``'s runs."""
    mv = LOMO_MOVIE[e]
    f = ROOT / "exclude" / (f"lomo_{mv}" + (f"+{extra.stem}" if extra else "") + ".txt")
    runs = pl.read_csv(CV / "runs.tsv", separator="\t", schema_overrides={"subject": pl.String})
    ids = sorted({f"{s}_{mv}" for s in runs["subject"].unique()})
    if extra is not None:
        ids += extra.read_text().split()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(i + "\n" for i in ids))
    return f


def knob_flags(knobs: list[str], seed: int, fold: int) -> list[str]:
    out: list[str] = []
    for k in knobs:
        out += ["--exclude-runs", str(tsnr_exclusion(seed, fold))] if k == "tsnr" else KNOBS[k]
    return out


def tta_unit(
    uid: str, step: str, tag: str, src: Path, e: str, seed: int, fold: int, **kw: Any
) -> dict[str, Any]:
    """Predict again from finished weights, averaging 8 shifted copies of each box."""
    w = src / "model_inference.weights.h5"
    return train_unit(
        uid,
        step,
        tag,
        fold,
        [
            "--steps",
            "0",
            "--init-weights",
            str(w),
            "--no-flip-y",
            "--tta",
            "8",
            "--pick",
            "last",
            *enc_flags(e),
        ],
        seed=seed,
        needs=[w],
        priority=1,
        **kw,
    )


def step3_units(d2: dict[str, Any]) -> list[dict[str, Any]]:
    prec = d2["precision"]
    units: list[dict[str, Any]] = []
    ids: list[str] = []
    for e in ENCS:
        cfg = d2[e]["carried_into_step3"]
        knobs = [*KNOBS, "tsnr"] if e == "PA" else [*KNOBS]
        for k in TUNE_FOLDS:
            base = config_args(cfg, e, TUNE_SEED, k, prec)
            for kn in knobs:
                units.append(
                    train_unit(
                        f"3_{e}_{kn}_f{k}",
                        "3",
                        f"rg_3_{e}_{kn}",
                        k,
                        [*base, *knob_flags([kn], TUNE_SEED, k)],
                        needs=config_needs(cfg, TUNE_SEED, k),
                        priority=3,
                    )
                )
                ids.append(units[-1]["id"])
            src = out_of(cfg["cell"], TUNE_SEED, k)
            units.append(tta_unit(f"3_{e}_tta_f{k}", "3", f"rg_3_{e}_tta", src, e, TUNE_SEED, k))
            ids.append(units[-1]["id"])
    units.append(decide_unit("decide_3", "3", "decide_3", ids))
    return units


def decide_3(u: dict[str, Any]) -> None:
    d2 = read_decision("step2final")
    out: dict[str, Any] = {"rule": "each knob vs the step-2 winner, hcpet.gmregime.adopt"}
    new: list[dict[str, Any]] = []
    for e in ENCS:
        nz = _noise(e)
        cfg = d2[e]["carried_into_step3"]
        ref = tuning_scores(cfg["cell"], e)
        knobs = [*KNOBS, "tsnr"] if e == "PA" else [*KNOBS]
        res = {kn: rules.adopt(tuning_scores(f"rg_3_{e}_{kn}", e), ref, nz) for kn in knobs}
        tta = rules.adopt(tuning_scores(f"rg_3_{e}_tta", e), ref, nz)
        adopted = [kn for kn in knobs if res[kn]["adopt"]]
        out[e] = {"knobs": res, "tta": tta, "adopted": adopted, "tta_adopted": tta["adopt"]}
        if len(adopted) >= 2:
            new.extend(
                train_unit(
                    f"3_{e}_combo_f{k}",
                    "3",
                    f"rg_3_{e}_combo",
                    k,
                    [
                        *config_args(cfg, e, TUNE_SEED, k, d2["precision"]),
                        *knob_flags(adopted, TUNE_SEED, k),
                    ],
                    needs=config_needs(cfg, TUNE_SEED, k),
                    priority=3,
                )
                for k in TUNE_FOLDS
            )
    write_decision("step3", out)
    after = [x["id"] for x in new]
    if (ROOT / "units" / "decide_2e.json").is_file():  # the final length waits for step 2e
        after.append("decide_2e")
    new.append(decide_unit("decide_3final", "3", "decide_3final", after))
    print(f"created {write_units(new)} units", flush=True)


def decide_3final(u: dict[str, Any]) -> None:
    d2, d3 = read_decision("step2final"), read_decision("step3")
    ext = length_extension()
    out: dict[str, Any] = {}
    for e in ENCS:
        cfg = d2[e]["carried_into_step3"]
        adopted: list[str] = d3[e]["adopted"]
        knobs, cell, note = [], cfg["cell"], "no knob adopted: the step-2 winner"
        if len(adopted) >= 2:
            combo = rules.adopt(
                tuning_scores(f"rg_3_{e}_combo", e), tuning_scores(cfg["cell"], e), _noise(e)
            )
            out.setdefault(e, {})["combo_vs_winner"] = combo
            if combo["adopt"]:
                knobs, cell, note = adopted, f"rg_3_{e}_combo", "the combined run beat the winner"
        if adopted and not knobs:
            best = max(adopted, key=lambda kn: d3[e]["knobs"][kn]["mean_diff"])
            knobs, cell = [best], f"rg_3_{e}_{best}"
            note = (
                "one knob adopted"
                if len(adopted) == 1
                else "the combined run did not beat the winner: the best single knob (runner's rule)"
            )
        retrain = False
        if ext.get(e, {}).get("adopt"):
            # step 2e: the longer length. Knobs were judged at the step-2 length and carry
            # over; with a knob, the tuning folds need the final configuration trained anew.
            cfg = cfg | {"length": ext[e]["length"], "cell": ext[e]["cell"]}
            retrain = bool(knobs)
            cell = f"rg_4_{e}_tune" if retrain else ext[e]["cell"]
            note += f"; length {ext[e]['length']} (step 2e)"
        out.setdefault(e, {}).update(
            {
                "config": cfg,
                "knobs": knobs,
                "tta": bool(d3[e]["tta_adopted"]),
                "tuning_cell": cell,
                "retrain_tuning_cell": retrain,
                "why": note,
            }
        )
    out["precision"] = d2["precision"]
    write_decision("final", out)
    print(f"created {write_units(step4_units(out))} step-4 units", flush=True)


# ----------------------------------------------------------------------------- step 4
def link_cell(src_tag: str, dst_tag: str, seed: int, fold: int) -> None:
    dst = out_of(dst_tag, seed, fold)
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(os.path.relpath(out_of(src_tag, seed, fold), dst.parent))


def step4_units(fin: dict[str, Any]) -> list[dict[str, Any]]:
    """The final configuration per pipeline on the confirmation folds, its test-time
    augmentation if adopted, and leave one movie out (fold 0) for it and for the incumbent."""
    units: list[dict[str, Any]] = []
    for e in ENCS:
        f = fin[e]
        final, base = f"rg_final_{e}", f"rg_final_{e}_base" if f["tta"] else f"rg_final_{e}"
        for k in TUNE_FOLDS:  # seed 0, folds 0-2: the tuning cell itself
            first: list[str] = []
            if f.get("retrain_tuning_cell"):  # step 2e changed the length under adopted knobs
                units.append(
                    train_unit(
                        f"4_{e}_tune_f{k}",
                        "4",
                        f["tuning_cell"],
                        k,
                        [
                            *config_args(f["config"], e, TUNE_SEED, k, fin["precision"]),
                            *knob_flags(f["knobs"], TUNE_SEED, k),
                        ],
                        needs=config_needs(f["config"], TUNE_SEED, k),
                        priority=3,
                    )
                )
                first = [units[-1]["id"]]
            if f["tta"]:
                src = out_of(f["tuning_cell"], TUNE_SEED, k)
                units.append(
                    tta_unit(f"4_{e}_tta_s0_f{k}", "4", final, src, e, TUNE_SEED, k, after=first)
                )
            else:
                link_cell(f["tuning_cell"], final, TUNE_SEED, k)
        for seed, k in CONFIRM:
            args = [
                *config_args(f["config"], e, seed, k, fin["precision"]),
                *knob_flags(f["knobs"], seed, k),
            ]
            units.append(
                train_unit(
                    f"4_{e}_s{seed}_f{k}",
                    "4",
                    base,
                    k,
                    args,
                    seed=seed,
                    needs=config_needs(f["config"], seed, k),
                    priority=3,
                )
            )
            if f["tta"]:
                units.append(
                    tta_unit(
                        f"4_{e}_tta_s{seed}_f{k}",
                        "4",
                        final,
                        out_of(base, seed, k),
                        e,
                        seed,
                        k,
                        after=[units[-1]["id"]],
                    )
                )
        # leave one movie out, fold 0, seed 0, without test-time augmentation (training is the question)
        tsnr = tsnr_exclusion(TUNE_SEED, 0) if "tsnr" in f["knobs"] else None
        rest = [kn for kn in f["knobs"] if kn != "tsnr"]
        lomo = ["--exclude-runs", str(lomo_exclusion(e, tsnr))]
        args = [
            *config_args(f["config"], e, TUNE_SEED, 0, fin["precision"]),
            *knob_flags(rest, TUNE_SEED, 0),
            *lomo,
        ]
        units.append(
            train_unit(
                f"4_{e}_lomo_final",
                "4",
                f"rg_lomo_{e}_final",
                0,
                args,
                needs=config_needs(f["config"], TUNE_SEED, 0),
                priority=4,
            )
        )
        inc = ["--lr", str(P_LO), *enc_flags(e), "--exclude-runs", str(lomo_exclusion(e))]
        units.append(train_unit(f"4_{e}_lomo_inc", "4", f"rg_lomo_{e}_inc", 0, inc, priority=4))
    units.append(decide_unit("decide_4", "4", "decide_4", [x["id"] for x in units]))
    return units


def _wilcoxon_greater(new: dict[str, float], old: dict[str, float]) -> dict[str, float]:
    from scipy.stats import wilcoxon

    keys = sorted(k for k in new.keys() & old.keys() if np.isfinite(new[k]) and np.isfinite(old[k]))
    d = np.array([new[k] - old[k] for k in keys])
    p = (
        float(wilcoxon(d, alternative="greater").pvalue)
        if np.any(d != 0) and d.size >= 2
        else float("nan")
    )
    return {
        "n": float(d.size),
        "median_diff": float(np.median(d)) if d.size else float("nan"),
        "p_greater": p,
    }


def _subject_r(
    runs: pl.DataFrame, model: str, e: str, seed: int | None, movie: str | None = None
) -> dict[str, float]:
    """Per subject: Fisher-z mean of r vs own gaze over E's GOOD test runs, content TRs."""
    sel = runs.filter(
        (pl.col("model") == model)
        & (pl.col("encoding") == e)
        & pl.col("pool_good")
        & (pl.col("scope") == "content")
    )
    if seed is not None:
        sel = sel.filter(pl.col("seed") == seed)
    if movie is not None:
        sel = sel.filter(pl.col("movie") == movie)
    per: dict[str, list[float]] = {}
    for (s, _sd), g in sel.group_by("subject", "seed"):
        per.setdefault(str(s), []).append(
            float(
                np.tanh(np.nanmean(np.arctanh(np.clip(g["r_own"].to_numpy(), -0.999999, 0.999999))))
            )
        )
    return {s: float(np.mean(v)) for s, v in per.items()}


def decide_4(u: dict[str, Any]) -> None:
    """The pre-registered step-4 verdicts (plan §3), per pipeline, on the outer test."""
    from hcpet.config import load_conservative_config

    spec = importlib.util.spec_from_file_location(
        "score_gm_cv", PROJ / "scripts" / "score_gm_cv.py"
    )
    assert spec is not None and spec.loader is not None
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    setattr(sc, "CV", CV)  # noqa: B010  (a module global of the loaded script)
    fin = read_decision("final")
    models = [model_name(f"rg_final_{e}") for e in ENCS] + [POOLED]
    models += [model_name(fin[e]["tuning_cell"]) for e in ENCS]
    models += [
        model_name(t)
        for e in ENCS
        for t in (f"rg_lomo_{e}_final", f"rg_lomo_{e}_inc", f"{e}only_mcsdc")
    ]
    runs = sc.score_runs(models, load_conservative_config().min_scored_trs)
    runs.write_csv(ROOT / "decisions" / "step4_run_scores.tsv", separator="\t")
    tuned = set()
    for k in TUNE_FOLDS:
        val = pl.read_csv(
            CV / "inner" / f"seed{TUNE_SEED}" / f"fold{k}" / "val.csv",
            schema_overrides={"subject": pl.String},
        )
        tuned |= set(val["subject"])
    out: dict[str, Any] = {"clean_set_excludes": len(tuned)}
    for e in ENCS:
        fm = model_name(f"rg_final_{e}")
        v: dict[str, Any] = {}
        for ref in ("median", POOLED):
            for seed in (0, 1):
                a, b = _subject_r(runs, fm, e, seed), _subject_r(runs, ref, e, seed)
                v[f"vs_{ref}_seed{seed}"] = _wilcoxon_greater(a, b)
                ca = {s: x for s, x in a.items() if s not in tuned}
                v[f"vs_{ref}_seed{seed}_clean"] = _wilcoxon_greater(ca, b)
            # the two-seed ensemble: mean of the two seeds' per-subject scores
            v[f"vs_{ref}_bothseeds"] = _wilcoxon_greater(
                _subject_r(runs, fm, e, None), _subject_r(runs, ref, e, None)
            )
            s0, s1 = v[f"vs_{ref}_seed0"], v[f"vs_{ref}_seed1"]
            v[f"verdict_vs_{ref}"] = bool(
                s0["p_greater"] < 0.05 and s0["median_diff"] > 0 and s1["median_diff"] > 0
            )
        mv = LOMO_MOVIE[e]
        drop = {}
        # the full-data reference of each is its fold-0 tuning cell, without test-time augmentation
        pairs = (
            ("final", model_name(fin[e]["tuning_cell"]), f"rg_lomo_{e}_final"),
            ("incumbent", model_name(f"{e}only_mcsdc"), f"rg_lomo_{e}_inc"),
        )
        for name, full, lomo in pairs:
            a = _subject_r(runs.filter(pl.col("fold") == 0), full, e, 0, mv)
            b = _subject_r(runs.filter(pl.col("fold") == 0), model_name(lomo), e, 0, mv)
            keys = sorted(a.keys() & b.keys())
            drop[name] = float(np.mean([a[k] - b[k] for k in keys])) if keys else float("nan")
        v["lomo_drop"] = drop
        v["lomo_flag"] = bool(drop["final"] - drop["incumbent"] >= 0.02)
        out[e] = v
    write_decision("step4", out)


DECIDERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "decide_1ab": decide_1ab,
    "decide_2": decide_2,
    "decide_2final": decide_2final,
    "decide_2e": decide_2e,
    "decide_3": decide_3,
    "decide_3final": decide_3final,
    "decide_4": decide_4,
}


# ----------------------------------------------------------------------------- state
def _p(kind: str, uid: str) -> Path:
    return ROOT / kind / uid


def is_done(u: dict[str, Any]) -> bool:
    if _p("done", u["id"]).exists():
        return True
    if u["kind"] == "train" and u["done_if"] and all(Path(f).exists() for f in u["done_if"]):
        mark(u, "done", {"note": "outputs found", "at": time.strftime("%F %T")})
        return True
    return False


def mark(u: dict[str, Any], kind: str, info: dict[str, Any]) -> None:
    p = _p(kind, u["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, default=str))


def attempts(u: dict[str, Any]) -> int:
    f = _p("failed", u["id"])
    return int(json.loads(f.read_text())["attempts"]) if f.exists() else 0


def failed_for_good(uid: str) -> bool:
    f = _p("failed", uid)
    return f.exists() and int(json.loads(f.read_text())["attempts"]) >= MAX_ATTEMPTS


def claim_age(uid: str) -> float | None:
    """Seconds since the claim's heartbeat, or None if unclaimed."""
    c = _p("claims", uid)
    if not c.is_dir():
        return None
    hb = c / "hb"
    try:
        return time.time() - (hb.stat().st_mtime if hb.exists() else c.stat().st_mtime)
    except FileNotFoundError:
        return None


def try_claim(u: dict[str, Any], worker: str) -> bool:
    c = _p("claims", u["id"])
    c.parent.mkdir(parents=True, exist_ok=True)
    age = claim_age(u["id"])
    if age is not None:
        if age < STALE_S:
            return False
        print(f"[{worker}] stale claim on {u['id']} ({age / 60:.0f} min): taking it over")
        shutil.rmtree(c, ignore_errors=True)
    try:
        c.mkdir()
    except FileExistsError:
        return False
    owner = {"worker": worker, "host": socket.gethostname(), "pid": os.getpid()}
    (c / "owner.json").write_text(json.dumps(owner | {"at": time.strftime("%F %T")}))
    (c / "hb").touch()
    return True


def release(uid: str) -> None:
    shutil.rmtree(_p("claims", uid), ignore_errors=True)


def ps_args() -> list[str]:
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=False)
    return out.stdout.splitlines()


def trainer_running(u: dict[str, Any], ps: list[str]) -> bool:
    """A trainer on THIS host already writing the unit's output (e.g. the frozen GPU-0 queue)."""
    pat = re.compile(
        rf"stageB_gm_train\S*\.py\b.*--seed {u['seed']}\b.*--fold {u['fold']}\b"
        rf".*--tag {re.escape(u['tag'])}(\s|$)"
    )
    return any(pat.search(line) for line in ps if "python" in line)


def blocked_by_process(u: dict[str, Any], ps: list[str]) -> bool:
    pat = u.get("unless_running")
    return bool(pat) and any(pat in line for line in ps)


def dead_units(units: list[dict[str, Any]], done: set[str]) -> set[str]:
    """Train units that can never run: failed for good, or waiting on one that can never run,
    through ``after`` or through a ``needs`` file that only such units make (their
    ``done_if``). Without this a cooldown whose stable run failed would wait forever, and so
    would every decide unit after it. A decide unit is never dead: it proceeds past these."""
    makers: dict[str, list[str]] = {}
    for u in units:
        for f in u["done_if"]:
            makers.setdefault(f, []).append(u["id"])
    dead = {u["id"] for u in units if u["id"] not in done and failed_for_good(u["id"])}
    grew = True
    while grew:
        grew = False
        for u in units:
            if u["id"] in dead or u["id"] in done or u["kind"] == "decide":
                continue
            stuck = any(a in dead for a in u["after"]) or any(
                f in makers and all(m in dead for m in makers[f])
                for f in u["needs"]
                if not Path(f).exists()
            )
            if stuck:
                dead.add(u["id"])
                grew = True
    return dead


def ready(
    u: dict[str, Any],
    worker: str,
    slurm: bool,
    done: set[str],
    ps: list[str],
    dead: set[str] | None = None,
) -> bool:
    if u["id"] in done or attempts(u) >= MAX_ATTEMPTS:
        return False
    if (u["local_only"] and slurm) or (u["pin"] and u["pin"] != worker):
        return False
    # a decide unit also proceeds past units that can never run; its decider copes
    gone = done | (
        {a for a in u["after"] if failed_for_good(a) or a in (dead or set())}
        if u["kind"] == "decide"
        else set()
    )
    if any(a not in gone for a in u["after"]):
        return False
    if any(not Path(f).exists() for f in u["needs"]):
        return False
    age = claim_age(u["id"])
    if age is not None and age < STALE_S:
        return False
    if blocked_by_process(u, ps):
        return False
    return not (u["kind"] == "train" and trainer_running(u, ps))


def next_ready(worker: str, slurm: bool) -> dict[str, Any] | None:
    units = all_units()
    done = {u["id"] for u in units if is_done(u)}
    ps = ps_args()
    dead = dead_units(units, done)
    for u in sorted(units, key=lambda x: (x["priority"], x["id"])):
        if ready(u, worker, slurm, done, ps, dead):
            return u
    return None


def plan_finished() -> bool:
    units = all_units()
    done = {u["id"] for u in units if is_done(u)}
    dead = dead_units(units, done)
    return bool(units) and all(u["id"] in done or u["id"] in dead for u in units)


# ----------------------------------------------------------------------------- GPU use
def _ancestors(pid: int) -> set[int]:
    out = set()
    while pid > 1:
        out.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            break
        pid = int(stat.rsplit(")", 1)[1].split()[1])
    return out


def foreign_procs(gpu: str, mine: int | None = None) -> list[int]:
    """Compute processes on ``gpu`` (a UUID) that are not descendants of ``mine``."""
    q = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    pids = [int(p) for g, p in (ln.split(", ") for ln in q.splitlines() if ", " in ln) if g == gpu]
    return [p for p in pids if mine is None or mine not in _ancestors(p)]


# ----------------------------------------------------------------------------- running
def run_train(u: dict[str, Any], worker: str, gpu: str | None, idle_only: bool) -> str:
    """Run the trainer for ``u``; returns done, failed or preempted."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{u['id']}.log"
    env = dict(os.environ)
    env["PATH"] = f"{Path.home()}/.pixi/bin:{Path.home()}/.local/bin:{env.get('PATH', '')}"
    env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    cmd = ["pixi", "run", "-e", "deepmreye", "python", TRAINER, *u["args"]]
    t0 = time.time()
    with log.open("a") as fh:
        fh.write(f"\n=== {time.strftime('%F %T')} {worker}@{socket.gethostname()} gpu={gpu}\n")
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=PROJ, env=env, start_new_session=True
        )
    preempted = threading.Event()

    def heartbeat() -> None:
        hb = _p("claims", u["id"]) / "hb"
        n = 0
        while proc.poll() is None:
            if n % 4 == 0:
                with contextlib.suppress(OSError):
                    hb.touch()
            n += 1
            if idle_only and gpu and (f := foreign_procs(gpu, proc.pid)):
                print(f"[{worker}] someone else is on {gpu} ({f}): stopping {u['id']}", flush=True)
                preempted.set()
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                    time.sleep(30)
                    os.killpg(proc.pid, signal.SIGKILL)
                return
            time.sleep(15)  # an idle-only GPU's owner gets it back within ~15 s

    th = threading.Thread(target=heartbeat, daemon=True)
    th.start()
    rc = proc.wait()
    th.join(timeout=5)
    info = {"rc": rc, "worker": worker, "gpu": gpu, "minutes": round((time.time() - t0) / 60, 1)}
    if preempted.is_set():
        return "preempted"
    if rc == 0 and all(Path(f).exists() for f in u["done_if"]):
        mark(u, "done", info | {"at": time.strftime("%F %T")})
        return "done"
    mark(u, "failed", info | {"attempts": attempts(u) + 1, "at": time.strftime("%F %T")})
    return "failed"


def run_decide(u: dict[str, Any], worker: str) -> str:
    """Run a decider in a fresh process, so it is always the code on disk (a fix to a
    decider needs no worker restart), then rebuild the report."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{u['id']}.log"
    with log.open("a") as fh:
        fh.write(f"\n=== {time.strftime('%F %T')} {worker}\n")
        fh.flush()
        rc = subprocess.run(
            [sys.executable, str(PROJ / "scripts" / "gm_regime.py"), "decide", "--unit", u["id"]],
            stdout=fh,
            stderr=subprocess.STDOUT,
            cwd=PROJ,
            check=False,
        ).returncode
    if rc != 0:
        mark(u, "failed", {"attempts": attempts(u) + 1, "rc": rc, "at": time.strftime("%F %T")})
        return "failed"
    mark(u, "done", {"worker": worker, "at": time.strftime("%F %T")})
    with log.open("a") as fh:
        subprocess.run(
            [sys.executable, str(PROJ / "scripts" / "dash_gm_regime.py")],
            stdout=fh,
            stderr=subprocess.STDOUT,
            cwd=PROJ,
            check=False,
        )
    return "done"


def decide(uid: str) -> int:
    u = json.loads((ROOT / "units" / f"{uid}.json").read_text())
    try:
        DECIDERS[u["decider"]](u)
    except Exception:
        traceback.print_exc()
        return 1
    return 0


def worker(name: str, gpu: str | None, idle_only: bool, slurm: bool, until: datetime) -> int:
    print(f"[{name}] up on {socket.gethostname()} gpu={gpu} idle_only={idle_only}", flush=True)
    idle_since = time.time()
    while datetime.now() < until:
        if idle_only and gpu and (f := foreign_procs(gpu)):
            print(f"[{name}] {gpu} busy ({f}); waiting", flush=True)
            time.sleep(300)
            continue
        u = next_ready(name, slurm)
        if u is None:
            if plan_finished():
                print(f"[{name}] the plan has no work left", flush=True)
                return 0
            if slurm and time.time() - idle_since > SLURM_IDLE_S:
                print(f"[{name}] nothing ready for {SLURM_IDLE_S // 60} min: leaving", flush=True)
                return 0
            time.sleep(60)
            continue
        if not try_claim(u, name):
            continue
        print(f"[{name}] {time.strftime('%F %T')} start {u['id']}", flush=True)
        try:
            res = (
                run_decide(u, name) if u["kind"] == "decide" else run_train(u, name, gpu, idle_only)
            )
        finally:
            release(u["id"])
        print(f"[{name}] {time.strftime('%F %T')} {res} {u['id']}", flush=True)
        idle_since = time.time()
    print(f"[{name}] reached --until {until}", flush=True)
    return 0


def slurm_ready() -> int:
    """Units a cluster worker could start now."""
    units = all_units()
    done = {u["id"] for u in units if is_done(u)}
    return sum(ready(u, "slurm", True, done, []) for u in units)


def slurm_jobs() -> int:
    q = subprocess.run(
        ["squeue", "-h", "-u", os.environ.get("USER", ""), "-n", SLURM_NAME, "-o", "%i"],
        capture_output=True,
        text=True,
        check=False,
    )
    return len(q.stdout.split())


def slurm_keeper(max_jobs: int, until: datetime, every_s: int = 600) -> int:
    """Keep up to ``max_jobs`` cluster workers queued or running while there is work they
    can do (each leaves after 20 idle minutes or 8 hours, so none sits on a GPU idle)."""
    print(f"[keeper] up, at most {max_jobs} jobs, until {until}", flush=True)
    while datetime.now() < until:
        if plan_finished():
            print("[keeper] the plan has no work left", flush=True)
            return 0
        n_ready, n_jobs = slurm_ready(), slurm_jobs()
        for _ in range(min(n_ready, max_jobs) - n_jobs):
            out = subprocess.run(
                [
                    "sbatch",
                    "--parsable",
                    "scripts/gm_regime_slurm.sh",
                    until.isoformat(timespec="minutes"),
                ],
                capture_output=True,
                text=True,
                check=False,
                cwd=PROJ,
            )
            print(
                f"[keeper] {time.strftime('%F %T')} {n_ready} ready, {n_jobs} jobs: submitted {out.stdout.strip()} {out.stderr.strip()}",
                flush=True,
            )
        time.sleep(every_s)
    return 0


def status() -> int:
    units = all_units()
    done = {u["id"] for u in units if is_done(u)}
    ps = ps_args()
    dead = dead_units(units, done)
    rows = []
    for u in sorted(units, key=lambda x: (x["step"], x["id"])):
        age = claim_age(u["id"])
        if u["id"] in done:
            st = "done"
        elif attempts(u) >= MAX_ATTEMPTS:
            st = "FAILED"
        elif u["id"] in dead:
            st = "BLOCKED (waits on a unit that failed for good)"
        elif age is not None and age < STALE_S:
            owner = json.loads((_p("claims", u["id"]) / "owner.json").read_text())
            st = f"running ({owner['worker']})"
        elif u["kind"] == "train" and trainer_running(u, ps):
            st = "running (outside the runner)"
        elif blocked_by_process(u, ps):
            st = f"held while {u['unless_running']} runs"
        else:
            waits = [a for a in u["after"] if a not in done]
            needs = [f for f in u["needs"] if not Path(f).exists()]
            st = "ready" if not (waits or needs) else f"waiting ({len(waits) + len(needs)})"
            if attempts(u):
                st += f", {attempts(u)} failed"
        rows.append((u["step"], u["id"], st))
    for r in rows:
        print(f"{r[0]:>3}  {r[1]:<34} {r[2]}")
    n = {s: sum(1 for r in rows if r[2].startswith(s)) for s in ("done", "running", "ready")}
    print(f"{len(rows)} units: {n}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="write step 1's units (idempotent)")
    sub.add_parser("plan-2e", help="write step 2e's units, the longer length (idempotent)")
    sub.add_parser("status")
    kp = sub.add_parser("slurm-keeper", help="keep cluster workers queued while work is ready")
    kp.add_argument("--max", type=int, default=4)
    kp.add_argument("--until", required=True)
    dc = sub.add_parser("decide", help="run one decide unit (workers call this)")
    dc.add_argument("--unit", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--name", required=True)
    w.add_argument("--gpu", default=None, help="GPU UUID (local); Slurm sets its own")
    w.add_argument("--idle-only", action="store_true")
    w.add_argument("--slurm", action="store_true")
    w.add_argument("--until", required=True, help="ISO time, e.g. 2026-12-14T09:00")
    args = ap.parse_args(argv)
    os.chdir(PROJ)
    if args.cmd == "plan":
        print(f"wrote {write_units(step1_units())} new units")
        return 0
    if args.cmd == "plan-2e":
        print(f"wrote {write_units(step2e_units(read_decision('step2final')))} new units")
        return 0
    if args.cmd == "status":
        return status()
    if args.cmd == "decide":
        return decide(args.unit)
    if args.cmd == "slurm-keeper":
        return slurm_keeper(args.max, datetime.fromisoformat(args.until))
    gpu = args.gpu or (os.environ.get("CUDA_VISIBLE_DEVICES") if args.slurm else None)
    if not gpu:
        raise SystemExit("a worker needs --gpu (or --slurm with CUDA_VISIBLE_DEVICES set)")
    return worker(args.name, gpu, args.idle_only, args.slurm, datetime.fromisoformat(args.until))


if __name__ == "__main__":
    sys.exit(main())
