"""scripts/gm_regime.py: unit specs, claims and readiness (no GPU, no trainer)."""

import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "gm_regime", Path(__file__).resolve().parents[1] / "scripts" / "gm_regime.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
rg = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rg)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "ROOT", tmp_path / "gm_regime")
    monkeypatch.setattr(rg, "OUT", tmp_path / "stageB_gm")
    return tmp_path


def test_p_label_keeps_the_mantissa():
    assert rg.p_label(6e-5) == "6e-5"
    assert rg.p_label(1.2e-4) == "1.2e-4"
    assert rg.p_label(2e-5) == "2e-5"
    assert rg.p_label(3e-4) == "3e-4"


def _flag(args, name):
    return args[args.index(name) + 1]


def test_step_units_are_consistent(root):
    units = rg.step1_units() + rg.step2_units("float32", {"AP": 1.5e-4, "PA": 1.2e-4})
    ids = [u["id"] for u in units]
    assert len(ids) == len(set(ids))
    byid = {u["id"]: u for u in units}
    for u in units:
        assert all(a in byid for a in u["after"]), u["id"]
    for u in units:
        if u["kind"] != "train" or "--resume" not in u["args"]:
            continue
        res = _flag(u["args"], "--resume")
        if res == "auto":
            continue
        # every branch waits for a state its stable run saves, and starts its decay there
        stable = next(
            s
            for s in units
            if s["kind"] == "train"
            and _flag(s["args"], "--tag") != u["tag"]
            and str(rg.out_of(s["tag"], s["seed"], s["fold"])) in res
        )
        label = Path(res).name
        assert label in _flag(stable["args"], "--save-at").split(",")
        assert _flag(u["args"], "--decay-start") == label
        assert u["needs"] == [str(Path(res) / "state.json")]
        for f in ("--lr", "--warmup", "--precision", "--train-encoding"):
            assert _flag(u["args"], f) == _flag(stable["args"], f)
    d2 = byid["decide_2"]
    assert len(d2["after"]) == 2 * 3 * (4 + 4) + 6 + 6  # branches + incumbents + seed repeats
    assert sum(u["step"] == "2a" for u in units) == 2 * 3 * 2 * 3
    pa = [u for u in units if u["step"] == "2a" and u["id"].startswith("2a_PA_p1.2e-4_s")]
    assert len(pa) == 3
    assert _flag(pa[0]["args"], "--warmup") == "2000"


def test_claims_are_exclusive_and_stale_ones_are_taken_over(root):
    u = rg.train_unit("x", "1d", "t", 0, [])
    assert rg.try_claim(u, "w1")
    assert not rg.try_claim(u, "w2")
    old = time.time() - rg.STALE_S - 60
    os.utime(rg._p("claims", "x") / "hb", (old, old))
    assert rg.try_claim(u, "w2")
    assert json.loads((rg._p("claims", "x") / "owner.json").read_text())["worker"] == "w2"
    rg.release("x")
    assert rg.claim_age("x") is None


def test_ready_respects_after_needs_pins_and_failures(root, tmp_path):
    need = tmp_path / "ckpt" / "state.json"
    u = rg.train_unit("b", "2a", "t", 0, [], needs=[need], after=["a"], pin="gpu1")
    assert not rg.ready(u, "gpu1", False, {"a"}, [])  # the state is not there yet
    need.parent.mkdir(parents=True)
    need.write_text("{}")
    assert not rg.ready(u, "gpu1", False, set(), [])  # waits for "a"
    assert not rg.ready(u, "gpu0", False, {"a"}, [])  # pinned elsewhere
    assert rg.ready(u, "gpu1", False, {"a"}, [])
    rg.mark(u, "failed", {"attempts": rg.MAX_ATTEMPTS})
    assert not rg.ready(u, "gpu1", False, {"a"}, [])
    d = rg.decide_unit("d", "2", "decide_2", ["b"])
    assert rg.ready(d, "gpu1", False, set(), [])  # b failed for good: the decider copes
    assert not rg.ready(d, "gpu1", True, set(), [])  # never on a Slurm worker


def test_trainer_running_and_queue_guard_read_the_process_table(root):
    u = rg.train_unit(
        "1c_AP_f1", "1c", "APonly_mcsdc", 1, [], unless_running="queue_x.sh", local_only=True
    )
    ps = [
        "python logs/frozen/stageB_gm_train_a6ae3e3.py --arm R --seed 0 --fold 1 --cv-dir d "
        "--tag APonly_mcsdc --lr 6e-5"
    ]
    assert rg.trainer_running(u, ps)
    assert not rg.trainer_running(u, [ps[0].replace("--fold 1", "--fold 2")])
    assert not rg.trainer_running(u, [ps[0].replace("APonly_mcsdc", "APonly_mcsdc_x")])
    assert rg.blocked_by_process(u, ["bash logs/queue_x.sh"])
    assert not rg.ready(u, "gpu1", False, set(), ["bash logs/queue_x.sh"])
    assert rg.ready(u, "gpu1", False, set(), [])
    assert not rg.ready(u, "slurm-1", True, set(), [])  # local only


def test_done_is_detected_from_outputs(root):
    u = rg.train_unit("y", "1d", "t", 0, [])
    assert not rg.is_done(u)
    out = rg.out_of("t", 0, 0)
    out.mkdir(parents=True)
    (out / "run.json").write_text("{}")
    u = rg.train_unit("y", "1d", "t", 0, [])
    assert rg.is_done(u)
    assert rg._p("done", "y").exists()


def _d2(kind_ap, kind_pa):
    cfgs = {
        "incumbent": {"kind": "incumbent", "cell": "{e}only_mcsdc"},
        "wsd": {"kind": "wsd", "init": "pretrained", "peak": 1.2e-4, "warmup": 2000},
        "pooled": {"kind": "wsd", "init": "pooled", "peak": 2e-5, "warmup": 500},
    }
    out = {"precision": "float32"}
    for e, kind in (("AP", kind_ap), ("PA", kind_pa)):
        c = dict(cfgs[kind])
        c["cell"] = c["cell"].format(e=e) if kind == "incumbent" else f"rg_2a_{e}_x_c1p"
        c.setdefault("length", "1p")
        out[e] = {"carried_into_step3": c}
    return out


needs_cv = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data/generated/gm_cv_mcsdc/runs.tsv").exists(),
    reason="needs the realigned + topup CV tables",
)


@needs_cv
def test_step3_units_cover_every_knob(root):
    units = rg.step3_units(_d2("incumbent", "pooled"))
    ids = {u["id"] for u in units}
    for k in rg.TUNE_FOLDS:
        assert {f"3_AP_aug_f{k}", f"3_AP_wd_f{k}", f"3_AP_tta_f{k}"} <= ids
        assert {f"3_PA_aug_f{k}", f"3_PA_wd_f{k}", f"3_PA_tsnr_f{k}", f"3_PA_tta_f{k}"} <= ids
    assert "3_AP_tsnr_f0" not in ids
    byid = {u["id"]: u for u in units}
    assert set(byid["decide_3"]["after"]) == ids - {"decide_3"}
    ap = byid["3_AP_wd_f1"]["args"]
    assert _flag(ap, "--wd-to-init") == "0.05"
    assert "--schedule" not in ap  # the incumbent recipe
    pa = byid["3_PA_tsnr_f2"]["args"]
    assert "--no-flip-y" in pa
    assert _flag(pa, "--init-weights").endswith(
        "A_all_R_lr6e-5_mcsdc/seed0/fold2/model_inference.weights.h5"
    )
    drop = Path(_flag(pa, "--exclude-runs")).read_text().split()
    assert drop
    assert all(d.split("_")[1] in {"MOVIE2", "MOVIE3"} for d in drop)  # PA movies only
    tta = byid["3_AP_tta_f0"]["args"]
    assert _flag(tta, "--steps") == "0"
    assert _flag(tta, "--tta") == "8"
    assert "APonly_mcsdc/seed0/fold0" in _flag(tta, "--init-weights")


@needs_cv
@pytest.mark.parametrize("tta", [False, True])
def test_step4_units(root, tta):
    d2 = _d2("wsd", "incumbent")
    fin = {"precision": "float32"}
    for e in rg.ENCS:
        cfg = d2[e]["carried_into_step3"]
        knobs = ["tsnr", "aug"] if e == "PA" else []
        fin[e] = {"config": cfg, "knobs": knobs, "tta": tta, "tuning_cell": cfg["cell"]}
    units = rg.step4_units(fin)
    byid = {u["id"]: u for u in units}
    for e in rg.ENCS:
        trained = [u for u in units if u["id"].startswith(f"4_{e}_s")]
        assert sorted((u["seed"], u["fold"]) for u in trained) == sorted(rg.CONFIRM)
        tag = f"rg_final_{e}_base" if tta else f"rg_final_{e}"
        assert {u["tag"] for u in trained} == {tag}
        for k in rg.TUNE_FOLDS:
            linked = rg.out_of(f"rg_final_{e}", 0, k)
            assert linked.is_symlink() != tta
            if not tta:
                assert linked.resolve() == rg.out_of(fin[e]["tuning_cell"], 0, k).resolve()
        lomo = Path(_flag(byid[f"4_{e}_lomo_final"]["args"], "--exclude-runs")).read_text().split()
        mv = rg.LOMO_MOVIE[e]
        assert any(x.endswith(mv) for x in lomo)
        if e == "PA":
            assert any(not x.endswith(mv) for x in lomo)  # the tSNR drops ride along
            assert _flag(byid["4_PA_s1_f3"]["args"], "--augment") == "2,2,0.1"
    assert set(byid["decide_4"]["after"]) == set(byid) - {"decide_4"}
    if tta:
        t = byid["4_AP_tta_s1_f2"]
        assert t["after"] == ["4_AP_s1_f2"]
        assert t["tag"] == "rg_final_AP"


def test_decide_runs_the_named_decider(root, monkeypatch):
    seen = []
    monkeypatch.setitem(rg.DECIDERS, "ok", seen.append)
    monkeypatch.setitem(rg.DECIDERS, "boom", lambda u: 1 / 0)
    rg.write_units(
        [rg.decide_unit("d_ok", "1", "ok", []), rg.decide_unit("d_boom", "1", "boom", [])]
    )
    assert rg.decide("d_ok") == 0
    assert seen[0]["id"] == "d_ok"
    assert rg.decide("d_boom") == 1
