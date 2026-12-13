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


# ----------------------------------------------------------------------------- step 2e
def _d2f(pa_length="4p", pa_kind="wsd"):
    """decisions/step2final.json as decide_2final writes it (2a winners at 4 passes)."""
    out = {"precision": "mixed16"}
    for e in rg.ENCS:
        out[e] = {
            "carried_into_step3": {
                "kind": "wsd",
                "init": "pretrained",
                "peak": 6e-05,
                "length": "4p",
                "warmup": 1000,
                "cell": f"rg_2a_{e}_p6e-5_c4p",
            }
        }
    pa = out["PA"]["carried_into_step3"]
    pa["length"] = pa_length
    if pa_kind == "incumbent":
        out["PA"]["carried_into_step3"] = {"kind": "incumbent", "cell": "PAonly_mcsdc"}
    return out


def test_step2e_units_continue_pa_from_4_to_8_passes(root):
    units = rg.step2e_units(_d2f())
    byid = {u["id"]: u for u in units}
    stab = [f"2e_PA_p6e-5_s8p_f{k}" for k in rg.TUNE_FOLDS]
    cool = [f"2e_PA_p6e-5_c8p_f{k}" for k in rg.TUNE_FOLDS]
    assert set(byid) == {*stab, *cool, "decide_2e"}  # AP stays at 4 passes
    assert byid["decide_2e"]["after"] == cool
    for k in rg.TUNE_FOLDS:
        so = rg.out_of("rg_2a_PA_p6e-5_s", 0, k)
        s, c = byid[stab[k]], byid[cool[k]]
        assert s["tag"] == "rg_2a_PA_p6e-5_s"  # the same stable run, continued
        assert _flag(s["args"], "--resume") == str(so / "ckpt" / "4p")
        assert _flag(s["args"], "--decay-start") == "8p"
        assert _flag(s["args"], "--save-at") == "8p"
        assert s["needs"] == [str(so / "ckpt" / "4p" / "state.json")]
        assert s["done_if"] == [str(so / "ckpt" / "8p" / "state.json")]
        assert c["tag"] == "rg_2a_PA_p6e-5_c8p"
        assert _flag(c["args"], "--resume") == str(so / "ckpt" / "8p")
        assert _flag(c["args"], "--decay-start") == "8p"
        assert _flag(c["args"], "--decay-steps") == "0.2x"
        assert c["needs"] == [str(so / "ckpt" / "8p" / "state.json")]
        for a in (s["args"], c["args"]):  # the recipe the stable run was started with
            assert _flag(a, "--lr") == "6e-05"
            assert _flag(a, "--warmup") == "1000"
            assert _flag(a, "--precision") == "mixed16"
            assert _flag(a, "--train-encoding") == "PA"
            assert _flag(a, "--schedule") == "wsd"
    assert rg.step2e_units(_d2f(pa_length="2p")) == []
    assert rg.step2e_units(_d2f(pa_kind="incumbent")) == []


def _scores(base, gain, n=20, better=None):
    better = n if better is None else better
    return {f"s{i}": base + (gain if i < better else -gain / 10) for i in range(n)}


@pytest.mark.parametrize(
    ("gain", "better", "adopt"), [(0.02, 20, True), (0.003, 20, False), (0.02, 8, False)]
)
def test_decide_2e_keeps_8_passes_only_for_a_real_gain(root, monkeypatch, gain, better, adopt):
    rg.write_decision("step2final", _d2f())
    ref = _scores(0.70, 0.0)
    new = {k: v + (gain if i < better else -0.001) for i, (k, v) in enumerate(ref.items())}
    tables = {"rg_2a_PA_p6e-5_c4p": ref, "rg_2a_PA_p6e-5_c8p": new}
    monkeypatch.setattr(rg, "tuning_scores", lambda tag, e: tables[tag])
    monkeypatch.setattr(rg, "_noise", lambda e: {"sd": 0.01, "se": 0.002, "n": 20})
    rg.decide_2e({})
    d = rg.read_decision("step2e")["PA"]
    assert d["adopt"] is adopt
    assert d["length"] == ("8p" if adopt else "4p")
    assert d["cell"] == ("rg_2a_PA_p6e-5_c8p" if adopt else "rg_2a_PA_p6e-5_c4p")
    assert "AP" not in rg.read_decision("step2e")


def test_decide_2e_keeps_4_passes_when_the_branches_failed(root, monkeypatch):
    rg.write_decision("step2final", _d2f())

    def missing(tag, e):
        raise SystemExit(f"{tag}: missing")

    monkeypatch.setattr(rg, "tuning_scores", missing)
    rg.decide_2e({})
    assert rg.read_decision("step2e")["PA"]["adopt"] is False


@pytest.mark.parametrize("planned", [False, True])
def test_decide_3final_waits_for_step_2e_when_it_is_planned(root, monkeypatch, planned):
    d2f = _d2f()
    rg.write_decision("step2final", d2f)
    if planned:
        rg.write_units(rg.step2e_units(d2f))
    monkeypatch.setattr(rg, "tuning_scores", lambda tag, e: _scores(0.7, 0.0))
    monkeypatch.setattr(rg, "_noise", lambda e: {"sd": 0.01, "se": 0.002, "n": 20})
    rg.decide_3({})  # nothing beats the winner: no combined runs
    u = json.loads((rg.ROOT / "units" / "decide_3final.json").read_text())
    assert u["after"] == (["decide_2e"] if planned else [])


@pytest.mark.parametrize(("knobs", "ext"), [([], True), (["wd"], True), (["wd"], False)])
def test_decide_3final_applies_the_longer_length(root, monkeypatch, knobs, ext):
    rg.write_decision("step2final", _d2f())
    knob_v = {"adopt": True, "mean_diff": 0.01}
    rg.write_decision(
        "step3",
        {
            e: {
                "adopted": knobs if e == "PA" else [],
                "knobs": dict.fromkeys(knobs, knob_v),
                "tta_adopted": False,
            }
            for e in rg.ENCS
        },
    )
    if ext:
        pa = {"adopt": True, "length": "8p", "cell": "rg_2a_PA_p6e-5_c8p"}
        rg.write_decision("step2e", {"PA": pa})
    seen = {}
    monkeypatch.setattr(rg, "step4_units", lambda fin: seen.update(fin) or [])
    rg.decide_3final({})
    fin = rg.read_decision("final")
    assert fin["AP"]["config"]["length"] == "4p"
    assert fin["AP"]["tuning_cell"] == "rg_2a_AP_p6e-5_c4p"
    pa = fin["PA"]
    assert pa["config"]["length"] == ("8p" if ext else "4p")
    if ext and knobs:
        assert pa["tuning_cell"] == "rg_4_PA_tune"
        assert pa["retrain_tuning_cell"] is True
    elif ext:
        assert pa["tuning_cell"] == "rg_2a_PA_p6e-5_c8p"
        assert pa["retrain_tuning_cell"] is False
    else:
        assert pa["tuning_cell"] == "rg_3_PA_wd"
        assert pa["retrain_tuning_cell"] is False
    assert seen["PA"] == pa


@needs_cv
@pytest.mark.parametrize("tta", [False, True])
def test_step4_retrains_the_tuning_cell_at_the_longer_length(root, tta):
    d2f = _d2f()
    fin = {"precision": "mixed16"}
    for e in rg.ENCS:
        cfg = d2f[e]["carried_into_step3"]
        fin[e] = {"config": cfg, "knobs": [], "tta": tta, "tuning_cell": cfg["cell"]}
    pa_cfg = d2f["PA"]["carried_into_step3"] | {"length": "8p", "cell": "rg_2a_PA_p6e-5_c8p"}
    fin["PA"] = {
        "config": pa_cfg,
        "knobs": ["wd"],
        "tta": tta,
        "tuning_cell": "rg_4_PA_tune",
        "retrain_tuning_cell": True,
    }
    units = rg.step4_units(fin)
    byid = {u["id"]: u for u in units}
    for k in rg.TUNE_FOLDS:
        t = byid[f"4_PA_tune_f{k}"]
        assert t["tag"] == "rg_4_PA_tune"
        assert t["seed"] == 0
        assert _flag(t["args"], "--decay-start") == "8p"
        assert _flag(t["args"], "--wd-to-init") == "0.05"
        assert f"4_AP_tune_f{k}" not in byid
        if tta:
            assert byid[f"4_PA_tta_s0_f{k}"]["after"] == [t["id"]]
            assert byid[f"4_AP_tta_s0_f{k}"]["after"] == []
        else:
            linked = rg.out_of("rg_final_PA", 0, k)
            assert linked.is_symlink()
            assert linked.resolve() == rg.out_of("rg_4_PA_tune", 0, k).resolve()
    assert _flag(byid["4_PA_s1_f3"]["args"], "--decay-start") == "8p"
    assert _flag(byid["4_AP_s1_f3"]["args"], "--decay-start") == "4p"
    assert _flag(byid["4_PA_lomo_final"]["args"], "--decay-start") == "8p"
    assert set(byid["decide_4"]["after"]) == set(byid) - {"decide_4"}


def test_a_failed_stable_run_does_not_stall_the_decisions_after_it(root, tmp_path):
    """A cooldown whose stable run failed for good can never run: the decide unit after it
    proceeds (its decider copes), and the plan counts as finished."""
    ck = tmp_path / "ckpt" / "8p" / "state.json"
    s = rg.train_unit("s", "2e", "t_s", 0, [], done_if=[ck])
    c = rg.train_unit("c", "2e", "t_c", 0, [], needs=[ck])
    t = rg.train_unit("t", "4", "t_t", 0, [], after=["c"])
    other = rg.train_unit("o", "4", "t_o", 0, [], needs=[tmp_path / "made_by_nobody"])
    d = rg.decide_unit("d", "2", "decide_2e", ["c", "t"])
    d2 = rg.decide_unit("d2", "3", "decide_3final", ["d"])
    rg.write_units([s, c, t, other, d, d2])
    assert rg.dead_units(rg.all_units(), set()) == set()
    assert not rg.ready(d, "gpu1", False, set(), [], set())
    rg.mark(s, "failed", {"attempts": rg.MAX_ATTEMPTS})
    dead = rg.dead_units(rg.all_units(), set())
    assert dead == {"s", "c", "t"}  # "o" only waits for a file; decide units are never dead
    assert not rg.ready(d, "gpu1", False, set(), [])  # the old rule alone waited forever
    assert rg.ready(d, "gpu1", False, set(), [], dead)
    assert rg.next_ready("gpu1", False)["id"] == "d"
    assert not rg.ready(d2, "gpu1", False, set(), [], dead)  # d itself still has to run
    assert not rg.plan_finished()
    for u in (d, d2):
        rg.mark(u, "done", {})
    (tmp_path / "made_by_nobody").write_text("")
    rg.mark(other, "done", {})
    assert rg.plan_finished()


def test_dead_units_need_every_maker_of_a_file_to_have_failed(root, tmp_path):
    f = tmp_path / "w.h5"
    a = rg.train_unit("a", "4", "x", 0, [], done_if=[f])
    b = rg.train_unit("b", "4", "y", 0, [], done_if=[f])
    c = rg.train_unit("c", "4", "z", 0, [], needs=[f])
    rg.mark(a, "failed", {"attempts": rg.MAX_ATTEMPTS})
    assert rg.dead_units([a, b, c], set()) == {"a"}
    rg.mark(b, "failed", {"attempts": rg.MAX_ATTEMPTS})
    assert rg.dead_units([a, b, c], set()) == {"a", "b", "c"}


def test_decide_2e_skips_a_winner_it_cannot_extend(root, monkeypatch):
    rg.write_decision("step2final", _d2f(pa_kind="incumbent"))
    monkeypatch.setattr(rg, "tuning_scores", lambda tag, e: pytest.fail("no scores needed"))
    rg.decide_2e({})
    assert rg.read_decision("step2e")["PA"]["adopt"] is False


@pytest.mark.parametrize("combo_wins", [True, False])
def test_decide_3final_under_8_passes_with_two_knobs(root, monkeypatch, combo_wins):
    rg.write_decision("step2final", _d2f())
    kv = {"tsnr": {"adopt": True, "mean_diff": 0.02}, "wd": {"adopt": True, "mean_diff": 0.01}}
    rg.write_decision(
        "step3",
        {
            "AP": {"adopted": [], "knobs": {}, "tta_adopted": False},
            "PA": {"adopted": ["wd", "tsnr"], "knobs": kv, "tta_adopted": True},
        },
    )
    rg.write_decision(
        "step2e", {"PA": {"adopt": True, "length": "8p", "cell": "rg_2a_PA_p6e-5_c8p"}}
    )
    base = _scores(0.7, 0.0)
    combo = _scores(0.7, 0.02) if combo_wins else base
    monkeypatch.setattr(rg, "tuning_scores", lambda tag, e: combo if "combo" in tag else base)
    monkeypatch.setattr(rg, "_noise", lambda e: {"sd": 0.01, "se": 0.002, "n": 20})
    monkeypatch.setattr(rg, "step4_units", lambda fin: [])
    rg.decide_3final({})
    pa = rg.read_decision("final")["PA"]
    assert pa["knobs"] == (["wd", "tsnr"] if combo_wins else ["tsnr"])
    assert pa["config"]["length"] == "8p"
    assert pa["tuning_cell"] == "rg_4_PA_tune"
    assert pa["retrain_tuning_cell"] is True
    assert pa["tta"] is True


def test_decide_3final_keeps_4_passes_when_8_lose(root, monkeypatch):
    rg.write_decision("step2final", _d2f())
    rg.write_decision(
        "step3", {e: {"adopted": [], "knobs": {}, "tta_adopted": False} for e in rg.ENCS}
    )
    rg.write_decision("step2e", {"PA": {"adopt": False, "length": "4p", "cell": "x"}})
    monkeypatch.setattr(rg, "step4_units", lambda fin: [])
    rg.decide_3final({})
    pa = rg.read_decision("final")["PA"]
    assert pa["config"]["length"] == "4p"
    assert pa["tuning_cell"] == "rg_2a_PA_p6e-5_c4p"
