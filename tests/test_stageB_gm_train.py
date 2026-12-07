"""Pure parts of scripts/stageB_gm_train.py (the deepmreye-env trainer).

The script imports TensorFlow/deepMReye only inside main(), so its module level loads in
the analysis env and the paper's settings can be pinned here.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "stageB_gm_train", Path(__file__).resolve().parents[1] / "scripts" / "stageB_gm_train.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
train = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train)


def test_arm_a_is_the_nau_2025_recipe():
    a = train.ARMS["A"]
    assert (a["epochs"], a["steps"], a["lr"], a["dropout_rate"]) == (1, 5000, 2e-6, 0.0)
    assert a["augment"] == [[5, 5, 5], 5, 0.2]  # rotation must be a length-3 sequence
    assert a["decay"] is False
    assert train.BATCH == 8


def test_pretrained_arm_never_fits():
    assert train.ARMS["pretrained"]["steps"] == 0


def test_only_trace_a_is_trained():
    assert train.TRACE == "A"  # PI, 2026-12-05: train on the in-scanner GOOD median only


def test_run_lists_and_out_dir_follow_the_cv_layout(tmp_path):
    tr, tst = train.run_lists(tmp_path, 1, "3")
    assert tr == tmp_path / "train_runs" / "seed1" / "fold3_all.csv"
    assert tst == tmp_path / "test_runs" / "seed1" / "fold3.csv"
    assert train.run_lists(tmp_path, 0, "all") == (tmp_path / "train_runs" / "all_all.csv", None)
    assert train.out_dir(tmp_path, "A", "", 0, "2") == tmp_path / "A_all_A" / "seed0" / "fold2"
    assert train.out_dir(tmp_path, "pretrained", "x", 0, "2") == (
        tmp_path / "pretrained_x" / "seed0" / "fold2"
    )


def test_load_runs_rejects_missing_columns(tmp_path):
    p = tmp_path / "runs.csv"
    p.write_text("subject,movie,encoding,box\n100610,MOVIE1,AP,/x.p\n")
    with pytest.raises(SystemExit, match="missing columns"):
        train.load_runs(p)
    p.write_text("subject,movie,encoding,box,label\n")
    with pytest.raises(SystemExit, match="no runs"):
        train.load_runs(p)
    p.write_text("subject,movie,encoding,box,label\n100610,MOVIE1,AP,/x.p,/y.npy\n")
    assert train.load_runs(p)[0]["label"] == "/y.npy"


def test_arm_r_is_the_recommended_regime():
    r = train.ARMS["R"]
    assert (r["epochs"] * r["steps"], r["lr"], r["warmup"], r["schedule"]) == (
        20000,
        2e-5,
        500,
        "cosine",
    )
    assert (r["dropout_rate"], r["ema"], r["flip_y"], r["inner"], r["loader"]) == (
        0.1,
        0.999,
        True,
        True,
        "ram",
    )
    assert r["augment"] == train.ARMS["A"]["augment"]
    assert train.ARMS["A"]["flip_y"] is False  # stage 1 stays reproducible


def test_resolve_arm_applies_only_given_overrides():
    a = train.resolve_arm("R", {"lr": 6e-5, "flip_y": None})
    assert a["lr"] == 6e-5
    assert a["flip_y"] is True
    assert train.ARMS["R"]["lr"] == 2e-5  # the table itself is untouched


def test_overrides_need_a_tag():
    with pytest.raises(SystemExit, match="needs a --tag"):
        train.main(["--arm", "R", "--fold", "0", "--lr", "6e-5"])


def test_inner_lists_follow_the_cv_layout(tmp_path):
    tr, va = train.inner_lists(tmp_path, 1, "3")
    assert tr == tmp_path / "inner" / "seed1" / "fold3" / "train.csv"
    assert va == tmp_path / "inner" / "seed1" / "fold3" / "val.csv"
    with pytest.raises(SystemExit):
        train.inner_lists(tmp_path, 0, "all")


def test_flip_y_output_negates_only_y():
    rng = np.random.default_rng(0)
    k, b = rng.normal(size=(1024, 2)), np.array([0.3, -0.2])
    k2, b2 = train.flip_y_output(k, b)
    h = rng.normal(size=(5, 1024))
    np.testing.assert_allclose((h @ k2 + b2)[:, 0], (h @ k + b)[:, 0])
    np.testing.assert_allclose((h @ k2 + b2)[:, 1], -(h @ k + b)[:, 1])
    assert k[0, 1] != k2[0, 1]  # a copy, the input is untouched
    with pytest.raises(ValueError, match="2-unit"):
        train.flip_y_output(np.zeros((4, 3)), np.zeros(3))


def test_ram_sampler_draws_finite_label_trs_in_deepmreye_shapes():
    xs = [np.full((6, 4, 3, 2), float(i), np.float32) for i in range(3)]
    ys = [np.zeros((6, 10, 2), np.float32) for _ in range(3)]
    ys[0][:5] = np.nan  # run 0: only TR 5 is labelled
    ys[2][:] = np.nan  # run 2: never labelled -> dropped
    calls = []
    s = train.RamSampler(xs, ys, 8, seed=0, augment=lambda x: calls.append(x.shape) or x + 1)
    assert len(s.xs) == 2
    x, y, picks = s.draw()
    assert x.shape == (8, 4, 3, 2, 1)
    assert y.shape == (8, 10, 2)
    assert not np.isnan(y).any()
    assert all(t == 5 for r, t in picks if r == 0)
    assert calls == [(8, 4, 3, 2, 1)]
    ((xb, _yb),) = next(iter(s))
    s.close()
    assert xb.shape == (8, 4, 3, 2, 1)
    assert (
        train.RamSampler(xs, ys, 8, seed=3).draw()[2]
        == train.RamSampler(xs, ys, 8, seed=3).draw()[2]
    )


def _val_items(rng, n_runs=6, n=300):
    items, preds_perfect, preds_null = [], {}, {}
    for i in range(n_runs):
        null = rng.normal(size=(n, 2)) * [2.6, 1.4]
        own = null + rng.normal(size=(n, 2))
        rid = f"s{i // 2}_MOVIE{i % 2 + 1}"
        items.append(
            {
                "rid": rid,
                "subject": f"s{i // 2}",
                "encoding": "AP" if i % 2 else "PA",
                "own": own,
                "null": null,
                "content": np.ones(n, bool),
            }
        )
        preds_perfect[rid] = 0.5 * own  # perfect shape, half the amplitude
        preds_null[rid] = null
    return items, preds_perfect, preds_null


def test_val_scores_match_the_outer_definitions():
    items, perfect, nullp = _val_items(np.random.default_rng(1))
    sc = train.val_scores(items, perfect)
    assert sc["r_own"] == pytest.approx(1.0, abs=1e-5)  # Fisher-z clips at 0.999999
    assert sc["gain"] > 0.1
    assert sc["n_subjects"] == 3
    assert {"r_own_AP", "r_own_PA", "r_null", "amp_x", "amp_y"} <= set(sc)
    sn = train.val_scores(items, nullp)
    assert sn["r_own"] == pytest.approx(sn["r_null"])
    assert sn["gain"] == pytest.approx(0.0)
    assert sn["amp_x"] == pytest.approx(1.0)


def test_fit_calibration_restores_amplitude_and_records_the_ols_slope():
    items, perfect, _ = _val_items(np.random.default_rng(2))
    cal = train.fit_calibration(items, perfect)  # pred = 0.5 * own: r = 1
    assert cal["slope"] == [pytest.approx(2.0), pytest.approx(2.0)]
    assert cal["slope_ols"] == [pytest.approx(2.0), pytest.approx(2.0)]
    # r < 1: the gain still restores own-gaze SD; the OLS slope is shrunk by r
    rng = np.random.default_rng(3)
    noisy = {k: v + rng.normal(size=v.shape) for k, v in perfect.items()}
    cal = train.fit_calibration(items, noisy)
    own = np.concatenate([it["own"] - np.median(it["own"], 0) for it in items])
    got = np.concatenate([train.apply_calibration(noisy[it["rid"]], cal) for it in items])
    got = np.concatenate([g - np.median(g, 0) for g in np.split(got, len(items))])
    np.testing.assert_allclose(np.std(got, 0), np.std(own, 0), rtol=0.02)
    assert all(o < g for o, g in zip(cal["slope_ols"], cal["slope"], strict=True))


def test_apply_calibration_scales_about_the_run_median_and_keeps_r():
    rng = np.random.default_rng(4)
    p = rng.normal(size=(200, 2)) + np.array([3.0, -1.0])
    c = train.apply_calibration(p, {"slope": [2.0, 0.5]})
    np.testing.assert_allclose(np.median(c, 0), np.median(p, 0))
    for a in (0, 1):
        assert np.corrcoef(c[:, a], p[:, a])[0, 1] == pytest.approx(1.0)


def test_ram_sampler_raises_worker_errors_and_stops_after_close():
    xs = [np.zeros((4, 2, 2, 2), np.float32)]
    ys = [np.zeros((4, 10, 2), np.float32)]

    def boom(x):
        raise ValueError("bad batch")

    it = iter(train.RamSampler(xs, ys, 2, seed=0, augment=boom))
    with pytest.raises(RuntimeError, match="worker failed"):
        next(it)
    s = train.RamSampler(xs, ys, 2, seed=0)
    it = iter(s)
    next(it)
    s.close()
    assert list(it) == []  # stops instead of blocking on an empty queue


def test_run_defaults_keep_existing_arms_unchanged():
    r = train.resolve_arm("R", {})
    assert (r["train_encoding"], r["select"], r["init_weights"]) == (None, "all", None)
    # the stage-2b fingerprints hash the trainer, not the settings; the arms themselves
    # must not carry the new keys, so run.json of older runs stays comparable
    assert "select" not in train.ARMS["R"]


def test_resolve_arm_takes_the_per_encoding_overrides():
    r = train.resolve_arm(
        "R", {"train_encoding": "PA", "select": "PA", "init_weights": None, "lr": None}
    )
    assert (r["train_encoding"], r["select"], r["init_weights"]) == ("PA", "PA", None)
    assert r["lr"] == train.ARMS["R"]["lr"]


def test_select_key_maps_to_val_scores_keys():
    assert train.select_key("all") == "r_own"
    assert train.select_key("PA") == "r_own_PA"
    assert train.select_key("AP") == "r_own_AP"
    with pytest.raises(ValueError):
        train.select_key("LR")
    rng = np.random.default_rng(0)
    own = rng.normal(size=(300, 2))
    items = [
        {
            "rid": f"s{i}_{enc}",
            "subject": f"s{i}",
            "encoding": enc,
            "own": own,
            "null": own + rng.normal(size=own.shape),
            "content": np.ones(300, bool),
        }
        for i in range(3)
        for enc in ("AP", "PA")
    ]
    preds = {it["rid"]: it["own"] + 0.1 * rng.normal(size=own.shape) for it in items}
    sc = train.val_scores(items, preds)
    for sel in ("all", "AP", "PA"):
        assert np.isfinite(sc[train.select_key(sel)])


def test_cli_refuses_flip_with_init_weights(tmp_path):
    w = tmp_path / "w.h5"
    w.write_bytes(b"")
    with pytest.raises(SystemExit, match="no-flip-y"):
        train.main(["--arm", "R", "--fold", "0", "--tag", "t", "--init-weights", str(w)])


def test_cli_refuses_select_without_inner():
    with pytest.raises(SystemExit, match="inner validation"):
        train.main(["--arm", "A", "--fold", "0", "--tag", "t", "--select", "PA"])
