"""Regime-plan additions to scripts/stageB_gm_train.py (pure parts, analysis env).

docs/superpowers/plans/2026-12-10-per-encoding-training-regime.md: step/pass parsing, the
warm-up / stable / decay schedule, the lr range test, the without-replacement sampler and its
exact resume, and the flag checks. HCPET_TRAINER_UNDER_TEST points the tests at another copy
of the trainer (used while a staged version replaces the live one).
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(
    os.environ.get(
        "HCPET_TRAINER_UNDER_TEST",
        Path(__file__).resolve().parents[1] / "scripts" / "stageB_gm_train.py",
    )
)
_SPEC = importlib.util.spec_from_file_location("stageB_gm_train_regime", _PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
train = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train)


def test_parse_steps_reads_steps_passes_and_fractions():
    kw = {"n_samples": 1001, "batch": 8}
    assert train.parse_steps(None, **kw) is None
    assert train.parse_steps("", **kw) is None
    assert train.parse_steps(12000, **kw) == 12000
    assert train.parse_steps("12000", **kw) == 12000
    assert train.parse_steps("1p", **kw) == 126  # ceil(1001 / 8): the batch that ends the pass
    assert train.parse_steps("2p", **kw) == 251
    assert train.parse_steps("0.5p", **kw) == 63
    assert train.parse_steps("0.2x", **kw, base=30000) == 6000
    with pytest.raises(ValueError):
        train.parse_steps("0.2x", **kw)
    with pytest.raises(ValueError):
        train.parse_steps("12.5", **kw)


def test_wsd_warms_up_holds_then_cools_down_with_1_minus_sqrt():
    kw = {"peak": 1e-4, "warmup": 1000, "decay_start": 30000, "decay_steps": 6000}
    assert train.wsd_lr(0, **kw) == 0.0
    assert train.wsd_lr(500, **kw) == pytest.approx(5e-5)
    assert train.wsd_lr(1000, **kw) == pytest.approx(1e-4)
    assert train.wsd_lr(29999, **kw) == pytest.approx(1e-4)
    assert train.wsd_lr(30000, **kw) == pytest.approx(1e-4)
    assert train.wsd_lr(31500, **kw) == pytest.approx(5e-5)  # sqrt(1/4) = 1/2
    assert train.wsd_lr(36000, **kw) == pytest.approx(0.0)
    assert train.wsd_lr(40000, **kw) == pytest.approx(0.0)
    stable = kw | {"decay_steps": 0}
    assert train.wsd_lr(10**6, **stable) == pytest.approx(1e-4)


def test_range_lr_spans_lo_to_hi_exponentially():
    lrs = [train.range_lr(s, lo=1e-6, hi=1e-3, steps=3001) for s in range(3001)]
    assert lrs[0] == pytest.approx(1e-6)
    assert lrs[-1] == pytest.approx(1e-3)
    assert lrs[1500] == pytest.approx(np.sqrt(1e-6 * 1e-3))
    assert np.all(np.diff(lrs) > 0)


def test_batch_losses_undo_kerass_running_mean():
    losses = [3.0, 1.0, 2.0, 6.0]
    means = list(np.cumsum(losses) / np.arange(1, 5))
    assert train.batch_losses(means) == pytest.approx(losses)


def test_shift_zero_moves_volumes_and_fills_with_zeros():
    x = np.arange(2 * 3 * 4 * 5, dtype=float).reshape(2, 3, 4, 5) + 1
    assert np.array_equal(train.shift_zero(x, (0, 0, 0)), x)
    s = train.shift_zero(x, (1, 0, -1))
    assert np.array_equal(s[:, 1:, :, :-1], x[:, :-1, :, 1:])
    assert np.all(s[:, 0] == 0)
    assert np.all(s[..., -1] == 0)


def _toy_runs(rng, lens=(7, 5, 9)):
    xs = [rng.normal(size=(n, 2, 2, 2)).astype(np.float32) for n in lens]
    ys = []
    for n in lens:
        y = rng.normal(size=(n, 10, 2)).astype(np.float32)
        y[0] = np.nan  # one non-finite TR per run is never drawn
        ys.append(y)
    return xs, ys


def test_epoch_sampler_draws_every_volume_once_per_pass():
    xs, ys = _toy_runs(np.random.default_rng(0))
    s = train.EpochSampler(xs, ys, 4, seed=3)
    n = s.n
    assert n == 6 + 4 + 8
    picks = [p for b in range(-(-2 * n // 4)) for p in s.picks_of(b)]
    first, second = picks[:n], picks[n : 2 * n]
    valid = {(r, t) for r, y in enumerate(ys) for t in range(len(y)) if np.isfinite(y[t]).all()}
    assert sorted(first) == sorted(valid)
    assert sorted(second) == sorted(valid)
    assert first != second  # a new permutation each pass


def test_epoch_sampler_is_seeded_and_resumes_exactly():
    xs, ys = _toy_runs(np.random.default_rng(1))

    def jitter(x):  # draws from numpy's global RNG, as deepMReye's augment_input does
        return x + np.random.normal(size=x.shape).astype(x.dtype)  # noqa: NPY002

    a = train.EpochSampler(xs, ys, 4, seed=5, augment=jitter)
    full = [a.draw() for _ in range(12)]
    b = train.EpochSampler(xs, ys, 4, seed=5, augment=jitter, start=7)
    resumed = [b.draw() for _ in range(5)]
    for (xa, ya, pa), (xb, yb, pb) in zip(full[7:], resumed, strict=True):
        assert pa == pb
        assert np.array_equal(xa, xb)
        assert np.array_equal(ya, yb, equal_nan=True)
    c = train.EpochSampler(xs, ys, 4, seed=6)
    assert [c.picks_of(i) for i in range(4)] != [a.picks_of(i) for i in range(4)]


def test_parse_augment_builds_deepmreyes_list():
    assert train.parse_augment("2,2,0.1") == [[2.0, 2.0, 2.0], 2, 0.1]
    with pytest.raises(SystemExit):
        train.parse_augment("2,2.5,0.1")
    with pytest.raises(SystemExit):
        train.parse_augment("2,2")


def test_new_defaults_leave_the_arms_as_they_ran():
    r = train.resolve_arm("R", {})
    assert (r["sampler"], r["schedule"], r["pick"], r["precision"]) == (
        "replace",
        "cosine",
        "best",
        "float32",
    )
    assert (r["train_seed"], r["resume"], r["lr_range"], r["tta"], r["wd_to_init"]) == (
        None,
        None,
        None,
        0,
        0.0,
    )
    for key in ("sampler", "train_seed", "save_at", "resume", "pick", "lr_range", "tta"):
        assert key not in train.ARMS["R"]
    train.check_regime_flags(r)  # the defaults pass the checks


@pytest.mark.parametrize(
    ("over", "msg"),
    [
        ({"schedule": "wsd"}, "needs --decay-start"),
        ({"decay_start": "2p"}, "belong to --schedule wsd"),
        ({"schedule": "wsd", "decay_start": "2p", "save_at": "1p"}, "--sampler epoch"),
        ({"lr_range": "1e-3:1e-6"}, "0 < LO < HI"),
        ({"lr_range": "x"}, "LO:HI"),
        ({"pick": "last", "inner": False}, "needs inner validation"),
        ({"tta": 99}, "--tta"),
    ],
)
def test_check_regime_flags_refuses_silent_misuse(over, msg):
    with pytest.raises(SystemExit, match=msg):
        train.check_regime_flags(train.resolve_arm("R", over))


def test_resume_needs_a_saved_state(tmp_path):
    arm = train.resolve_arm(
        "R",
        {
            "schedule": "wsd",
            "decay_start": "2p",
            "sampler": "epoch",
            "resume": str(tmp_path),
        },
    )
    with pytest.raises(SystemExit, match="no saved state"):
        train.check_regime_flags(arm)
    (tmp_path / "state.json").write_text("{}")
    train.check_regime_flags(arm)


def test_cli_checks_the_regime_flags_before_loading_data():
    with pytest.raises(SystemExit, match="needs --decay-start"):
        train.main(["--arm", "R", "--fold", "0", "--tag", "t", "--schedule", "wsd"])
