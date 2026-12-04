"""Parameter sweep for the group-median gaze reference (src/hcpet/gmsweep.py). Synthetic."""

import numpy as np
import pytest
import yaml

from hcpet.config import ConservativeParams
from hcpet.errors import ConfigError
from hcpet.gmsweep import (
    SweepSpec,
    clean_settings,
    expand_sweep,
    leave_one_out_medians,
    load_sweep_config,
    reference_metrics,
    select_setting,
    split_half_r,
)

BASE = ConservativeParams()


def _spec(mode: str = "ofat") -> SweepSpec:
    return SweepSpec(
        mode=mode,
        clean={"dmz_ms": [150, 250], "flicker_mode": ["diagnostic", "tr"]},
        reference={"truth_pool": ["good", "usable"]},
        min_frac_tr_label=0.9,
    )


def test_ofat_varies_one_key_at_a_time_around_the_baseline():
    combos = expand_sweep(_spec("ofat"), BASE)
    assert [c.label for c in combos] == [
        "baseline",
        "dmz_ms=250",
        "flicker_mode=tr",
        "truth_pool=usable",
    ]
    assert combos[0].clean == {} and combos[0].reference == {}
    assert combos[1].clean == {"dmz_ms": 250} and combos[1].reference == {}
    assert combos[3].reference == {"truth_pool": "usable"}
    assert combos[1].params.dmz_ms == 250.0
    assert combos[3].params.truth_pool == "usable"


def test_grid_is_every_combination_and_dedups_the_baseline():
    combos = expand_sweep(_spec("grid"), BASE)
    assert len(combos) == 8
    assert combos[0].label == "baseline"
    assert len({c.label for c in combos}) == 8
    assert "dmz_ms=250,flicker_mode=tr,truth_pool=usable" in {c.label for c in combos}


def test_clean_settings_are_unique_and_baseline_first():
    combos = expand_sweep(_spec("grid"), BASE)
    cs = clean_settings(combos)
    assert cs[0] == {}
    assert len(cs) == 4  # 2 dmz x 2 flicker; the reference key does not re-clean
    assert all(c.clean_index == cs.index(c.clean) for c in combos)


def test_expand_rejects_values_outside_the_pi_floors_and_misplaced_keys():
    with pytest.raises(ValueError, match="dmz_ms"):
        expand_sweep(SweepSpec(mode="ofat", clean={"dmz_ms": [100]}, reference={}), BASE)
    with pytest.raises(ValueError, match="reference-level"):
        expand_sweep(SweepSpec(mode="ofat", clean={"truth_pool": ["usable"]}, reference={}), BASE)
    with pytest.raises(ValueError, match="clean-level"):
        expand_sweep(SweepSpec(mode="ofat", clean={}, reference={"dmz_ms": [200]}), BASE)


def test_load_sweep_config_reads_the_committed_file_and_rejects_typos(tmp_path):
    spec = load_sweep_config()
    assert spec.mode in ("ofat", "grid")
    assert 150 in spec.clean["dmz_ms"]
    combos = expand_sweep(spec, BASE)
    assert combos[0].label == "baseline"
    bad = tmp_path / "s.yaml"
    bad.write_text(yaml.safe_dump({"mode": "ofat", "clean": {}, "reference": {}, "typo": 1}))
    with pytest.raises(ConfigError, match="invalid"):
        load_sweep_config(bad)


def _stack(n_sub: int = 20, n_tr: int = 400, noise: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(scale=0.3, size=(n_tr, 2)), axis=0)
    common -= np.median(common, axis=0)
    return common[None] + rng.normal(scale=noise, size=(n_sub, n_tr, 2))


def test_leave_one_out_medians_exclude_the_subject():
    st = np.zeros((3, 4, 2))
    st[0] = 9.0
    loo = leave_one_out_medians(st, min_contrib=2)
    assert loo.shape == (3, 4, 2)
    assert np.allclose(loo[0], 0.0)  # without subject 0 everyone else is 0
    assert np.allclose(loo[1], 4.5)  # median of {9, 0}


def test_split_half_reliability_drops_with_noise():
    mask = np.ones(400, bool)
    clean = split_half_r(_stack(noise=0.3), min_contrib=5, mask=mask, n_splits=10, seed=0)
    noisy = split_half_r(_stack(noise=3.0), min_contrib=5, mask=mask, n_splits=10, seed=0)
    assert clean[0] > 0.95 and clean[1] > 0.95
    assert noisy[0] < clean[0] and noisy[1] < clean[1]
    again = split_half_r(_stack(noise=0.3), min_contrib=5, mask=mask, n_splits=10, seed=0)
    assert again == clean  # seeded


def test_reference_metrics_on_a_known_common_path():
    st = _stack(noise=0.5)
    common = np.median(st, axis=0)
    st[:, :40] = np.nan  # nobody at the first 40 TRs
    m = reference_metrics(st, cbar=common, content=np.ones(400, bool), min_contrib=10, seed=0)
    assert m["frac_tr_label"] == pytest.approx(0.9)
    assert m["n_contrib_runs"] == 20
    assert m["r_cbar_x"] > 0.99 and m["r_cbar_y"] > 0.99
    assert m["split_half_x"] > 0.9
    assert 0.5 < m["loo_r_median"] < 1.0
    assert m["n_per_tr_median"] == 20.0
    assert m["label"].shape == (400, 2)
    assert np.isnan(m["label"][:40]).all()


def test_reference_metrics_with_no_contributors_is_all_nan_not_an_error():
    st = np.full((0, 50, 2), np.nan)
    m = reference_metrics(st, cbar=np.zeros((50, 2)), content=np.ones(50, bool), min_contrib=10)
    assert m["frac_tr_label"] == 0.0
    assert np.isnan(m["r_cbar_x"]) and np.isnan(m["loo_r_median"])


def test_select_setting_prefers_the_best_metric_among_settings_with_enough_labels():
    rows = [
        {"label": "baseline", "r_cbar_common": 0.80, "frac_tr_label_min": 0.95},
        {"label": "a", "r_cbar_common": 0.90, "frac_tr_label_min": 0.50},  # too few labels
        {"label": "b", "r_cbar_common": 0.85, "frac_tr_label_min": 0.92},
    ]
    assert select_setting(rows, metric="r_cbar_common", min_frac_tr_label=0.9) == "b"
    assert select_setting(rows, metric="r_cbar_common", min_frac_tr_label=0.99) is None
