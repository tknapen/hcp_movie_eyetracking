"""Config loading (src/hcpet/config.py): the conservative block must be read, not assumed."""

import pytest
import yaml

from hcpet.config import ConservativeParams, load_conservative_config
from hcpet.errors import ConfigError


def test_load_conservative_config_matches_committed_yaml():
    """The PI's decisions of 2026-12-04 are the committed baseline."""
    p = load_conservative_config()
    assert p == ConservativeParams(
        dmz_ms=150.0,
        max_speed_deg_s=1000.0,
        speed_window_ms=11.0,
        min_valid_fraction=0.5,
        min_contrib=10,
        contrib_min_tr_frac=0.25,
        test_min_content_frac=0.5,
        min_scored_trs=100,
        edge_inclusive=True,
        flicker_mode="diagnostic",
        flicker_tr_max_fraction=0.5,
        centring="median",
        clock_tol_ms=5.0,
        truth_pool="good",
    )


def test_load_conservative_config_rejects_missing_and_unknown_keys(tmp_path):
    bad = tmp_path / "qa.yaml"
    bad.write_text("conservative:\n  dmz_ms: 250\n")
    with pytest.raises(ConfigError, match="lacks keys"):
        load_conservative_config(bad)
    block = {**ConservativeParams().model_dump(), "typo_key": 1}
    bad.write_text(yaml.safe_dump({"conservative": block}))
    with pytest.raises(ConfigError, match="invalid"):
        load_conservative_config(bad)
    bad.write_text("thresholds: {}\n")
    with pytest.raises(ConfigError, match="no `conservative:` block"):
        load_conservative_config(bad)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dmz_ms", 100.0),  # the PI's floor: at least 150 ms on both sides
        ("min_valid_fraction", 0.4),  # only TRs with OVER 50% valid samples enter
        ("min_valid_fraction", 1.0),  # would keep nothing
        ("flicker_mode", "mask"),
        ("centring", "mean"),
        ("truth_pool", "all"),
    ],
)
def test_conservative_params_reject_values_outside_the_pi_decisions(key, value):
    with pytest.raises(ValueError, match=key):
        ConservativeParams(**{key: value})


def test_conservative_variant_validates_and_keeps_the_rest():
    from hcpet.config import conservative_variant

    base = ConservativeParams()
    v = conservative_variant(base, dmz_ms=250, truth_pool="usable")
    assert (v.dmz_ms, v.truth_pool) == (250.0, "usable")
    assert v.max_speed_deg_s == base.max_speed_deg_s
    with pytest.raises(ValueError, match="dmz_ms"):
        conservative_variant(base, dmz_ms=50)
    with pytest.raises(ValueError, match="no_such_key"):
        conservative_variant(base, no_such_key=1)


def test_parse_overrides_reads_yaml_scalars():
    from hcpet.config import parse_overrides

    got = parse_overrides(["dmz_ms=200", "truth_pool=usable", "edge_inclusive=false"])
    assert got == {"dmz_ms": 200, "truth_pool": "usable", "edge_inclusive": False}
    with pytest.raises(ValueError, match="key=value"):
        parse_overrides(["dmz_ms"])
