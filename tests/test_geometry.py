"""The units/coordinate contract — the project's top correctness guard (docs/PLAN.md)."""

from pathlib import Path

import numpy as np
import pytest

from hcpet.errors import GeometryError
from hcpet.geometry import ScreenGeometry

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_screen_center_maps_to_origin(offline_geometry):
    """A fixation at the screen centre is (0, 0) dva."""
    cx, cy = offline_geometry.width_px / 2, offline_geometry.height_px / 2
    x_dva, y_dva = offline_geometry.pix2dva(np.array([cx]), np.array([cy]))
    np.testing.assert_allclose(x_dva, [0.0], atol=1e-9)
    np.testing.assert_allclose(y_dva, [0.0], atol=1e-9)


def test_y_axis_points_up(offline_geometry):
    """Pixels above centre (smaller y_px, +y down) become POSITIVE y_dva (+y up)."""
    cx = offline_geometry.width_px / 2
    cy = offline_geometry.height_px / 2
    _, y_dva = offline_geometry.pix2dva(np.array([cx]), np.array([cy - 100]))
    assert y_dva[0] > 0


def test_offline_scale_is_about_81_px_per_deg(offline_geometry):
    """Validated offline scale ~81 px/deg (rejecting the legacy 48 px/deg)."""
    assert 78.0 < offline_geometry.px_per_deg_at_center() < 84.0


@pytest.mark.parametrize("geom_fixture", ["offline_geometry", "hcp_geometry_filled"])
def test_pix_dva_roundtrip_both_cohorts(geom_fixture, request):
    """px -> dva -> px is identity in BOTH cohorts (the cross-cohort guard)."""
    geom: ScreenGeometry = request.getfixturevalue(geom_fixture)
    rng = np.random.default_rng(1)
    x_px = rng.uniform(0, geom.width_px, size=200)
    y_px = rng.uniform(0, geom.height_px, size=200)
    x_dva, y_dva = geom.pix2dva(x_px, y_px)
    x_back, y_back = geom.dva2pix(x_dva, y_dva)
    np.testing.assert_allclose(x_back, x_px, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(y_back, y_px, rtol=1e-9, atol=1e-6)


def test_deepmreye_label_roundtrip(hcp_geometry_filled):
    """A fixation survives the round-trip into a deepMReye label (dva, screen-centred)."""
    # deepMReye labels ARE screen-centred dva, so the contract is: pix -> dva (label)
    # -> pix recovers the pixel. (Guards the A->B handoff sign/scale.)
    x_px, y_px = np.array([300.0, 700.0]), np.array([200.0, 600.0])
    label_x, label_y = hcp_geometry_filled.pix2dva(x_px, y_px)
    x_back, y_back = hcp_geometry_filled.dva2pix(label_x, label_y)
    np.testing.assert_allclose(x_back, x_px, atol=1e-6)
    np.testing.assert_allclose(y_back, y_px, atol=1e-6)


def test_unknown_hcp_geometry_raises():
    """The committed HCP geometry has unknown physical size -> conversion must raise."""
    hcp = ScreenGeometry.from_yaml(REPO_ROOT / "configs" / "geometry" / "hcp.yaml")
    with pytest.raises(GeometryError, match="unknown physical geometry"):
        hcp.pix2dva(np.array([512.0]), np.array([384.0]))


def test_offline_yaml_loads_and_converts():
    """The committed offline geometry is complete and usable."""
    offline = ScreenGeometry.from_yaml(REPO_ROOT / "configs" / "geometry" / "offline.yaml")
    x_dva, _ = offline.pix2dva(np.array([offline.width_px / 2]), np.array([offline.height_px / 2]))
    np.testing.assert_allclose(x_dva, [0.0], atol=1e-9)
