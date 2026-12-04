"""Tests for the status-site helpers (hcpet.status, hcpet.viz.box_pair_image)."""

import numpy as np
import polars as pl

from hcpet.status import placement_state
from hcpet.viz import box_pair_image


def test_placement_state_classifies_empty_clipped_placed() -> None:
    df = pl.DataFrame(
        {
            "degenerate": [True, False, False, False],
            "error": ["", "read failed", "", ""],
            "edge_frac": [0.0, 0.0, 0.2, 0.01],
        }
    )
    assert placement_state(df)["state"].to_list() == ["empty", "empty", "clipped", "placed"]


def test_box_pair_image_shape_and_range() -> None:
    rng = np.random.default_rng(0)
    side = (rng.random((47, 29)), rng.random((47, 18)))
    img = box_pair_image(side, side, scale=2, gap=3, gutter=5)
    assert img.shape == (2 * 29 + 3 + 2 * 18, 2 * 47 * 2 + 5)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_box_pair_image_puts_high_z_at_top() -> None:
    axial = np.zeros((4, 3))
    coronal = np.zeros((4, 2))
    coronal[:, 1] = 1.0  # bright at the high-z face
    img = box_pair_image((axial, coronal), (axial, coronal), scale=1, gap=1, gutter=1)
    # coronal block starts after 3 axial rows + 1 gap row; its first row is z_hi
    assert img[4, 0] == 1.0 and img[5, 0] == 0.0


def test_box_ortho_tile_layout() -> None:
    from hcpet.viz import box_ortho_tile

    mean = np.zeros((5, 4, 3))
    mean[1, 2, 2] = 1.0  # one bright voxel at the top (z = 2) of the box
    mean[0, 0, 0] = 0.5
    t = box_ortho_tile(mean, gap=1, background=0.25)
    assert t.shape == (4 + 1 + 3, 5 + 1 + 4)
    # coronal block (rows 5..7): high z is its first row → voxel at column x = 1
    assert t[5, 1] == t.max()
    # sagittal block (rows 5..7, columns 6..9): first row, column y = 2
    assert t[5, 6 + 2] == t.max()
    # the unused top-right corner stays background
    assert t[0, 9] == 0.25


def test_box_slice_strip_top_slice_first() -> None:
    from hcpet.viz import box_slice_strip

    mean = np.zeros((3, 2, 4))
    mean[:, :, 3] = 1.0
    mean[0, 0, 0] = 0.5
    s = box_slice_strip(mean, cols=2, gap=1)
    assert s.shape == (2 * 2 + 1, 2 * 3 + 1)
    assert s[:2, :3].min() == 1.0  # first tile is z = 3, the top slice


def test_pack_atlas_positions() -> None:
    from hcpet.viz import pack_atlas

    tiles = [np.full((2, 3), float(i) / 10) for i in range(5)]
    a = pack_atlas(tiles, cols=2, pad=1, background=0.9)
    assert a.shape == (3 * 4, 2 * 5)
    assert a[2 * 4 + 1, 0 * 5 + 1] == 0.4  # tile 4: row 2, col 0
    assert a[0, 0] == 0.9


def test_slim_report_swaps_inline_plotly_for_cdn() -> None:
    from hcpet.status import slim_report

    bundle = "<script>/**\n* plotly.js v3.6.0\n* Copyright\n*/\nwindow.Plotly = Plotly;</script>"
    html = (
        '<html>\n<head><meta charset="utf-8" /></head>\n<body><script>window.PlotlyConfig = {};'
        f"</script>\n{bundle}<div id='g'></div><script>Plotly.newPlot('g', []);</script></body></html>"
    )
    out = slim_report(html, title="run <1>")
    assert "Copyright" not in out
    assert '<script src="https://cdn.plot.ly/plotly-3.6.0.min.js" charset="utf-8"></script>' in out
    assert "Plotly.newPlot('g', [])" in out and "window.PlotlyConfig" in out
    assert out.startswith("<!DOCTYPE html>")
    assert "<title>run &lt;1&gt;</title>" in out


def test_slim_report_rejects_html_without_bundle() -> None:
    import pytest

    from hcpet.status import slim_report

    with pytest.raises(ValueError, match="plotly"):
        slim_report("<html><body>no plotly here</body></html>")
