"""Plot functions return their Axes and draw what they are given (src/hcpet/viz.py)."""

import itertools
import json
import re

import matplotlib.pyplot as plt
import numpy as np

from hcpet.viz import (
    _dodge,
    html_legend,
    plot_contour_overlay,
    plot_decoded_path,
    plot_deviation_by_flicker,
    plot_dot_rows,
    plot_flicker_timeline,
    plot_identity_scatter,
    plot_loo_scores,
    plot_median_path,
    plot_paired_scores,
    plot_removal_breakdown,
    plot_run_validity,
    plot_score_strips,
    plot_step_hists,
    plot_sweep_param,
    svg_line_panel,
)


def test_plot_median_path_draws_both_axes_and_support():
    n = 50
    med = np.zeros((n, 2))
    med[10:20] = np.nan
    ax_x, ax_y = plot_median_path(med, np.ones((n, 2)), np.full(n, 12), np.ones((n, 2)), title="M")
    assert ax_x.get_title() == "M"
    assert len(ax_x.lines) == 2
    assert len(ax_y.lines) == 2
    plt.close("all")


def test_plot_removal_breakdown_stacks_one_bar_per_movie():
    per = {
        "MOVIE1": {"missing_fraction": 0.1, "dmz_fraction": 0.2},
        "MOVIE2": {"missing_fraction": 0.05, "dmz_fraction": 0.1},
    }
    ax = plot_removal_breakdown(per)
    assert len(ax.patches) == 4
    assert ax.patches[2].get_y() == 0.1  # dmz bar sits on top of missing
    plt.close("all")


def test_plot_run_validity_draws_two_histograms_and_the_threshold():
    ax = plot_run_validity(np.array([0.8, 0.9]), np.array([0.1, 0.5, 0.95]), threshold=0.25)
    assert len(ax.patches) == 40  # 20 bins x 2 groups
    assert len(ax.lines) == 1
    plt.close("all")


def test_plot_loo_scores_marks_and_names_runs_below_threshold():
    ax = plot_loo_scores({"a": 0.9, "b": 0.2, "c": float("nan"), "d": 0.7}, threshold=0.5)
    assert ax.collections[0].get_offsets().shape == (2, 2)  # a, d
    assert ax.collections[1].get_offsets().shape == (1, 2)  # b, in red
    assert [t.get_text() for t in ax.texts] == ["b"]
    plt.close("all")


def test_plot_sweep_param_one_line_per_movie_and_marks_the_baseline():
    vals = [150, 200, 250]
    per_movie = {"MOVIE1": np.array([0.8, 0.85, 0.83]), "MOVIE2": np.array([0.7, 0.72, np.nan])}
    ax = plot_sweep_param(vals, per_movie, baseline=150, ylabel="r", title="dmz_ms")
    assert len(ax.lines) == 3  # 2 movies + the baseline marker
    assert ax.get_title() == "dmz_ms"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["150", "200", "250"]
    plt.close("all")


def test_plot_flicker_timeline_draws_the_mean_and_its_band():
    n = 30
    ax = plot_flicker_timeline(np.linspace(0, 0.5, n), np.full(n, 0.05), title="M")
    assert len(ax.lines) == 1
    assert len(ax.collections) == 1
    plt.close("all")


def test_plot_deviation_by_flicker_one_line_per_movie():
    centres = np.array([0.05, 0.15, 0.4])
    ax = plot_deviation_by_flicker(
        centres, {"MOVIE1": np.array([1.0, 1.2, 1.6]), "MOVIE2": np.array([0.9, np.nan, 1.5])}
    )
    assert len(ax.lines) == 2
    plt.close("all")


def test_plot_paired_scores_uses_shared_finite_subjects_only():
    ax = plot_paired_scores(
        {"a": 0.8, "b": 0.6, "c": 0.5, "d": float("nan")},
        {"a": 0.7, "b": 0.65, "d": 0.3},
        title="AP",
    )
    assert ax.get_title() == "AP (n = 2)"
    assert ax.collections[0].get_offsets().shape == (2, 2)
    plt.close("all")


def test_plot_score_strips_draws_one_column_per_model():
    ax = plot_score_strips({"A": np.array([0.5, 0.6, np.nan]), "median": np.array([0.4, 0.45])})
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "median"]
    assert len(ax.collections) == 2
    plt.close("all")


def test_plot_decoded_path_draws_three_series_per_axis():
    a = np.random.default_rng(0).normal(size=(50, 2))
    ax_x, ax_y = plot_decoded_path(a, a, a, title="s")
    assert len(ax_x.lines) == 3 and len(ax_y.lines) == 3
    assert ax_x.get_title() == "s"
    plt.close("all")


def test_plot_paired_scores_counts_subjects_above_the_line():
    ax = plot_paired_scores({"a": 0.8, "b": 0.6, "c": 0.9}, {"a": 0.7, "b": 0.65, "c": 0.5})
    note = next(t.get_text() for t in ax.texts if "above the line" in t.get_text())
    assert note.startswith("2 of 3 above the line")
    plt.close("all")


def test_plot_score_strips_writes_medians_and_n_and_the_reference():
    ax = plot_score_strips(
        {"A": np.array([0.5, 0.7, 0.6]), "B": np.array([0.1, 0.3])},
        ref=0.55,
        ref_label="null",
        show_n=True,
    )
    texts = [t.get_text() for t in ax.texts]
    assert "0.60" in texts and "0.20" in texts and "null" in texts
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A\nn = 3", "B\nn = 2"]
    plt.close("all")


def test_plot_dot_rows_one_row_per_key_top_to_bottom():
    ax = plot_dot_rows(
        {"row1": {"m": 0.5, "n": 0.6}, "row2": {"m": 0.4}},
        styles={"m": {"color": "k"}, "n": {"color": "r"}},
        label="m",
    )
    ticks = sorted(ax.get_yticklabels(), key=lambda t: -t.get_position()[1])
    assert [t.get_text() for t in ticks] == ["row1", "row2"]  # first key on top
    plt.close("all")


def test_plot_identity_scatter_legend_carries_each_groups_n():
    g = {
        "AP": (np.array([0.1, 0.2]), np.array([0.2, 0.3])),
        "PA": (np.array([0.3]), np.array([0.1])),
    }
    ax = plot_identity_scatter(g, colors={"AP": "b", "PA": "r"}, note="x")
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["AP (n = 2)", "PA (n = 1)"]
    plt.close("all")


def test_plot_step_hists_legend_reports_n_and_median():
    ax = plot_step_hists(
        {"AP": np.array([1.0, 2.0, 3.0, np.nan]), "PA": np.array([4.0, 6.0])},
        colors={"AP": "b", "PA": "r"},
        bins=np.linspace(0, 7, 8),
    )
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["AP: n = 3, median 2.00", "PA: n = 2, median 5.00"]
    plt.close("all")


def test_plot_contour_overlay_one_contour_set_per_image():
    img = np.zeros((20, 20))
    img[5:15, 5:15] = 1
    ax = plot_contour_overlay(
        img, {"AP": img, "PA": img.T}, colors={"AP": "b", "PA": "r"}, level=0.5
    )
    assert len(ax.images) == 1
    assert len(ax.collections) >= 2
    plt.close("all")


def test_dodge_spaces_labels_and_keeps_them_in_bounds():
    out = _dodge([(100, "a"), (101, "b"), (300, "c"), (9, "d")], gap=12, lo=10, hi=400)
    ys = sorted(y for y, _ in out)
    assert all(b - a >= 12 - 1e-6 for a, b in itertools.pairwise(ys))
    assert min(ys) >= 10 and max(ys) <= 400
    assert {t: y for y, t in out}["c"] == 300  # a label with room stays put


def test_svg_line_panel_carries_series_for_the_hover_layer():
    svg = svg_line_panel(
        [
            {
                "x": [0, 1000, 2000],
                "y": [0.1, 0.2, float("nan")],
                "color": "red",
                "label": "a",
                "end": "a",
            },
            {"x": [0, 2000], "y": [0.3, 0.4], "color": "blue", "dash": True},
        ],
        x_max=2000,
        y_range=(0.0, 0.5),
        ylabel="r",
        hlines=[(0.25, "null", "green")],
        aria="test",
    )
    assert svg.count("<polyline") == 2 and 'stroke-dasharray="5 3"' in svg
    data = json.loads(
        re.search(r'data-series="([^"]*)"', svg)
        .group(1)
        .replace("&quot;", '"')
        .replace("&amp;", "&")
    )
    assert [d["label"] for d in data] == ["a"]  # unlabelled series are drawn, not listed
    assert data[0]["y"][2] is None
    assert ">null</text>" in svg and ">a</text>" in svg


def test_svg_line_panel_custom_x_ticks_and_labelled_vertical_lines():
    svg = svg_line_panel(
        [{"x": [0, 1000, 3000], "y": [2.8, 2.5, 3.0], "color": "black"}],
        x_max=3000,
        y_range=(2.4, 3.1),
        ylabel="loss",
        xticks=[(0, "1e-6"), (3000, "1e-3")],
        vlines=[(1778, "6e-5", "grey"), (1800, "L*", "grey")],
    )
    assert ">1e-6</text>" in svg and ">1e-3</text>" in svg
    assert ">0k</text>" not in svg  # the custom ticks replace the step ticks
    xs = [float(m) for m in re.findall(r'<line x1="([\d.]+)" x2="\1" y1=', svg)]
    assert len(xs) == 2 and abs(xs[1] - xs[0]) < 5
    labels = re.findall(r'<text x="[\d.]+" y="([\d.]+)"[^>]*>(6e-5|L\*)</text>', svg)
    assert len(labels) == 2 and labels[0][0] != labels[1][0]  # close labels are staggered


def test_html_legend_lists_every_item():
    out = html_legend(
        [{"label": "AP <runs>", "color": "blue"}, {"label": "ref", "color": "grey", "dash": True}]
    )
    assert out.count("<span") == 2 and "AP &lt;runs&gt;" in out
