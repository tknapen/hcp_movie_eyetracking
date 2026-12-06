"""Plot functions return their Axes and draw what they are given (src/hcpet/viz.py)."""

import matplotlib.pyplot as plt
import numpy as np

from hcpet.viz import (
    plot_decoded_path,
    plot_deviation_by_flicker,
    plot_flicker_timeline,
    plot_loo_scores,
    plot_median_path,
    plot_paired_scores,
    plot_removal_breakdown,
    plot_run_validity,
    plot_score_strips,
    plot_sweep_param,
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
