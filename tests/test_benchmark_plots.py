"""Benchmark figures: PNG written, hand-checked bins, and the plotted numbers are the table numbers."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

from gridhybrid import benchmark_plots as bp
from gridhybrid.delay_gain import DelayGainRule

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def cfg(make_config, tmp_path):
    cfg = make_config(n_rows=60)[0]
    return replace(cfg, plots=replace(cfg.plots, figures_dir=tmp_path / "figs"))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _assert_png(cfg, name):
    path = cfg.plots.figures_dir / name
    assert path.is_file() and path.stat().st_size > 1000
    assert path.read_bytes()[:8] == PNG_MAGIC


def test_reliability_bins_hand_example():
    # bin 1 (0.1-0.2): p .1 and .1, rate 0 ; bin 9: p .9 and 1.0 (last bin), rate .5
    rel = bp.reliability_bins([0, 0, 1, 0], [0.1, 0.1, 0.9, 1.0], bins=10)
    assert rel["n"].tolist() == [2, 2]
    assert rel["mean_p"].tolist() == pytest.approx([0.1, 0.95])
    assert rel["rate"].tolist() == [0.0, 0.5]


def test_model_comparison_plots_means_and_sds_best_on_top(cfg):
    models = pd.DataFrame({"seed": [1, 2, 1, 2], "model": ["tuned_mlp"] * 2 + ["symmetric_net"] * 2,
                           "accuracy": [0.90, 0.92, 0.96, 0.98]})
    fig = bp.plot_model_comparison(models, cfg)
    ax = fig.axes[0]
    xs, ys = ax.lines[0].get_xdata(), ax.lines[0].get_ydata()
    assert list(xs) == pytest.approx([0.91, 0.97]) and list(ys) == [0, 1]          # best model has the top row
    assert [t.get_text() for t in ax.get_yticklabels()] == ["tuned MLP", "symmetric net"]
    fig.canvas.draw()
    for pos, tick in zip(ax.get_xticks(), ax.get_xticklabels(), strict=True):
        if ax.get_xlim()[0] <= pos <= ax.get_xlim()[1]:
            assert tick.get_text() == f"{100 * pos:.0f}%" and float(tick.get_text()[:-1]) == pytest.approx(100 * pos)
    _assert_png(cfg, "bench_model_comparison.png")


def test_risk_coverage_has_curves_and_hybrid_markers_at_mean_coordinates(cfg):
    risk = pd.DataFrame([{"seed": s, "model": m, "coverage": c, "accuracy": a}
                         for s in (1, 2) for m in ("tuned_mlp", "symmetric_net", "hist_gradient_boosting")
                         for c, a in ((0.5, 1.0), (1.0, 0.9))])
    ab = pd.DataFrame({"seed": [1, 2], "model": "tuned_mlp", "rule_set": "original",
                       "coverage": [0.8, 0.9], "accuracy_decided": [0.95, 0.97]})
    fig = bp.plot_risk_coverage(risk, ab, cfg)
    ax = fig.axes[0]
    assert len(ax.lines) == 3
    points = np.vstack([c.get_offsets() for c in ax.collections
                        if isinstance(c, PathCollection) and len(c.get_offsets())])
    assert points.tolist() == [pytest.approx([85.0, 96.0])]                         # x coverage, y accuracy, in %
    _assert_png(cfg, "bench_risk_coverage.png")


def test_delay_gain_histogram_marks_both_cutoffs(cfg):
    train = pd.DataFrame({f"{c}{i}": 1.0 for c in ("tau", "g") for i in range(1, 5)}, index=range(20))
    train["tau1"] = np.linspace(1, 5, 20)
    train["y"] = [0] * 10 + [1] * 10
    rule = DelayGainRule(unstable_cutoff=4.0, stable_cutoff=2.0, stable_quantile=0.2)
    fig = bp.plot_delay_gain_histogram(train, rule, cfg)
    ax = fig.axes[0]
    assert sorted(line.get_xdata()[0] for line in ax.lines) == [2.0, 4.0]
    _assert_png(cfg, "bench_delay_gain_hist.png")


def test_reliability_plot_one_panel_per_model(cfg):
    df = pd.DataFrame({"y_true": [0, 0, 1, 1], "p_unstable": [0.1, 0.3, 0.7, 0.9]})
    fig = bp.plot_reliability({"a": df, "b": df}, cfg)
    assert len(fig.axes) == 2
    assert all(any(t.get_text().startswith("ECE") for t in ax.texts) for ax in fig.axes)
    _assert_png(cfg, "bench_reliability.png")


def test_boundary_accuracy_plots_mean_per_quintile(cfg):
    boundary = pd.DataFrame([{"seed": s, "model": m, "quintile": q, "accuracy": a + d}
                             for s, d in ((1, -0.01), (2, 0.01)) for m in ("tuned_mlp", "symmetric_net")
                             for q, a in ((1, 0.8), (2, 0.9))])
    fig = bp.plot_boundary_accuracy(boundary, cfg)
    ys = [tuple(c.lines[0].get_ydata()) for c in fig.axes[0].containers]          # one data line per model
    assert ys == [pytest.approx((80.0, 90.0))] * 2
    _assert_png(cfg, "bench_boundary_accuracy.png")


def test_importance_averages_repeats_then_seeds(cfg):
    imp = pd.DataFrame({"seed": [1, 1, 2, 2], "group": ["consumer_tau"] * 4, "repeat": [0, 1, 0, 1],
                        "accuracy_drop": [0.1, 0.3, 0.3, 0.5]})               # seed means 0.2 and 0.4
    fig = bp.plot_importance(imp, cfg)
    assert [p.get_width() for p in fig.axes[0].patches] == pytest.approx([30.0])
    _assert_png(cfg, "bench_importance.png")
