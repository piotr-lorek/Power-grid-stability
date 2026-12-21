"""Every figure function writes a non-empty PNG and builds the expected axes and bars."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from gridhybrid import metrics, plots
from gridhybrid.run import load_system_outputs

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def cfg(make_config):
    return make_config(n_rows=60)[0]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _assert_png(cfg, name):
    path = cfg.plots.figures_dir / name
    assert path.is_file() and path.stat().st_size > 1000
    assert path.read_bytes()[:8] == PNG_MAGIC


def _bar_heights(ax):
    return [p.get_height() for container in ax.containers for p in container]


def test_class_balance(cfg):
    counts = pd.DataFrame({"split": ["train", "val", "test", "all"], "n_stable": [4, 2, 1, 7],
                           "n_unstable": [6, 3, 2, 11]})
    fig = plots.plot_class_balance(counts, cfg)
    assert len(fig.axes) == 1
    assert _bar_heights(fig.axes[0]) == [4, 2, 1, 6, 3, 2]     # the "all" row is not drawn
    _assert_png(cfg, "eda_class_balance.png")


def test_feature_histograms_hide_spare_cells(cfg):
    train = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 12)), columns=[f"f{i}" for i in range(12)])
    train["y"] = [0, 1] * 20
    fig = plots.plot_feature_histograms(train, [f"f{i}" for i in range(12)], cfg)
    assert len(fig.axes) == 15
    assert sum(ax.get_visible() for ax in fig.axes) == 12
    _assert_png(cfg, "eda_histograms.png")


def test_tercile_rates(cfg):
    directions = pd.DataFrame({"feature": ["a", "b"], "rate_low": [0.2, 0.9], "rate_mid": [0.5, 0.5],
                               "rate_high": [0.8, 0.1], "direction": ["increasing", "decreasing"]})
    fig = plots.plot_tercile_rates(directions, 0.6, cfg)
    assert len(fig.axes) == 2
    assert _bar_heights(fig.axes[1]) == [0.9, 0.5, 0.1]
    _assert_png(cfg, "eda_tercile_rates.png")


def test_tercile_heatmap(cfg):
    labels = pd.CategoricalIndex(["low", "mid", "high"])
    rate = pd.DataFrame(np.arange(9).reshape(3, 3) / 8, index=labels.rename("tau"), columns=labels.rename("g"))
    count = pd.DataFrame(np.full((3, 3), 5), index=rate.index, columns=rate.columns)
    fig = plots.plot_tercile_heatmap(rate, count, "heat.png", cfg)
    assert len(fig.axes) == 2                                   # the map and its colour bar
    assert fig.axes[0].images[0].get_array().shape == (3, 3)
    assert sum(t.get_text().endswith("n=5") for t in fig.axes[0].texts) == 9
    _assert_png(cfg, "heat.png")


def test_loss_curves(cfg):
    history = pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [0.9, 0.5, 0.3], "val_loss": [1.0, 0.6, 0.4]})
    fig = plots.plot_loss_curves({"one": history, "two": history}, cfg)
    assert len(fig.axes) == 2
    assert all(len(ax.lines) == 2 for ax in fig.axes)
    assert [t.get_text() for t in fig.axes[0].texts] == ["0.300", "0.400"]
    _assert_png(cfg, "loss_curves.png")


def test_outcomes_stacked(cfg):
    results = pd.DataFrame({"label": ["A", "B"], "n": [10, 10], "correct": [6, 8], "incorrect": [2, 1],
                            "reviews": [2, 1]})
    fig = plots.plot_outcomes_stacked(results, cfg, name="stack.png")
    assert len(fig.axes) == 1
    assert _bar_heights(fig.axes[0]) == [6, 8, 2, 1, 2, 1]
    assert [t.get_text() for t in fig.axes[0].texts if t.get_text().startswith("N=")] == ["N=10", "N=10"]
    _assert_png(cfg, "stack.png")


def test_grid_model(cfg):
    fig = plots.plot_grid_model(cfg)
    assert len(fig.axes) == 2
    _assert_png(cfg, "grid_model.png")


def test_coverage_accuracy_draws_five_systems_and_two_open_markers(pipeline, tmp_path):
    cfg = pipeline[0]
    cfg = replace(cfg, plots=replace(cfg.plots, figures_dir=tmp_path))
    outputs = load_system_outputs(cfg, "test")
    results = metrics.results_table(outputs)
    no_rules = metrics.no_rules_table(outputs, cfg.hybrid)
    fig = plots.plot_coverage_accuracy(results, no_rules, cfg)
    assert len(fig.axes) == 1
    offsets = np.vstack([c.get_offsets() for c in fig.axes[0].collections if len(c.get_offsets())])
    assert len(offsets) == 7
    expected = [(100 * r["coverage"], 100 * r["accuracy_decided"]) for _, r in results.iterrows()]
    expected += [(100 * r["coverage"], 100 * r["accuracy_decided"])
                 for _, r in no_rules[no_rules["label"].str.contains("no rules")].iterrows()]
    # x is coverage and y is accuracy (a swap would break this), in percent
    assert sorted(map(tuple, np.round(offsets, 6))) == sorted(map(tuple, np.round(expected, 6)))
    assert (tmp_path / "coverage_accuracy.png").stat().st_size > 1000
