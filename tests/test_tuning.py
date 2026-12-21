"""Tuning tests: grid order, selection with rounding and tie-breaks, trial 0 = baseline."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from gridhybrid.config import load_config
from gridhybrid.train import train_from_config
from gridhybrid.tuning import grid_trials, run_grid, select_trial


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_grid_is_4_full_batch_trials_in_fixed_order(cfg):
    trials = grid_trials(cfg)
    assert [(t["trial"], t["width"], t["lr"], t["batch_size"]) for t in trials] == [
        (0, 16, 0.001, "full"), (1, 16, 0.01, "full"), (2, 32, 0.001, "full"), (3, 32, 0.01, "full")]
    t0 = trials[0]
    assert (t0["width"], t0["lr"]) == (cfg.mlp_baseline.hidden_width, cfg.mlp_baseline.learning_rate)


def _trials(rows):
    return pd.DataFrame(rows, columns=["trial", "width", "val_macro_f1"])


def test_select_clear_winner(cfg):
    assert select_trial(_trials([(0, 16, 0.80), (1, 16, 0.82), (2, 32, 0.85), (3, 32, 0.84)]), cfg) == 2


def test_tie_after_rounding_goes_to_smaller_width(cfg):
    # 0.81236 and 0.81244 both round to 0.8124 -> tie -> width 16 (trial 1) beats width 32 (trial 2)
    t = _trials([(0, 16, 0.80), (1, 16, 0.81236), (2, 32, 0.81244), (3, 32, 0.70)])
    assert select_trial(t, cfg) == 1


def test_tie_same_width_goes_to_lower_trial(cfg):
    t = _trials([(0, 16, 0.90001), (1, 16, 0.90004), (2, 32, 0.85), (3, 32, 0.85)])
    assert select_trial(t, cfg) == 0


def test_run_grid_trial0_reproduces_baseline_and_logs(cfg):
    short = dataclasses.replace(cfg, mlp_baseline=dataclasses.replace(cfg.mlp_baseline, epochs=5))
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 15)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.float32)
    grid = run_grid(X[:70], y[:70], X[70:], y[70:], short)
    base = train_from_config(X[:70], y[:70], X[70:], y[70:], short.mlp_baseline, seed=short.seed)
    for k, v in base.model.state_dict().items():
        assert torch.equal(v, grid.runs[0].model.state_dict()[k])
    assert list(grid.trials.columns) == ["trial", "width", "lr", "batch_size", "epochs_run", "train_loss_final",
                                         "val_loss_final", "val_macro_f1", "val_accuracy", "runtime_s", "selected"]
    assert grid.trials["selected"].sum() == 1
    assert (grid.trials["epochs_run"] == 5).all()
