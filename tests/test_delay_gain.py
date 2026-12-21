"""The delay-gain rule: value, quantile cut-offs and the stable-side search, with hand-checked numbers."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from gridhybrid.config import load_config
from gridhybrid.delay_gain import delay_gain, fit_delay_gain_rule
from gridhybrid.hybrid import decide


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _frame(values) -> pd.DataFrame:
    """One row per value: tau1 = value, g1 = 1, every other product is zero."""
    values = np.asarray(values, dtype=float)
    zeros = np.zeros_like(values)
    return pd.DataFrame({"tau1": values, "tau2": zeros, "tau3": zeros, "tau4": zeros,
                         "g1": np.ones_like(values), "g2": zeros, "g3": zeros, "g4": zeros})


def test_delay_gain_sums_the_four_products():
    df = pd.DataFrame({"tau1": [1.0], "tau2": [2.0], "tau3": [3.0], "tau4": [4.0],
                       "g1": [0.5], "g2": [0.5], "g3": [1.0], "g4": [2.0]})
    # 0.5 + 1 + 3 + 8
    assert delay_gain(df).tolist() == [12.5]


def test_delay_gain_ignores_leak_columns():
    df = _frame([2.0])
    leaky = df.assign(stab=-99.0, stabf="stable", p1=7.0)
    assert delay_gain(leaky).tolist() == delay_gain(df).tolist() == [2.0]


def test_stable_side_takes_the_largest_quantile_with_enough_precision(cfg):
    values = np.arange(1, 101)
    y = (values > 30).astype(int)               # values 1..30 are stable
    rule = fit_delay_gain_rule(_frame(values), y, cfg.extended.delay_gain)
    # q(0.31) = 31.69 -> 31 rows, 30 stable (0.968). q(0.32) -> 32 rows, 30/32 = 0.9375 fails.
    assert rule.stable_quantile == pytest.approx(0.31)
    assert rule.stable_cutoff == pytest.approx(31.69)
    assert rule.unstable_cutoff == pytest.approx(np.quantile(values, 2 / 3))
    assert rule.unstable_cutoff == pytest.approx(67.0)


def test_predictions_are_stable_unstable_or_uncertain(cfg):
    values = np.arange(1, 101)
    rule = fit_delay_gain_rule(_frame(values), (values > 30).astype(int), cfg.extended.delay_gain)
    pred = rule.predict(_frame([31.0, 31.69, 32.0, 50.0, 66.9, 67.0, 90.0]))
    assert pred == [0, 0, "uncertain", "uncertain", "uncertain", 1, 1]


def test_empty_stable_side_when_no_quantile_qualifies(cfg):
    values = np.arange(1, 101)
    y = values % 2                               # precision of stable is about 0.5 everywhere
    rule = fit_delay_gain_rule(_frame(values), y, cfg.extended.delay_gain)
    assert rule.stable_cutoff is None and rule.stable_quantile is None
    pred = rule.predict(_frame([1.0, 50.0, 100.0]))
    assert pred == ["uncertain", "uncertain", 1]


def test_precision_threshold_comes_from_config(cfg):
    values = np.arange(1, 101)
    y = (values > 30).astype(int)
    strict = replace(cfg.extended.delay_gain, min_stable_precision=1.0)
    rule = fit_delay_gain_rule(_frame(values), y, strict)
    assert rule.stable_quantile == pytest.approx(0.3)   # 30 rows, all stable; 0.31 has one unstable


def test_output_works_with_the_hybrid_policy(cfg):
    values = np.arange(1, 101)
    rule = fit_delay_gain_rule(_frame(values), (values > 30).astype(int), cfg.extended.delay_gain)
    actions = [decide(pred, 0.5, cfg.hybrid)[0] for pred in rule.predict(_frame([10.0, 50.0, 90.0]))]
    assert actions == ["review", "review", "accept"]     # 10 vs p=0.5 -> class 1 disagrees


def test_fit_does_not_touch_the_input_frame(cfg):
    df = _frame(np.arange(1, 101))
    before = df.copy()
    fit_delay_gain_rule(df, (np.arange(1, 101) > 30).astype(int), cfg.extended.delay_gain)
    pd.testing.assert_frame_equal(df, before)


def test_grid_is_the_configured_one(cfg):
    grid = cfg.extended.delay_gain.stable_quantiles
    assert grid[0] == 0.05 and grid[-1] == 0.33 and len(grid) == 29
