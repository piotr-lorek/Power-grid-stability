"""EDA helpers on hand-built examples (nine rows: terciles at 3.667 and 6.333, three rows per band)."""

import pandas as pd
import pytest

from gridhybrid import eda
from gridhybrid.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize(("rates", "expected"), [
    ([0.1, 0.2, 0.3], "increasing"),
    ([0.9, 0.5, 0.1], "decreasing"),
    ([0.1, 0.3, 0.2], "non-monotone"),
    ([0.3, 0.1, 0.2], "non-monotone"),
    ([0.2, 0.2, 0.3], "non-monotone"),      # a tie is not a strict increase
])
def test_direction(rates, expected):
    assert eda._direction(rates) == expected


@pytest.fixture
def train(cfg):
    """v = 1..9 with y = 0,0,1 | 0,1,1 | 1,1,1: unstable rate 1/3, 2/3, 1 over the bands of v."""
    v = list(range(1, 10))
    frame = pd.DataFrame({"y": [0, 0, 1, 0, 1, 1, 1, 1, 1]})
    for col in cfg.eda.direction_features:
        frame[col] = v
    frame["tau1"] = [10 - x for x in v]                       # reversed: rates fall from 1 to 1/3
    frame["g1"] = [4, 5, 6, 1, 2, 3, 7, 8, 9]                 # low band holds rows 4-6, mid holds rows 1-3
    return frame


def test_direction_table_thresholds_rates_and_direction(cfg, train):
    table = eda.direction_table(train, cfg).set_index("feature")
    assert list(table.index) == list(cfg.eda.direction_features)
    row = table.loc["tau_c_mean"]
    assert (row["q_low"], row["q_high"]) == (pytest.approx(1 + 8 / 3), pytest.approx(1 + 16 / 3))
    assert (row["rate_low"], row["rate_mid"], row["rate_high"]) == (pytest.approx(1 / 3), pytest.approx(2 / 3), 1.0)
    assert row["gap_high_minus_low"] == pytest.approx(2 / 3)
    assert row["direction"] == "increasing"
    reversed_row = table.loc["tau1"]
    assert reversed_row["rate_low"] == 1.0 and reversed_row["rate_high"] == pytest.approx(1 / 3)
    assert reversed_row["direction"] == "decreasing"
    assert table.loc["g1", "direction"] == "non-monotone"
    assert table.loc["g1", "gap_high_minus_low"] == pytest.approx(1 / 3)


def test_unstable_rate_by_tercile_counts(cfg, train):
    out = eda.unstable_rate_by_tercile(train, "tau_c_mean", cfg)
    assert out["band"].tolist() == ["low", "mid", "high"]
    assert out["n"].tolist() == [3, 3, 3]
    assert out["n_unstable"].tolist() == [1, 2, 3]


def test_tercile_bands_are_inclusive_at_both_thresholds():
    bands = eda.tercile_bands(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 2.0, 4.0)
    assert bands.astype(str).tolist() == ["low", "low", "mid", "high", "high"]


def test_tercile_heatmap_one_row_per_cell(cfg):
    """tau = 1..9 and g a permutation, so each of the nine (tau band, g band) cells holds one row."""
    table = pd.DataFrame({"tau": range(1, 10), "g": [1, 4, 7, 2, 5, 8, 3, 6, 9],
                          "y": [1, 0, 0, 0, 1, 0, 0, 0, 1]})
    rate, count = eda.tercile_heatmap(table, "tau", "g", cfg)
    assert list(rate.index.astype(str)) == list(rate.columns.astype(str)) == ["low", "mid", "high"]
    assert rate.index.name == "tau" and rate.columns.name == "g"
    assert (count.to_numpy() == 1).all()
    assert rate.to_numpy().tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_tercile_heatmap_averages_rows_in_a_cell(cfg):
    """Six rows in the low-low cell with four unstable: rate 2/3."""
    table = pd.DataFrame({"tau": [1] * 6 + [5, 9, 9], "g": [1] * 6 + [5, 9, 9], "y": [1, 1, 1, 1, 0, 0, 0, 1, 1]})
    rate, count = eda.tercile_heatmap(table, "tau", "g", cfg)
    assert count.iloc[0, 0] == 6
    assert rate.iloc[0, 0] == pytest.approx(4 / 6)
