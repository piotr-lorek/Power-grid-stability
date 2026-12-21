"""Data tests: leakage guard, label, validation, split, derived features, scaler, EDA bands.

Numbers in the hand-made examples are checked by hand in the comments.
"""

import numpy as np
import pandas as pd
import pytest

from gridhybrid import data, eda, features
from gridhybrid.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def make_raw(rows: list[dict]) -> pd.DataFrame:
    """Valid raw rows from partial specs: p1 balances p2..p4, stab sign matches stabf."""
    base = dict(tau1=5.0, tau2=5.0, tau3=5.0, tau4=5.0, p2=-1.0, p3=-1.0, p4=-1.0,
                g1=0.5, g2=0.5, g3=0.5, g4=0.5, stabf="stable")
    out = []
    for r in rows:
        row = {**base, **r}
        row["p1"] = -(row["p2"] + row["p3"] + row["p4"])
        row["stab"] = 0.01 if row["stabf"] == "unstable" else -0.01
        out.append(row)
    df = pd.DataFrame(out)[["tau1", "tau2", "tau3", "tau4", "p1", "p2", "p3", "p4",
                            "g1", "g2", "g3", "g4", "stab", "stabf"]]
    df.insert(0, "row_id", np.arange(len(df)))
    return df


# --- Leakage guard (hard invariant) -------------------------------------------

def test_feature_list_excludes_stab_stabf_p1(cfg):
    cols = data.feature_columns(cfg)
    assert len(cols) == 15
    for leak in ("stab", "stabf", "p1"):
        assert leak not in cols


def test_feature_table_contains_no_leak_column(cfg):
    raw = make_raw([{"stabf": "unstable"}, {}, {}])
    split_df = pd.DataFrame({"row_id": [0, 1, 2], "split": ["train", "val", "test"]})
    table = features.build_feature_table(raw, split_df, cfg)
    assert {"stab", "stabf", "p1"}.isdisjoint(table.columns)
    assert list(table.columns) == ["row_id", "split", "y", *data.feature_columns(cfg)]


# --- Label --------------------------------------------------------------------

def test_label_unstable_is_one(cfg):
    raw = make_raw([{"stabf": "unstable"}, {"stabf": "stable"}, {"stabf": "unstable"}])
    assert data.make_label(raw, cfg).tolist() == [1, 0, 1]


# --- Validation ---------------------------------------------------------------

def test_validate_accepts_clean_frame(cfg):
    data.validate_raw(make_raw([{}, {"stabf": "unstable"}]), cfg)


@pytest.mark.parametrize("breakage", ["stab_sign", "nan", "energy", "label"])
def test_validate_rejects_broken_frame(cfg, breakage):
    df = make_raw([{}, {"stabf": "unstable"}])
    if breakage == "stab_sign":
        df.loc[0, "stab"] = 0.5          # positive stab but label "stable"
    elif breakage == "nan":
        df.loc[1, "g3"] = np.nan
    elif breakage == "energy":
        df.loc[0, "p1"] += 0.1
    else:
        df.loc[0, "stabf"] = "maybe"
    with pytest.raises(AssertionError):
        data.validate_raw(df, cfg)


# --- Duplicate / permutation check --------------------------------------------

def test_permutation_key_detects_consumer_swap(cfg):
    a = {"tau2": 1.0, "tau3": 2.0, "tau4": 3.0, "p2": -0.6, "p3": -0.7, "p4": -0.8,
         "g2": 0.1, "g3": 0.2, "g4": 0.3}
    # Same grid with consumers 2 and 4 swapped: physically identical.
    b = {"tau2": 3.0, "tau3": 2.0, "tau4": 1.0, "p2": -0.8, "p3": -0.7, "p4": -0.6,
         "g2": 0.3, "g3": 0.2, "g4": 0.1}
    c = {**a, "g2": 0.9}                 # genuinely different grid
    counts = data.duplicate_counts(make_raw([a, b, c]), cfg)
    assert counts == {"exact_duplicates": 0, "permutation_key_duplicates": 1}


# --- Split --------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_labels():
    # 1000 rows, 640 unstable (64 %), shuffled deterministically.
    y = np.array([1] * 640 + [0] * 360)
    rng = np.random.default_rng(0)
    rng.shuffle(y)
    return pd.DataFrame({"row_id": np.arange(1000), "y": y})


def test_split_sizes_disjoint_and_covering(cfg, synthetic_labels):
    s = data.make_split(synthetic_labels["row_id"], synthetic_labels["y"], cfg)
    assert s["split"].value_counts().to_dict() == {"train": 600, "val": 200, "test": 200}
    assert s["row_id"].is_unique
    assert sorted(s["row_id"]) == list(range(1000))


def test_split_is_stratified(cfg, synthetic_labels):
    s = data.make_split(synthetic_labels["row_id"], synthetic_labels["y"], cfg)
    counts = data.split_counts(s, synthetic_labels).set_index("split")
    # 64 % of 600 / 200 / 200 = 384 / 128 / 128 exactly.
    assert counts.loc[["train", "val", "test"], "n_unstable"].tolist() == [384, 128, 128]
    overall = counts.loc["all", "pct_unstable"]
    for name in ("train", "val", "test"):
        assert abs(counts.loc[name, "pct_unstable"] - overall) <= cfg.split.class_rate_tolerance_pp


def test_split_is_reproducible(cfg, synthetic_labels):
    a = data.make_split(synthetic_labels["row_id"], synthetic_labels["y"], cfg)
    b = data.make_split(synthetic_labels["row_id"], synthetic_labels["y"], cfg)
    pd.testing.assert_frame_equal(a, b)


def test_save_split_refuses_a_different_split(cfg, synthetic_labels, tmp_path):
    path = tmp_path / "split.csv"
    s = data.make_split(synthetic_labels["row_id"], synthetic_labels["y"], cfg)
    data.save_split(s, path)
    data.save_split(s, path)             # identical: allowed, no-op
    changed = s.copy()
    changed.loc[0, "split"] = "test" if changed.loc[0, "split"] != "test" else "train"
    with pytest.raises(RuntimeError, match="--output-dir"):
        data.save_split(changed, path)


def test_split_counts_hand_example():
    split_df = pd.DataFrame({"row_id": [0, 1, 2, 3, 4], "split": ["train", "train", "train", "val", "test"]})
    labels = pd.DataFrame({"row_id": [4, 3, 2, 1, 0], "y": [1, 0, 1, 1, 0]})  # unordered on purpose
    c = data.split_counts(split_df, labels).set_index("split")
    # train rows 0,1,2 -> y 0,1,1 ; val row 3 -> 0 ; test row 4 -> 1
    assert c.loc["train", ["n", "n_unstable", "n_stable"]].tolist() == [3, 2, 1]
    assert c.loc["val", "n_unstable"] == 0 and c.loc["test", "n_unstable"] == 1
    assert c.loc["all", "pct_unstable"] == 60.0


# --- Derived features ---------------------------------------------------------

def test_derived_features_hand_frame(cfg):
    raw = make_raw([
        {"tau2": 1.0, "tau3": 2.0, "tau4": 6.0, "g2": 0.1, "g3": 0.2, "g4": 0.6},
        {"tau2": 4.0, "tau3": 4.0, "tau4": 1.0, "g2": 0.5, "g3": 0.5, "g4": 0.2},
    ])
    out = features.add_derived_features(raw, cfg)
    assert out["tau_c_mean"].tolist() == pytest.approx([3.0, 3.0])
    assert out["tau_c_max"].tolist() == [6.0, 4.0]
    assert out["g_c_mean"].tolist() == pytest.approx([0.3, 0.4])
    assert out["g_c_max"].tolist() == [0.6, 0.5]


# --- Scaler: fitted on train rows only ----------------------------------------

def test_scaler_mean_is_train_mean(cfg):
    rows = [{"tau1": float(v)} for v in (1, 2, 3, 10, 20)]
    raw = make_raw(rows)
    split_df = pd.DataFrame({"row_id": range(5), "split": ["train", "train", "train", "val", "test"]})
    table = features.build_feature_table(raw, split_df, cfg)
    scaler = features.fit_scaler(table, cfg)
    x_train = table.loc[table["split"] == "train", data.feature_columns(cfg)]
    np.testing.assert_allclose(scaler.mean_, x_train.mean().to_numpy())
    assert scaler.mean_[0] == pytest.approx(2.0)     # tau1 train mean (1+2+3)/3, not 7.2 over all rows


# --- EDA tercile bands --------------------------------------------------------

def test_unstable_rate_by_tercile_hand_example(cfg):
    # Values 1..9: q(1/3) = 3.667, q(2/3) = 6.333 -> low {1,2,3}, mid {4,5,6}, high {7,8,9}.
    train = pd.DataFrame({"x": np.arange(1, 10, dtype=float),
                          "y": [0, 0, 1, 0, 1, 1, 1, 1, 1]})
    out = eda.unstable_rate_by_tercile(train, "x", cfg)
    assert out["band"].astype(str).tolist() == ["low", "mid", "high"]
    assert out["n"].tolist() == [3, 3, 3]
    assert out["unstable_rate"].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])


def test_tercile_bands_are_inclusive_at_thresholds():
    bands = eda.tercile_bands(pd.Series([1.0, 2.0, 3.0]), q_low=1.0, q_high=3.0)
    assert bands.astype(str).tolist() == ["low", "mid", "high"]


# --- Real file (skipped on a fresh clone without the CSV) ---------------------

def test_real_split_counts_and_balance(cfg):
    if not cfg.paths.raw_csv.exists():
        pytest.skip("dataset not downloaded")
    raw = data.load_raw(cfg.paths.raw_csv, cfg)
    labels = pd.DataFrame({"row_id": raw["row_id"], "y": data.make_label(raw, cfg)})
    assert int(labels["y"].sum()) == 6380
    s = data.make_split(labels["row_id"], labels["y"], cfg)
    c = data.split_counts(s, labels).set_index("split")
    assert c.loc[["train", "val", "test"], "n"].tolist() == [6000, 2000, 2000]
    for name in ("train", "val", "test"):
        assert abs(c.loc[name, "pct_unstable"] - c.loc["all", "pct_unstable"]) <= 1.0
    saved = cfg.paths.processed_dir / "split.csv"
    if saved.exists():
        pd.testing.assert_frame_equal(data.load_split(saved), s)
