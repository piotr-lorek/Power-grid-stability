"""Multi-seed benchmark: metric helpers with hand-checked numbers, the leakage guard and a 2-seed mini run."""

import dataclasses
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from gridhybrid import benchmark as bm
from gridhybrid import data
from gridhybrid.config import load_config
from gridhybrid.mlp import MLP


def test_ece_hand_example():
    # bin 1 (0.1-0.2): mean p 0.1, unstable rate 0   -> 0.1 * 2 cases
    # bin 9 (0.9-1.0): mean p 0.9, unstable rate 0.5 -> 0.4 * 2 cases;  (0.2 + 0.8) / 4
    assert bm.ece([0, 0, 1, 0], [0.1, 0.1, 0.9, 0.9], bins=10) == pytest.approx(0.25)


def test_ece_puts_p_equal_one_in_the_last_bin_and_is_zero_when_calibrated():
    assert bm.ece([1, 1], [1.0, 1.0], bins=10) == 0.0
    assert bm.ece([0, 1, 1, 1], [0.75, 0.75, 0.75, 0.75], bins=10) == 0.0     # one bin, mean p = rate = 0.75


def test_confidence_order_is_by_distance_to_half_with_stable_ties():
    # |p - 0.5| = .4 .4 .1 .1 0 : ties keep the original order
    assert bm.confidence_order([0.9, 0.1, 0.6, 0.4, 0.5]).tolist() == [0, 1, 2, 3, 4]
    assert bm.confidence_order([0.6, 0.1, 0.5, 0.9]).tolist() == [1, 3, 0, 2]


def test_accuracy_at_k_hand_example():
    y, p = [1, 0, 0, 1, 1], [0.9, 0.1, 0.6, 0.4, 0.5]
    assert bm.accuracy_at_k(y, p, 2) == 1.0                     # cases 0 and 1, both right
    assert bm.accuracy_at_k(y, p, 4) == 0.5                     # case 2 predicted 1 (y 0), case 3 predicted 0 (y 1)
    assert bm.accuracy_at_k(y, p, 5) == 0.6                     # case 4: p = 0.5 -> class 1, right
    assert math.isnan(bm.accuracy_at_k(y, p, 0))


def test_risk_coverage_hand_example():
    got = bm.risk_coverage([1, 0, 0, 1], [0.9, 0.2, 0.6, 0.4], [0.5, 1.0])
    assert got == [(0.5, 1.0), (1.0, 0.5)]                      # top 2 right; all four: 2 of 4


def test_abstention_row_hand_example():
    # decided: cases 0, 1, 3 -> predictions 1, 0, 0 vs y 1, 1, 0 : 2 right, 1 missed unstable
    row = bm.abstention_row([1, 1, 0, 0], [1, 0, "review", 0], p=[0.9, 0.3, 0.5, 0.05])
    assert row["coverage"] == 0.75 and row["n_decided"] == 3
    assert row["accuracy_decided"] == pytest.approx(2 / 3)
    assert row["n_missed"] == 1
    # the model alone on its 3 most confident cases (3, 0, 1): predictions 0, 1, 0 vs y 0, 1, 1
    assert row["mlp_same_coverage_accuracy"] == pytest.approx(2 / 3)


def test_abstention_row_with_no_decision_has_undefined_accuracy():
    row = bm.abstention_row([1, 0], ["review", "review"], p=[0.6, 0.4])
    assert row["coverage"] == 0.0 and row["n_missed"] == 0
    assert math.isnan(row["accuracy_decided"]) and math.isnan(row["mlp_same_coverage_accuracy"])


def test_paired_counts_wins_ties_and_losses_with_direction():
    a, b = pd.Series([0.9, 0.8, 0.7]), pd.Series([0.8, 0.8, 0.9])
    higher = bm._paired("paired", "a vs b", "accuracy", a, b, lower_better=False)
    assert (higher["wins"], higher["ties"], higher["losses"], higher["n"]) == (1, 1, 1, 3)
    lower = bm._paired("paired", "a vs b", "brier", a, b, lower_better=True)
    assert (lower["wins"], lower["ties"], lower["losses"]) == (1, 1, 1)
    assert higher["mean"] == pytest.approx((0.1 + 0.0 - 0.2) / 3)


# --- config ---------------------------------------------------------------------------------

def test_benchmark_config_values_and_coverage_grid():
    b = load_config().benchmark
    assert len(b.seeds) == 10 and 42 not in b.seeds          # 42 is the published split
    assert (b.tuned_hidden_width, b.tuned_learning_rate) == (32, 0.01)
    assert b.coverages[0] == 0.5 and b.coverages[-1] == 1.0 and len(b.coverages) == 11
    assert b.coverages[1] == 0.55


# --- the published split ---------------------------------------------------------------------------

def _pinned_torch() -> str:
    text = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text(encoding="utf-8")
    return re.search(r"^torch==(\S+)$", text, re.M).group(1)


@pytest.mark.skipif(torch.__version__.split("+")[0] != _pinned_torch(),
                    reason="published results were made with the torch version pinned in requirements.txt")
def test_benchmark_fit_reproduces_the_published_course_and_tuned_mlp_counts():
    """On the published split (seed 42, from the committed feature table) the benchmark's course and tuned MLPs
    must give the correct / missed / false-alarm counts of outputs/tables/results_test.csv."""
    cfg = load_config()
    table = pd.read_parquet(cfg.paths.processed_dir / "features_original_units.parquet")
    part = {s: table[table["split"] == s].reset_index(drop=True) for s in data.SPLITS}
    fit = bm.fit_split(cfg, part["train"], part["val"], cfg.seed)
    X, y = part["test"][list(cfg.data.raw_inputs)].to_numpy(), part["test"]["y"].to_numpy()
    published = pd.read_csv(cfg.paths.outputs_dir / "tables" / "results_test.csv").set_index("system")
    for model, system in ((bm.COURSE, "baseline_mlp"), (bm.TUNED, "tuned_mlp")):
        pred = (fit.proba[model](X) >= 0.5).astype(int)
        row = published.loc[system]
        assert int((pred == y).sum()) == row["correct"]
        assert int(((y == 1) & (pred == 0)).sum()) == row["pos_missed"]
        assert int(((y == 0) & (pred == 1)).sum()) == row["false_alarms"]


# --- permutation importance and the 15-feature predictors ------------------------------------

def _x(n=400, seed=0):
    return np.random.default_rng(seed).uniform(0.5, 5.0, size=(n, 11))


def test_importance_groups_columns_and_is_deterministic():
    cfg = load_config()
    X = _x()
    y = (X[:, 0] > np.median(X[:, 0])).astype(int)               # tau1 decides everything
    rows = bm._importance_rows(cfg, lambda A: (A[:, 0] > np.median(X[:, 0])).astype(float), X, y, seed=1)
    by_group = pd.DataFrame(rows).groupby("group")["accuracy_drop"].mean()
    assert len(rows) == 5 * cfg.benchmark.importance_repeats
    assert by_group["producer_tau"] > 0.3
    assert by_group.drop("producer_tau").abs().max() == 0.0
    assert rows == bm._importance_rows(cfg, lambda A: (A[:, 0] > np.median(X[:, 0])).astype(float), X, y, seed=1)


def test_importance_shuffles_the_columns_of_a_group_together():
    cfg = load_config()
    X = _x()
    X[:, 2] = X[:, 1]                                            # tau3 == tau2 in every row
    y = np.ones(len(X), dtype=int)
    rows = bm._importance_rows(cfg, lambda A: (A[:, 1] == A[:, 2]).astype(float), X, y, seed=3)
    drops = pd.DataFrame(rows).groupby("group")["accuracy_drop"].mean()
    assert drops["consumer_tau"] == 0.0                          # one shared permutation keeps tau2 == tau3
    assert drops["consumer_g"] == drops["producer_tau"] == 0.0


def test_derived_features_are_recomputed_from_the_input_columns():
    cfg = load_config()
    cols = data.feature_columns(cfg)
    net = MLP(len(cols), 1)
    with torch.no_grad():                                        # p = sigmoid(relu(tau_c_max))
        net.hidden.weight.zero_()
        net.hidden.weight[0, cols.index("tau_c_max")] = 1.0
        net.hidden.bias.zero_()
        net.output.weight.fill_(1.0)
        net.output.bias.zero_()
    scaler = StandardScaler().fit(np.eye(len(cols)))
    scaler.mean_, scaler.scale_ = np.zeros(len(cols)), np.ones(len(cols))
    proba = bm._mlp15(net, scaler, cfg)
    X = np.zeros((1, 11))
    X[0, 1:4] = [5.0, 1.0, 2.0]                                   # tau2, tau3, tau4
    expected = 1 / (1 + math.exp(-5.0))
    assert proba(X)[0] == pytest.approx(expected, rel=1e-6)
    shuffled = X.copy()
    shuffled[0, 1:4] = [2.0, 5.0, 1.0]
    assert proba(shuffled)[0] == pytest.approx(expected, rel=1e-6)
    changed = X.copy()
    changed[0, 1] = 9.0
    assert proba(changed)[0] == pytest.approx(1 / (1 + math.exp(-9.0)), rel=1e-6)


# --- mini benchmark on synthetic data ------------------------------------------------------------

@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    """Synthetic data, 2 seeds, 2 importance repeats. (cfg, raw)."""
    from conftest import write_config

    root = tmp_path_factory.mktemp("bench")
    cfg = load_config(write_config(root, n_rows=800))
    b = dataclasses.replace(cfg.benchmark, seeds=(7, 8), workers=1, importance_repeats=2)
    cfg = dataclasses.replace(cfg, benchmark=b)
    return cfg, data.load_raw(cfg.paths.raw_csv, cfg)


@pytest.fixture(scope="module")
def mini_tables(mini):
    cfg, raw = mini
    return bm.collect(cfg, raw, workers=1)


def test_mini_benchmark_row_counts_and_schema(mini, mini_tables):
    t = mini_tables
    assert len(t["models"]) == 2 * len(bm.MODELS)
    assert list(t["models"].columns) == ["seed", "model", "accuracy", "macro_f1", "roc_auc", "brier", "ece",
                                         "n_missed", "false_alarms", "flip_rate"]
    assert len(t["abstention"]) == 2 * (2 + len(bm.HYBRID_MODELS) * len(bm.RULE_SETS))
    assert list(t["abstention"].columns) == bm.ABSTENTION_COLUMNS
    assert len(t["risk_coverage"]) == 2 * len(bm.RISK_MODELS) * 11
    assert len(t["boundary"]) == 2 * 2 * 5
    assert len(t["importance"]) == 2 * 5 * 2
    assert t["boundary"].groupby(["seed", "model"])["n"].sum().eq(160).all()       # every test row, once


def test_mini_benchmark_numbers_are_consistent(mini_tables):
    m = mini_tables["models"].set_index(["seed", "model"])
    assert ((m["accuracy"] >= 0) & (m["accuracy"] <= 1)).all()
    assert m.loc[(7, bm.SYMMETRIC), "flip_rate"] == 0.0                              # invariant by construction
    n_test = 160
    assert (m["n_missed"] + m["false_alarms"] == ((1 - m["accuracy"]) * n_test).round()).all()
    a = mini_tables["abstention"]
    none = a[a["rule_set"] == "none"]
    assert (none["accuracy_decided"] == none["mlp_same_coverage_accuracy"]).all()   # no rules: same cases
    rc = mini_tables["risk_coverage"]
    full = rc[rc["coverage"] == 1.0].set_index(["seed", "model"])["accuracy"]
    assert full[(7, bm.TUNED)] == pytest.approx(m.loc[(7, bm.TUNED), "accuracy"])


def test_results_do_not_depend_on_the_number_of_workers(mini, mini_tables):
    cfg, raw = mini
    other = bm.collect(cfg, raw, workers=2)
    for name, frame in mini_tables.items():
        pd.testing.assert_frame_equal(frame, other[name], check_exact=True)


def test_failed_rule_selection_is_recorded_not_dropped(mini, monkeypatch):
    cfg, raw = mini

    def boom(*args, **kwargs):
        raise RuntimeError("no class-1 rule passes the acceptance criteria")

    monkeypatch.setattr(bm.expert_rules, "select_rules", boom)
    one = dataclasses.replace(cfg, benchmark=dataclasses.replace(cfg.benchmark, seeds=(7,)))
    a = bm.collect(one, raw, workers=1)["abstention"]
    original = a[a["rule_set"] == "original"]
    assert len(original) == 3                                                         # rules alone + two models
    assert original["error"].str.contains("no class-1 rule").all()
    assert original["coverage"].isna().all()
    assert a[a["rule_set"] != "original"]["error"].eq("").all()
    assert a[a["rule_set"] == "delay_gain"]["coverage"].notna().all()


def test_summary_pairs_and_formats(mini_tables, mini):
    cfg, _ = mini
    s = bm.summarise(mini_tables)
    paired = s[s["section"] == "paired"]
    row = paired[(paired["subject"] == "symmetric_net vs tuned_mlp") & (paired["metric"] == "accuracy")].iloc[0]
    assert row["wins"] + row["ties"] + row["losses"] == row["n"] == 2
    pairs = set(paired["subject"])
    assert {"symmetric_net vs plain_mlp", "augmented_mlp vs plain_mlp", "plain_mlp vs tuned_mlp"} <= pairs
    text = bm.summary_markdown(cfg, mini_tables, s)
    assert "2 seeds" in text and "of 2" in text


def test_fit_split_rejects_test_rows_and_ignores_them(mini):
    """The fits receive train and validation tables only; changing the test rows' inputs changes nothing."""
    cfg, raw = mini
    part = bm.make_tables(cfg, raw, 7)
    with pytest.raises(AssertionError):
        bm.fit_split(cfg, part["train"], part["test"], 7)

    tampered = raw.copy()
    test_ids = part["test"]["row_id"].to_numpy()
    for c in cfg.data.raw_inputs:
        tampered.loc[test_ids, c] = 1e6                          # labels unchanged, so the split is the same
    part2 = bm.make_tables(cfg, tampered, 7)
    assert part2["train"].equals(part["train"]) and part2["val"].equals(part["val"])
    a, b = (bm.fit_split(cfg, p["train"], p["val"], 7) for p in (part, part2))
    X = part["val"][list(cfg.data.raw_inputs)].to_numpy()
    for name in bm.MODELS:
        np.testing.assert_array_equal(a.proba[name](X), b.proba[name](X))
    assert a.delay_gain_rule == b.delay_gain_rule
    assert (a.expert is None) == (b.expert is None)
    if a.expert is not None:
        assert a.expert.thresholds == b.expert.thresholds and a.expert.rules == b.expert.rules


def test_run_benchmark_writes_files_and_never_touches_the_split(mini, tmp_path):
    cfg, _ = mini
    out = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, outputs_dir=tmp_path / "out"))
    bm.run_benchmark(out, workers=1)
    names = sorted(p.name for p in (tmp_path / "out" / "benchmark").iterdir())
    assert names == sorted([f"{n}.csv" for n in ("abstention", "boundary", "importance", "models", "risk_coverage",
                                                "summary")] + ["summary.md"])
    assert not (cfg.paths.processed_dir / "split.csv").exists()
