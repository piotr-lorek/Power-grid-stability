"""M3 tests: facts, rule support/acceptance, engine conflict resolution, freeze guards."""

import itertools

import numpy as np
import pandas as pd
import pytest

from gridhybrid.config import load_config
from gridhybrid.data import feature_columns
from gridhybrid.expert.engine import ExpertSystem, resolve
from gridhybrid.expert.facts import extract_facts, fit_thresholds, save_thresholds
from gridhybrid.expert.rules import (
    Rule,
    candidate_rules,
    load_rules,
    rules_to_markdown,
    save_rules,
    select_rules,
    support_table,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# Hand-set thresholds: tau_c_mean low<=4, high>=6 ; g_c_mean low<=0.4, high>=0.6 ; tau1 low<=3, high>=7
TH = {"tau_c_mean": {"q_low": 4.0, "q_high": 6.0, "unit": "s", "n_train": 0},
      "g_c_mean": {"q_low": 0.4, "q_high": 0.6, "unit": "s^-1", "n_train": 0},
      "tau1": {"q_low": 3.0, "q_high": 7.0, "unit": "s", "n_train": 0}}


def row(cfg, row_id=0, y=1, **values):
    base = {c: 5.0 for c in feature_columns(cfg)}
    base.update({"g1": 0.5, "g2": 0.5, "g3": 0.5, "g4": 0.5, "g_c_mean": 0.5, "g_c_max": 0.5})
    base.update(values)
    return pd.Series({"row_id": row_id, "y": y, **base})


def real_rules(cfg):
    """The frozen M3 rule base (R1, R4 -> 1 ; R2 -> 0), read from rules.json when present."""
    frozen = cfg.paths.outputs_dir / "models" / "rules.json"
    if frozen.exists():
        return load_rules(frozen)
    return [r for r in candidate_rules(cfg) if r.id in {"R1", "R2", "R4"}]


# --- Engine (spec EXPERT_SYSTEM.md §5) ---------------------------------------

def test_row_satisfying_only_r1(cfg):
    es = ExpertSystem(TH, real_rules(cfg), cfg)
    # slow (6.5 >= 6) and sensitive (0.7 >= 0.6); tau1 = 5 is mid, so R4 cannot fire
    inf = es.evaluate(es.working_memory(row(cfg, tau_c_mean=6.5, g_c_mean=0.7, tau1=5.0)))
    assert (inf.output, inf.conflict, inf.fired) == (1, "none", (("R1", 1),))


def test_row_satisfying_nothing_is_uncertain(cfg):
    es = ExpertSystem(TH, real_rules(cfg), cfg)
    inf = es.evaluate(es.working_memory(row(cfg)))   # every value in the middle band
    assert (inf.output, inf.conflict, inf.fired) == ("uncertain", "no_rule", ())


def test_both_classes_gives_uncertain_with_temporary_rule_base(cfg):
    temp = [Rule("T1", ("CONSUMERS_SLOW",), 1, "temp"), Rule("T0", ("CONSUMERS_SENSITIVE",), 0, "temp")]
    es = ExpertSystem(TH, temp, cfg)
    inf = es.evaluate(es.working_memory(row(cfg, tau_c_mean=6.5, g_c_mean=0.7)))
    assert (inf.output, inf.conflict) == ("uncertain", "both_classes")
    assert inf.fired == (("T0", 0), ("T1", 1))    # every rule evaluated, sorted ids


def test_same_class_multiple_rules_agree(cfg):
    es = ExpertSystem(TH, real_rules(cfg), cfg)
    inf = es.evaluate(es.working_memory(row(cfg, tau_c_mean=6.5, g_c_mean=0.7, tau1=8.0)))
    assert (inf.output, inf.conflict) == (1, "none")
    assert [rid for rid, _ in inf.fired] == ["R1", "R4"]


def test_resolve_table():
    assert resolve([]).conflict == "no_rule"
    assert resolve([("R2", 0)]).output == 0
    assert resolve([("R4", 1), ("R2", 0)]).output == "uncertain"


def test_real_rule_base_cannot_produce_both_classes(cfg):
    """Every class-0/class-1 rule pair contains two facts on opposite bands of one feature."""
    specs = {f.name: f for f in cfg.expert.facts}
    rules = real_rules(cfg)
    for r0, r1 in itertools.product([r for r in rules if r.conclusion == 0],
                                    [r for r in rules if r.conclusion == 1]):
        assert any(specs[a].feature == specs[b].feature and specs[a].band != specs[b].band
                   for a in r0.conditions for b in r1.conditions), (r0.id, r1.id)


def test_predict_contract_and_no_dropped_rows(cfg):
    es = ExpertSystem(TH, real_rules(cfg), cfg)
    table = pd.DataFrame([row(cfg, 0, 1, tau_c_mean=6.5, g_c_mean=0.7),
                          row(cfg, 1, 0, tau_c_mean=3.0, g_c_mean=0.3),
                          row(cfg, 2, 1)])
    out = es.predict(table)
    assert list(out.columns[:5]) == ["row_id", "y_true", "y_pred", "fired_rules", "conflict"]
    assert list(out.columns[5:]) == [f.name for f in cfg.expert.facts]
    assert out["y_pred"].tolist() == [1, 0, "uncertain"]
    assert out["fired_rules"].tolist() == ["R1", "R2", ""]
    assert "R1" in es.explain(table.iloc[0]) and "expert: 1" in es.explain(table.iloc[0])


# --- Facts ---------------------------------------------------------------------

def test_fact_bands_are_inclusive(cfg):
    df = pd.DataFrame({"tau_c_mean": [4.0, 5.0, 6.0], "g_c_mean": [0.4, 0.5, 0.6], "tau1": [3.0, 5.0, 7.0]})
    f = extract_facts(df, TH, cfg)
    assert f["CONSUMERS_FAST"].tolist() == [True, False, False]
    assert f["CONSUMERS_SLOW"].tolist() == [False, False, True]
    assert f["CONSUMERS_INSENSITIVE"].tolist() == [True, False, False]
    assert f["PRODUCER_SLOW"].tolist() == [False, False, True]


def test_thresholds_fitted_on_train_only(cfg):
    rng = np.random.default_rng(0)
    table = pd.DataFrame({c: rng.uniform(0, 10, 30) for c in ("tau_c_mean", "g_c_mean", "tau1")})
    table["split"] = ["train"] * 20 + ["test"] * 10
    before = fit_thresholds(table[table["split"] == "train"], cfg)
    table.loc[table["split"] == "test", ["tau_c_mean", "g_c_mean", "tau1"]] = 1e6   # change test rows only
    after = fit_thresholds(table[table["split"] == "train"], cfg)
    assert before == after
    # values 1..9 -> q(1/3) = 3.667, q(2/3) = 6.333 (hand-checked)
    th = fit_thresholds(pd.DataFrame({c: np.arange(1.0, 10.0) for c in ("tau_c_mean", "g_c_mean", "tau1")}), cfg)
    assert th["tau1"]["q_low"] == pytest.approx(11 / 3) and th["tau1"]["q_high"] == pytest.approx(19 / 3)


# --- Support table and acceptance ---------------------------------------------

def test_support_table_hand_example():
    facts = pd.DataFrame({"A": [True, True, True, True, False, False, False, False, False, False]})
    y = pd.Series([1, 1, 1, 0, 0, 0, 1, 1, 1, 1])
    t = support_table(facts, y, [Rule("X", ("A",), 1, "")]).iloc[0]
    # fires on 4 rows, 3 of them unstable -> precision 0.75 ; base rate 7/10 -> lift 0.75/0.7
    assert (t["support"], t["support_pct"]) == (4, 40.0)
    assert t["precision"] == pytest.approx(0.75)
    assert t["lift"] == pytest.approx(0.75 / 0.7)


def test_class0_fallback_picks_best_rule_above_070(cfg):
    sup = pd.DataFrame([
        {"rule": "A", "then": 1, "support": 600, "support_pct": 10.0, "precision": 0.95},
        {"rule": "B", "then": 0, "support": 600, "support_pct": 10.0, "precision": 0.79},
        {"rule": "C", "then": 0, "support": 600, "support_pct": 10.0, "precision": 0.74},
        {"rule": "D", "then": 0, "support": 60, "support_pct": 1.0, "precision": 0.99},   # too rare
    ])
    rules = [Rule(r, ("F",), c, "") for r, c in zip("ABCD", (1, 0, 0, 0), strict=True)]
    accepted, table = select_rules(sup, rules, cfg)
    assert [r.id for r in accepted] == ["A", "B"]
    assert table.set_index("rule").loc["B", "decision"].startswith("accepted: class-0 fallback")
    assert table.set_index("rule").loc["D", "decision"] == "rejected: support"
    assert table.set_index("rule").loc["C", "decision"] == "rejected: precision"


def test_rules_to_markdown_contains_every_id(cfg):
    md = rules_to_markdown(candidate_rules(cfg), cfg)
    for r in candidate_rules(cfg):
        assert f"| {r.id} |" in md


# --- Freeze guards -------------------------------------------------------------

def test_frozen_files_refuse_changes(cfg, tmp_path):
    save_rules(real_rules(cfg), tmp_path / "rules.json")
    save_rules(real_rules(cfg), tmp_path / "rules.json")          # identical: no-op
    with pytest.raises(RuntimeError, match="--output-dir"):
        save_rules(candidate_rules(cfg), tmp_path / "rules.json")
    save_thresholds(TH, tmp_path / "th.json")
    with pytest.raises(RuntimeError, match="--output-dir"):
        save_thresholds({**TH, "tau1": {**TH["tau1"], "q_low": 2.9}}, tmp_path / "th.json")
