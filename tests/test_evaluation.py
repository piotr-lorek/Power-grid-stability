"""Evaluation tests: identical cases, results table, baseline->tuned transitions, worked-case selection."""

import pandas as pd
import pytest

from gridhybrid.config import load_config
from gridhybrid.metrics import (
    SYSTEMS,
    check_same_cases,
    delta_table,
    hybrid_transitions,
    results_markdown,
    results_table,
)
from gridhybrid.trace import select_case_a, select_case_b


def _sys(final, y=(1, 1, 0, 0), ids=(1, 2, 3, 4), col="y_pred"):
    return pd.DataFrame({"row_id": list(ids), "y_true": list(y), col: list(final)})


def _five():
    return {
        "baseline_mlp": _sys([1, 0, 0, 1]),
        "expert": _sys(["1", "uncertain", "uncertain", "uncertain"]),
        "baseline_hybrid": _sys(["1", "review", "0", "review"], col="final_label"),
        "tuned_mlp": _sys([1, 1, 0, 0]),
        "tuned_hybrid": _sys(["review"] * 4, col="final_label"),
    }


def test_check_same_cases_rejects_different_rows_or_truth():
    check_same_cases(_five())
    bad = _five()
    bad["expert"] = _sys(["1", "1", "1", "1"], ids=(1, 2, 3, 5))
    with pytest.raises(AssertionError):
        check_same_cases(bad)
    bad = _five()
    bad["tuned_mlp"] = _sys([1, 1, 0, 0], y=(1, 1, 0, 1))
    with pytest.raises(AssertionError):
        check_same_cases(bad)


def test_results_table_order_and_values():
    t = results_table(_five())
    assert t["system"].tolist() == [s for s, _, _ in SYSTEMS]
    r = t.set_index("system")
    # baseline MLP: correct 1,0 ; wrong 0 on row 2 (missed), 1 on row 4 (false alarm)
    assert (r.loc["baseline_mlp", "pos_missed"], r.loc["baseline_mlp", "false_alarms"]) == (1, 1)
    assert (r.loc["expert", "decided"], r.loc["expert", "pos_reviewed"]) == (1, 1)
    assert r.loc["tuned_hybrid", "accuracy_decided"] == "undefined"
    md = results_markdown(t, "Test")
    assert "| Tuned hybrid | 0/4 | 0.0% | undefined | 0.000 | 4 |" in md
    assert "| Baseline MLP | 4/4 | 100.0% | 0.500 | 0.500 | 0 | 0 | 1 | 1 |" in md


def test_hybrid_transitions_hand_example():
    ids, y = (1, 2, 3, 4, 5), (1, 1, 0, 0, 1)
    #               correct  review   review  incorrect correct
    base = pd.DataFrame({"row_id": ids, "y_true": y, "final_label": ["1", "review", "review", "1", "1"],
                         "reason": ["agree", "disagree", "expert_uncertain_mlp_unsure", "agree", "agree"]})
    #               correct  correct  incorrect correct  review
    tuned = pd.DataFrame({"row_id": ids, "y_true": y, "final_label": ["1", "1", "1", "0", "review"],
                          "reason": ["agree", "agree", "expert_uncertain_mlp_confident", "agree", "disagree"]})
    matrix, c = hybrid_transitions(base, tuned)
    assert (c["review_to_accept"], c["review_to_accept_correct"], c["review_to_accept_incorrect"]) == (2, 1, 1)
    assert (c["accept_to_review"], c["correct_to_incorrect"], c["incorrect_to_correct"]) == (1, 0, 1)
    assert (c["unchanged_outcome"], c["reason_changed"]) == (1, 3)
    assert matrix.loc["review", "correct"] == 1 and int(matrix.to_numpy().sum()) == 5


def test_delta_table_changes():
    five = _five()
    d = delta_table(results_table(five)).set_index("metric")
    # baseline hybrid reviews 2 -> tuned 4
    assert (d.loc["Reviews", "baseline_hybrid"], d.loc["Reviews", "tuned_hybrid"],
            d.loc["Reviews", "change"]) == (2, 4, 2)


# --- Worked-case selection ---------------------------------------------------------

def _hyb(rows):
    return pd.DataFrame(rows, columns=["row_id", "y_true", "p_unstable", "expert_pred", "fired_rules",
                                       "final_label", "reason"])


def test_case_a_prefers_r1_then_lowest_row_id():
    h = _hyb([(9, 1, 0.9, "1", "R1;R4", "1", "agree"),
              (3, 1, 0.9, "1", "R4", "1", "agree"),          # lower id but no R1
              (7, 1, 0.9, "1", "R1", "1", "agree"),          # lowest R1 case -> chosen
              (1, 0, 0.9, "1", "R1", "1", "agree")])         # agree but wrong -> excluded
    assert select_case_a(h).row_id == 7
    assert select_case_a(h.iloc[[1]]).row_id == 3              # no R1 case -> fallback


def test_case_b_largest_confidence_then_fallbacks():
    h_cfg = load_config().hybrid
    h = _hyb([(5, 0, 0.95, "0", "R2", "review", "disagree"),
              (2, 1, 0.05, "1", "R1", "review", "disagree"),   # same |p-0.5| = 0.45 -> lower id wins
              (8, 1, 0.70, "1", "R1", "review", "disagree")])
    assert select_case_b(h, h_cfg).row_id == 2
    unsure = _hyb([(4, 1, 0.62, "uncertain", "", "review", "expert_uncertain_mlp_unsure"),
                   (6, 0, 0.49, "uncertain", "", "review", "expert_uncertain_mlp_unsure")])
    assert select_case_b(unsure, h_cfg).row_id == 6
    confident = _hyb([(4, 1, 0.97, "uncertain", "", "1", "expert_uncertain_mlp_confident"),
                      (6, 0, 0.18, "uncertain", "", "0", "expert_uncertain_mlp_confident")])
    choice = select_case_b(confident, h_cfg)
    assert choice.row_id == 6 and choice.note == "disagree: 0, expert-uncertain + MLP unsure: 0"


# --- Post-hoc check: the same MLP and review band, rules switched off -----------

def test_review_band_labels_hand_example():
    from gridhybrid.hybrid import review_band_labels
    h = load_config().hybrid
    # inclusive at 0.80 and 0.20; everything strictly between goes to review
    assert review_band_labels([0.95, 0.80, 0.79, 0.50, 0.21, 0.20, 0.0], h) == [
        1, 1, "review", "review", "review", 0, 0]


def test_no_rules_table_pairs_each_hybrid_with_its_mlp():
    from gridhybrid.metrics import no_rules_table
    mlp = pd.DataFrame({"row_id": [1, 2, 3, 4], "y_true": [1, 1, 0, 0], "p_unstable": [0.9, 0.5, 0.1, 0.85]})
    hyb = _sys(["1", "0", "0", "review"], col="final_label")     # row 2: a rule forces a wrong accept
    t = no_rules_table({"baseline_mlp": mlp, "baseline_hybrid": hyb, "tuned_mlp": mlp, "tuned_hybrid": hyb},
                       load_config().hybrid)
    assert t["label"].tolist() == ["Baseline hybrid", "Baseline MLP + review band, no rules",
                                   "Tuned hybrid", "Tuned MLP + review band, no rules"]
    with_rules, without = t.iloc[0], t.iloc[1]
    assert (with_rules["decided"], with_rules["incorrect"], with_rules["pos_missed"]) == (3, 1, 1)
    assert (without["decided"], without["incorrect"], without["false_alarms"]) == (3, 1, 1)
