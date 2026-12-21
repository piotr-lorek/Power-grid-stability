"""Worked-case selection fallbacks and the printed trace."""

import pandas as pd
import pytest

from gridhybrid import trace
from gridhybrid.config import load_config
from gridhybrid.expert import facts as expert_facts
from gridhybrid.expert import rules as expert_rules
from gridhybrid.expert.engine import ExpertSystem
from gridhybrid.run import load_system_outputs


def _hyb(rows):
    """Hybrid frame from (row_id, y_true, p, expert_pred, fired, reason, final) tuples."""
    return pd.DataFrame(rows, columns=["row_id", "y_true", "p_unstable", "expert_pred", "fired_rules", "reason",
                                       "final_label"])


@pytest.fixture(scope="module")
def hybrid_cfg():
    return load_config().hybrid


def test_case_a_prefers_r1_then_lowest_row_id():
    hyb = _hyb([(5, 1, 0.9, "1", "R4", "agree", "1"), (9, 1, 0.9, "1", "R1", "agree", "1"),
                (7, 1, 0.9, "1", "R1;R4", "agree", "1"), (2, 0, 0.9, "1", "R1", "agree", "1")])
    choice = trace.select_case_a(hyb)
    assert choice.row_id == 7                                  # row 2 agrees but is wrong
    assert choice.category == "agree, correct, R1 fired"
    assert choice.note == "3 correct agreements, 2 with R1"


def test_case_a_without_r1_falls_back_to_any_correct_agreement():
    hyb = _hyb([(5, 0, 0.1, "0", "R2", "agree", "0"), (3, 0, 0.1, "0", "R2", "agree", "0")])
    choice = trace.select_case_a(hyb)
    assert (choice.row_id, choice.category) == (3, "agree, correct (no R1 case)")


def test_case_a_raises_without_a_correct_agreement():
    with pytest.raises(ValueError, match="no correct agreement case"):
        trace.select_case_a(_hyb([(1, 1, 0.9, "0", "R2", "disagree", "review")]))


def test_case_b_takes_the_most_confident_disagreement(hybrid_cfg):
    hyb = _hyb([(4, 1, 0.30, "1", "R1", "disagree", "review"), (6, 0, 0.95, "0", "R2", "disagree", "review"),
                (8, 1, 0.70, "uncertain", "", "expert_uncertain_mlp_unsure", "review")])
    choice = trace.select_case_b(hyb, hybrid_cfg)
    assert choice.row_id == 6                                  # |0.95 - 0.5| is the largest
    assert choice.category == "disagree, MLP most confident"
    assert choice.note == "disagree: 2, expert-uncertain + MLP unsure: 1"


def test_case_b_without_disagreement_takes_the_unsure_case_nearest_one_half(hybrid_cfg):
    hyb = _hyb([(4, 1, 0.70, "uncertain", "", "expert_uncertain_mlp_unsure", "review"),
                (6, 1, 0.55, "uncertain", "", "expert_uncertain_mlp_unsure", "review"),
                (8, 1, 0.99, "uncertain", "", "expert_uncertain_mlp_confident", "1")])
    choice = trace.select_case_b(hyb, hybrid_cfg)
    assert choice.row_id == 6
    assert choice.category == "no disagreements; expert uncertain, MLP closest to 0.5"


def test_case_b_last_resort_is_the_uncertain_case_nearest_a_confidence_boundary(hybrid_cfg):
    hyb = _hyb([(4, 1, 0.99, "uncertain", "", "expert_uncertain_mlp_confident", "1"),
                (6, 1, 0.82, "uncertain", "", "expert_uncertain_mlp_confident", "1"),
                (8, 1, 0.05, "uncertain", "", "expert_uncertain_mlp_confident", "1"),
                (9, 1, 0.9, "1", "R1", "agree", "1")])
    choice = trace.select_case_b(hyb, hybrid_cfg)
    assert choice.row_id == 6                                  # 0.02 from 0.80; row 8 is 0.15 from 0.20
    assert choice.category.startswith("no disagreements or unsure cases")


def test_format_case_prints_the_trace_and_both_hybrids(pipeline):
    cfg = pipeline[0]
    from gridhybrid.run import run_data_stage

    table = run_data_stage(cfg).table          # same split and scaler: the frozen files are re-verified
    system = ExpertSystem(expert_facts.load_thresholds(cfg.paths.processed_dir / "fact_thresholds.json"),
                          expert_rules.load_rules(cfg.paths.outputs_dir / "models" / "rules.json"), cfg)
    test = load_system_outputs(cfg, "test")
    base, tuned = test["baseline_hybrid"], test["tuned_hybrid"]
    choice = trace.select_case_a(base)
    text = trace.format_case("Case A - agreement", choice, table, system, base, tuned)

    b = base.set_index("row_id").loc[choice.row_id]
    t = tuned.set_index("row_id").loc[choice.row_id]
    lines = text.splitlines()
    assert lines[0] == "### Case A - agreement"
    assert lines[2] == f"Selection: {choice.category} ({choice.note})."
    assert lines[4] == "```" and lines[-1] == "```"
    assert lines[5].startswith(f"row_id: {choice.row_id} ")
    assert f"MLP (baseline): p={b['p_unstable']:.4f} → {int(b['mlp_pred'])}" in lines
    assert f"MLP (tuned):    p={t['p_unstable']:.4f} → {int(t['mlp_pred'])}" in lines
    assert (f"hybrid (baseline): accept (agree) → final {b['final_label']}        correct: yes") in lines


def test_format_case_marks_a_review_as_no_decision(pipeline):
    cfg = pipeline[0]
    from gridhybrid.run import run_data_stage

    table = run_data_stage(cfg).table
    system = ExpertSystem(expert_facts.load_thresholds(cfg.paths.processed_dir / "fact_thresholds.json"),
                          expert_rules.load_rules(cfg.paths.outputs_dir / "models" / "rules.json"), cfg)
    test = load_system_outputs(cfg, "test")
    base = test["baseline_hybrid"]
    reviewed = int(base.loc[base["action"] == "review", "row_id"].iloc[0])
    choice = trace.CaseChoice(reviewed, "test", "n/a")
    text = trace.format_case("Case", choice, table, system, base, test["tuned_hybrid"])
    assert "→ final review        correct: review (no decision)" in text
