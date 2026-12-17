"""M4 tests: the fixed course hybrid policy, its boundaries and the course example."""

import pandas as pd
import pytest

from gridhybrid.config import load_config
from gridhybrid.hybrid import apply_hybrid, decide


@pytest.fixture(scope="module")
def h():
    return load_config().hybrid


def test_thresholds_are_the_course_values(h):
    assert (h.mlp_class_threshold, h.confident_high, h.confident_low) == (0.50, 0.80, 0.20)


# --- The four policy rows ------------------------------------------------------

@pytest.mark.parametrize("expert,p,expected", [
    (1, 0.93, ("accept", 1, "agree")),
    (0, 0.07, ("accept", 0, "agree")),
    (1, 0.30, ("review", "review", "disagree")),
    (0, 0.70, ("review", "review", "disagree")),
    ("uncertain", 0.95, ("accept", 1, "expert_uncertain_mlp_confident")),
    ("uncertain", 0.05, ("accept", 0, "expert_uncertain_mlp_confident")),
    ("uncertain", 0.60, ("review", "review", "expert_uncertain_mlp_unsure")),
    ("uncertain", 0.40, ("review", "review", "expert_uncertain_mlp_unsure")),
])
def test_four_policy_rows(h, expert, p, expected):
    assert decide(expert, p, h) == expected


def test_course_worked_example_r2_with_p_086(h):
    # R2 fires -> expert says 0 ; MLP p = 0.86 -> class 1 ; disagreement goes to review
    assert decide(0, 0.86, h) == ("review", "review", "disagree")


# --- Boundaries (inclusive as specified, raw floats) -------------------------------

def test_boundary_050_is_class_1(h):
    assert decide(1, 0.50, h) == ("accept", 1, "agree")
    assert decide(0, 0.50, h) == ("review", "review", "disagree")
    assert decide(0, 0.4999999999, h) == ("accept", 0, "agree")


def test_boundary_080_and_020_are_confident(h):
    assert decide("uncertain", 0.80, h) == ("accept", 1, "expert_uncertain_mlp_confident")
    assert decide("uncertain", 0.20, h) == ("accept", 0, "expert_uncertain_mlp_confident")
    assert decide("uncertain", 0.7999999999, h)[0] == "review"
    assert decide("uncertain", 0.2000000001, h)[0] == "review"


def test_expert_values_read_back_as_text(h):
    assert decide("1", 0.9, h) == decide(1, 0.9, h)
    assert decide("0", 0.1, h) == decide(0, 0.1, h)


@pytest.mark.parametrize("bad", ["maybe", 2, None, True])
def test_invalid_expert_output_raises(h, bad):
    with pytest.raises(ValueError):
        decide(bad, 0.5, h)


def test_invalid_probability_raises(h):
    with pytest.raises(ValueError):
        decide(1, 1.2, h)


# --- Row-wise application ----------------------------------------------------------

def test_apply_hybrid_contract_and_alignment(h):
    expert = pd.DataFrame({"row_id": [5, 2, 9], "y_true": [0, 1, 1],
                           "y_pred": ["0", "uncertain", "1"], "fired_rules": ["R2", None, "R1"]})
    mlp = pd.DataFrame({"row_id": [2, 9, 5], "y_true": [1, 1, 0],
                        "p_unstable": [0.85, 0.30, 0.86], "y_pred": [1, 0, 1]})
    out = apply_hybrid(expert, mlp, h)
    assert list(out.columns) == ["row_id", "y_true", "p_unstable", "mlp_pred", "expert_pred",
                                 "fired_rules", "action", "final_label", "reason"]
    assert out["row_id"].tolist() == [2, 5, 9]
    assert out["final_label"].tolist() == [1, "review", "review"]
    assert out["reason"].tolist() == ["expert_uncertain_mlp_confident", "disagree", "disagree"]
    assert out["fired_rules"].tolist() == ["", "R2", "R1"]


def test_apply_hybrid_rejects_mismatched_rows(h):
    expert = pd.DataFrame({"row_id": [1, 2], "y_true": [0, 1], "y_pred": [0, 1], "fired_rules": ["R2", "R1"]})
    mlp = pd.DataFrame({"row_id": [1, 3], "y_true": [0, 1], "p_unstable": [0.1, 0.9]})
    with pytest.raises(ValueError):
        apply_hybrid(expert, mlp, h)


# --- Policy table shown in the notebook ----------------------------------------

def test_policy_markdown_shows_the_configured_thresholds_and_four_branches():
    from gridhybrid.config import load_config
    from gridhybrid.hybrid import policy_markdown
    text = policy_markdown(load_config().hybrid)
    rows = [line for line in text.splitlines() if line.startswith("| ")][1:]   # without the header
    assert len(rows) == 4
    assert [("accept" in r, "review" in r) for r in rows] == [(True, False), (False, True)] * 2
    assert "p ≥ 0.80 or p ≤ 0.20" in text and "0.20 < p < 0.80" in text
