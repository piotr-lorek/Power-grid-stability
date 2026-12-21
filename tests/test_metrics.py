"""System metrics on a hand-made 10-case example (HYBRID_AND_EVALUATION.md §2, §6)."""

import pytest

from gridhybrid.metrics import UNDEFINED, as_decision, metrics_table, system_metrics

Y = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
#    ok ok ok rv miss rv ok FA rv ok
HYB = [1, 1, 1, "review", 0, "review", 0, 1, "review", 0]


def test_hand_example_hybrid():
    m = system_metrics(Y, HYB)
    assert (m["n"], m["decided"], m["reviews"]) == (10, 7, 3)
    assert m["coverage"] == pytest.approx(0.7)
    assert m["accuracy_decided"] == pytest.approx(5 / 7)          # correct: rows 0,1,2,6,9
    assert m["recall_star"] == pytest.approx(3 / 6)               # reviewed positives stay in denominator
    assert (m["pos_accepted"], m["pos_reviewed"], m["pos_missed"]) == (3, 2, 1)
    assert m["pos_accepted"] + m["pos_reviewed"] + m["pos_missed"] == m["n_pos"] == 6
    assert m["false_alarms"] == 1


def test_expert_uncertain_and_text_labels_count_as_reviews():
    m = system_metrics(Y, ["1", "1", "uncertain", "uncertain", "0", "1", "0", "0", "uncertain", "0"])
    assert (m["decided"], m["reviews"], m["pos_reviewed"], m["pos_missed"]) == (7, 3, 2, 1)


def test_system_that_decides_nothing_has_undefined_accuracy():
    m = system_metrics(Y, ["review"] * 10)
    assert m["accuracy_decided"] == UNDEFINED
    assert (m["coverage"], m["recall_star"], m["pos_reviewed"]) == (0.0, 0.0, 6)


def test_mlp_decides_everything():
    m = system_metrics(Y, [1, 1, 1, 1, 0, 0, 0, 1, 0, 0])
    assert (m["coverage"], m["reviews"]) == (1.0, 0)
    assert m["accuracy_decided"] == pytest.approx(0.7)
    assert m["recall_star"] == pytest.approx(4 / 6)


def test_metrics_table_requires_same_n():
    with pytest.raises(AssertionError):
        metrics_table({"a": (Y, HYB), "b": (Y[:5], HYB[:5])})
    t = metrics_table({"a": (Y, HYB), "b": (Y, ["review"] * 10)})
    assert ((t["decided"] + t["reviews"]) == 10).all()


@pytest.mark.parametrize(("value", "expected"), [(0, 0), (1, 1), ("0", 0), (" 1 ", 1), ("review", None),
                                                 ("uncertain", None)])
def test_as_decision_accepts_only_the_four_text_labels_and_numbers(value, expected):
    assert as_decision(value) == expected


@pytest.mark.parametrize("value", ["1.0", "maybe", "Review", "", "2", 2])
def test_as_decision_rejects_unknown_labels(value):
    with pytest.raises(ValueError):
        as_decision(value)
