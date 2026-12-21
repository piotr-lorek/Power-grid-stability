"""The generated report must build from outputs/ with no missing values, and its claims must hold."""

import pytest

from gridhybrid.config import load_config
from gridhybrid.report import build_report
from gridhybrid.report.artefacts import Artefacts
from gridhybrid.report.claims import check_claims


@pytest.fixture(scope="module")
def cfg():
    cfg = load_config()
    if not (cfg.paths.outputs_dir / "tables" / "results_test.csv").exists():
        pytest.skip("pipeline outputs not generated yet")
    return cfg


def test_report_builds_from_outputs(cfg):
    text = build_report(cfg)
    for bad in ("nan", "None", "{", "}"):
        assert bad not in text, bad
    assert "## 5. Worked cases" in text and "Case B" in text


def test_report_has_no_course_paperwork(cfg):
    text = build_report(cfg)
    for term in ("REQ-", "lab5", "the brief", "report.pdf", "submitted"):
        assert term not in text, term


def test_report_includes_the_no_rules_table_and_its_conclusion(cfg):
    text = build_report(cfg)
    assert "Tuned MLP + review band, no rules" in text
    assert "comes from abstaining, not from the rules" in text
    assert "complement each other" not in text


def test_claims_pass_on_the_published_outputs(cfg):
    check_claims(Artefacts(cfg))


def test_claim_fails_if_rules_would_beat_their_no_rules_twin(cfg):
    a = Artefacts(cfg)
    mask = (a.norules["split"] == "test") & (a.norules["label"] == "Tuned hybrid")
    a.norules.loc[mask, "accuracy_decided"] = 0.999
    with pytest.raises(AssertionError, match="rules improve test accuracy"):
        check_claims(a)


def test_claim_fails_if_tuned_validation_is_not_level(cfg):
    a = Artefacts(cfg)
    mask = (a.norules["split"] == "validation") & (a.norules["label"] == "Tuned hybrid")
    a.norules.loc[mask, "accuracy_decided"] = a.norules.loc[mask, "accuracy_decided"] + 0.01
    with pytest.raises(AssertionError, match="not level on validation"):
        check_claims(a)
