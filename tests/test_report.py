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


# --- extended study ---------------------------------------------------------------------------

@pytest.fixture
def bench(cfg):
    from gridhybrid.report import extended

    b = extended.load_benchmark(cfg)
    if b is None:
        pytest.skip("benchmark outputs not generated yet")
    return b


def test_report_has_the_extended_section_and_its_numbers(cfg, bench):
    text = build_report(cfg)
    assert "## 7. Extended study" in text and "## 8. Conclusion" in text
    assert "0.9743 ± 0.0043" in text  # symmetric net accuracy, summary.csv rounded
    assert f"cuts errors by {100 * bench.symmetry_reduction:.0f} %" in text
    assert "55 %" not in text  # the old headline credited the whole gain over the tuned MLP to the symmetry
    assert "readable reason, but only where a rule fires" in text
    assert "for every accepted" not in text and "for each accepted" not in text
    assert "not a fully\nindependent confirmation" in text


def test_gain_split_is_computed_from_the_mean_accuracies(bench):
    row = bench.summary.set_index(["section", "subject", "metric"])["mean"]
    sym, plain, tuned = (row["models", m, "accuracy"] for m in ("symmetric_net", "plain_mlp", "tuned_mlp"))
    assert bench.symmetry_reduction == pytest.approx((sym - plain) / (1 - plain))
    assert 0.4 < bench.symmetry_reduction < 0.5
    assert bench.gain_training + bench.gain_symmetry == pytest.approx(bench.gain_total) == pytest.approx(sym - tuned)


def test_missing_benchmark_leaves_the_section_out_with_a_note(cfg, monkeypatch):
    from gridhybrid.report import extended

    monkeypatch.setattr(extended, "load_benchmark", lambda _cfg: None)
    text = build_report(cfg)
    assert "Extended study" not in text
    assert "gridhybrid --stage benchmark" in text
    assert "## 7. Conclusion" in text


def test_extended_claim_fails_with_a_clear_message(cfg, bench, monkeypatch):
    from gridhybrid.report import ClaimCheckError, extended

    s = bench.summary.copy()
    mask = (s["section"] == "models") & (s["subject"] == "symmetric_net") & (s["metric"] == "accuracy")
    s.loc[mask, "mean"] = 0.90
    monkeypatch.setattr(extended, "load_benchmark", lambda _cfg: extended.Benchmark(s, []))
    with pytest.raises(ClaimCheckError, match="published configuration.*symmetric net.*all other outputs were"):
        build_report(cfg)


def test_claim_fails_if_the_plain_mlp_is_not_between_tuned_and_symmetric(bench):
    from gridhybrid.report import extended

    s = bench.summary.copy()
    mask = (s["section"] == "models") & (s["subject"] == "plain_mlp") & (s["metric"] == "accuracy")
    s.loc[mask, "mean"] = 0.90  # below the tuned MLP
    with pytest.raises(AssertionError, match="symmetric net > plain MLP > tuned MLP"):
        extended.check_extended_claims(extended.Benchmark(s, []))


def test_hybrid_claim_fails_if_a_hybrid_beats_its_model(bench):
    from gridhybrid.report import extended

    s = bench.summary.copy()
    mask = (s["section"] == "paired") & s["subject"].str.startswith("tuned_mlp/original")
    s.loc[mask, "mean"] = 0.01
    with pytest.raises(AssertionError, match="a hybrid beats its model"):
        extended.check_extended_claims(extended.Benchmark(s, []))


# --- the CLI: a failed claim is an error in the default folder and a warning elsewhere ----------

def test_failed_claims_with_another_output_dir_warn_after_writing_everything(tmp_path, capsys):
    from conftest import write_config

    from gridhybrid.run import main

    config = write_config(tmp_path)  # synthetic data: the published claims do not hold
    out = tmp_path / "elsewhere"
    main(["--stage", "all", "--config", str(config), "--output-dir", str(out)])  # must not raise
    err = capsys.readouterr().err
    assert err.startswith("\nwarning: The report text describes the published configuration")
    assert "report.md was not written; all other outputs were" in err
    assert (out / "outputs" / "tables" / "results_test.csv").exists()
    assert not (out / "report" / "report.md").exists()


def test_failed_claims_in_the_default_folder_exit_with_an_error(tmp_path, capsys):
    from conftest import write_config

    from gridhybrid.run import main

    config = write_config(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["--stage", "all", "--config", str(config)])
    assert str(exc.value).startswith("error: The report text describes the published configuration")
    assert (tmp_path / "outputs" / "tables" / "results_test.csv").exists()
    assert "Traceback" not in capsys.readouterr().err


def test_wrap_prose_wraps_text_but_leaves_tables_and_code():
    from gridhybrid.report.build import MAX_COLS, wrap_prose

    long = " ".join(["word"] * 40)  # 199 characters
    table = "| " + " | ".join(["cell"] * 40) + " |"
    out = wrap_prose(f"{long}\n\n- {long}\n\n{table}\n\n```\n{long}\n```")
    lines = out.split("\n")
    assert max(len(x) for x in lines if x != long and x != table) <= MAX_COLS
    assert lines.count(long) == 1 and table in lines  # only the fenced copy is untouched
    assert any(x.startswith("  word") for x in lines)  # list item continuation is indented
