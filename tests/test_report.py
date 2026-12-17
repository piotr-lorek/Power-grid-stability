"""The generated report must build from outputs/ with no missing values or placeholders."""

import pytest

from gridhybrid.config import load_config
from gridhybrid.report import REQ_MAP, build_report


def test_report_builds_from_outputs():
    cfg = load_config()
    if not (cfg.paths.outputs_dir / "tables" / "results_test.csv").exists():
        pytest.skip("pipeline outputs not generated yet")
    text = build_report(cfg)
    for bad in ("nan", "None", "{", "}"):
        assert bad not in text, bad
    for req, *_ in REQ_MAP:
        assert f"| {req} |" in text
    assert "## 5. Worked cases" in text and "Case B" in text


def test_requirement_map_covers_every_brief_req():
    brief = (load_config().paths.outputs_dir.parent / "docs" / "PROJECT_BRIEF.md").read_text(encoding="utf-8")
    import re
    in_brief = set(re.findall(r"\| (REQ-[A-Z]\d) \|", brief))
    assert in_brief == {req for req, *_ in REQ_MAP}


def test_requirement_map_entries_have_a_description():
    for req, description, where in REQ_MAP:
        assert description.strip() and where.strip(), req
        assert "|" not in description + where, req      # would break the markdown table
