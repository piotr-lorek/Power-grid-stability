"""Assemble report/report.md from the prose sections."""

from __future__ import annotations

from pathlib import Path

from gridhybrid.config import Config
from gridhybrid.report import extended, text
from gridhybrid.report.artefacts import Artefacts
from gridhybrid.report.claims import check_claims
from gridhybrid.report.context import make_context


class ClaimCheckError(AssertionError):
    """A qualitative sentence of the report no longer matches the results."""


def build_report(cfg: Config) -> str:
    a = Artefacts(cfg)
    b = extended.load_benchmark(cfg)
    try:
        check_claims(a)
        if b is not None:
            extended.check_extended_claims(b)
    except AssertionError as err:
        raise ClaimCheckError(
            "The report text describes the published configuration, and this claim does not hold for the "
            f"results in {cfg.paths.outputs_dir}: {err}. report.md was not written; all other outputs were."
        ) from err
    c = make_context(a, cfg)
    sections = [
        text.title(),
        text.introduction(b),
        text.data(a, c),
        text.methods(a, cfg, c),
        text.results(a, c),
        text.worked_cases(a, c),
        text.discussion(a, c, b),
        extended.section(b, cfg) if b is not None else extended.missing_note(),
        text.conclusion(a, c, b),
        text.appendix(a, c),
    ]
    return "\n\n".join(sections) + "\n"


def write_report(cfg: Config, path: str | Path | None = None) -> Path:
    path = Path(path) if path else cfg.paths.report_dir / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(cfg), encoding="utf-8")
    return path
