"""Assemble report/report.md from the prose sections."""

from __future__ import annotations

from pathlib import Path

from gridhybrid.config import Config
from gridhybrid.report import text
from gridhybrid.report.artefacts import Artefacts
from gridhybrid.report.claims import check_claims
from gridhybrid.report.context import make_context


def build_report(cfg: Config) -> str:
    a = Artefacts(cfg)
    check_claims(a)
    c = make_context(a, cfg)
    sections = [
        text.title(),
        text.introduction(),
        text.data(a, c),
        text.methods(a, cfg, c),
        text.results(a, c),
        text.worked_cases(a, c),
        text.discussion(a, c),
        text.conclusion(a, c),
        text.appendix(a, c),
    ]
    return "\n\n".join(sections) + "\n"


def write_report(cfg: Config, path: str | Path | None = None) -> Path:
    path = Path(path) if path else cfg.paths.report_dir / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(cfg), encoding="utf-8")
    return path
