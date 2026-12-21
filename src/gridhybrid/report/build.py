"""Assemble report/report.md from the prose sections."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

from gridhybrid.config import Config
from gridhybrid.report import extended, text
from gridhybrid.report.artefacts import Artefacts
from gridhybrid.report.claims import check_claims
from gridhybrid.report.context import make_context


class ClaimCheckError(AssertionError):
    """A qualitative sentence of the report no longer matches the results."""


MAX_COLS = 120  # report prose is wrapped to this width; tables, fenced code, links and images are left alone
_ITEM = re.compile(r"\s*(- |\d+\. )")


def _wrap_unit(unit: list[str]) -> list[str]:
    if max(len(x) for x in unit) <= MAX_COLS or "http" in " ".join(unit):
        return unit
    if any(x.lstrip().startswith(("|", "#", "!", "```", "    ")) for x in unit):
        return unit
    m = _ITEM.match(unit[0])
    indent = m.group(0) if m else ""
    body = " ".join(x.strip() for x in unit)[len(indent.strip()):].strip() if m else " ".join(x.strip() for x in unit)
    return textwrap.wrap(body, MAX_COLS, initial_indent=indent, subsequent_indent=" " * len(indent),
                         break_long_words=False, break_on_hyphens=False)


def wrap_prose(markdown: str) -> str:
    """Wrap over-long prose paragraphs and list items to ``MAX_COLS`` columns."""
    out: list[str] = []
    unit: list[str] = []
    fenced = False

    def flush() -> None:
        if unit:
            out.extend(_wrap_unit(unit))
            unit.clear()

    for line in markdown.split("\n"):
        if line.startswith("```"):
            flush()
            fenced = not fenced
            out.append(line)
        elif fenced or not line.strip():
            flush()
            out.append(line)
        elif _ITEM.match(line):
            flush()
            unit.append(line)
        else:
            unit.append(line)
    flush()
    return "\n".join(out)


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
    return wrap_prose("\n\n".join(sections)) + "\n"


def write_report(cfg: Config, path: str | Path | None = None) -> Path:
    path = Path(path) if path else cfg.paths.report_dir / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(cfg), encoding="utf-8")
    return path
