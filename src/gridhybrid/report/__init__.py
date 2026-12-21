"""Generate report/report.md from the files in outputs/ and data/processed/.

Every number in the report is read from a generated artefact, so the report cannot drift from the
results. Qualitative sentences are guarded by claim checks that fail loudly when a result changes.
"""

from gridhybrid.report.build import build_report, write_report

__all__ = ["build_report", "write_report"]
