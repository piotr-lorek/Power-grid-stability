"""The README's numbers and links must match the files in outputs/."""

import re
from pathlib import Path

import pytest

from gridhybrid.config import load_config
from gridhybrid.report import extended

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _table_after(heading: str) -> list[list[str]]:
    """Cells of the first markdown table after a line that starts with ``heading``, header row excluded."""
    lines = README.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    rows = []
    for line in lines[start:]:
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
        elif rows:
            break
    return rows[2:]


@pytest.fixture(scope="module")
def cfg():
    cfg = load_config()
    if not (cfg.paths.outputs_dir / "benchmark" / "summary.csv").exists():
        pytest.skip("benchmark outputs not generated yet")
    return cfg


def test_readme_benchmark_table_equals_summary_csv_after_rounding(cfg):
    bench = extended.load_benchmark(cfg)
    expected = extended.headline_table(bench).values.tolist()
    assert _table_after("### Benchmark") == expected


def test_readme_headline_numbers_match_the_benchmark(cfg):
    bench = extended.load_benchmark(cfg)
    assert f"{100 * bench.acc('symmetric_net'):.1f} %" in README
    assert f"{100 * bench.acc('tuned_mlp'):.1f} %" in README
    assert f"{100 * bench.acc('plain_mlp'):.1f} %" in README
    assert f"cuts errors by {100 * bench.symmetry_reduction:.0f} %" in README
    assert f"{100 * bench.gain_total:.1f} points: about {100 * bench.gain_training:.1f} come" in README
    assert f"and {100 * bench.gain_symmetry:.1f} from the symmetry" in README
    assert "55 %" not in README
    assert "for every accepted" not in README


def test_readme_original_table_equals_results_test_md(cfg):
    md = (cfg.paths.outputs_dir / "tables" / "results_test.md").read_text(encoding="utf-8")
    published = [[c.strip() for c in line.strip("|").split("|")] for line in md.splitlines()
                 if line.startswith("|")][2:]
    assert len(published) == 5
    assert _table_after("### Original five") == published


def test_readme_links_and_images_resolve():
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", README)
    local = [t for t in targets if not t.startswith(("http://", "https://", "mailto:"))]
    assert local
    for t in local:
        assert (ROOT / t).exists(), t
