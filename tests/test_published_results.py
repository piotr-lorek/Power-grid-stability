"""The committed prediction files recompute the committed results tables. No raw CSV needed."""

import pytest

from gridhybrid.config import load_config
from gridhybrid.metrics import results_markdown, results_table
from gridhybrid.run import load_system_outputs


@pytest.fixture(scope="module")
def cfg():
    cfg = load_config()
    if not (cfg.paths.outputs_dir / "tables" / "results_test.csv").exists():
        pytest.skip("pipeline outputs not generated yet")
    return cfg


@pytest.mark.parametrize(("split", "stem", "title"), [
    ("test", "results_test", "Table 1 - test set (headline)"),
    ("val", "results_val", "Supplementary - validation set (used for design and selection)"),
])
def test_committed_predictions_recompute_the_committed_results(cfg, split, stem, title):
    table = results_table(load_system_outputs(cfg, split))
    tables = cfg.paths.outputs_dir / "tables"
    assert table.to_csv(index=False) == (tables / f"{stem}.csv").read_text(encoding="utf-8")
    assert results_markdown(table, title) == (tables / f"{stem}.md").read_text(encoding="utf-8")


def test_the_published_test_table_counts_every_case(cfg):
    table = results_table(load_system_outputs(cfg, "test"))
    assert (table["n"] == 2000).all()
    assert (table["decided"] + table["reviews"] == 2000).all()
