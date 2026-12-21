"""Shared fixtures: a synthetic raw dataset and configs that run the whole pipeline in a tmp folder.

``synthetic_raw(n_rows, seed)`` builds a table with the 14 columns of the UCI file, valid under
``validate_raw``. Values are drawn uniformly in the ranges of the real data. ``stab`` is the
consumer mean of tau times the consumer mean of gamma, minus its 36 % quantile, so about 64 % of
the rows are unstable (as in the real table) and the label rises with both consumer means, the
pattern the real rules look for. It is a stand-in for pipeline tests, not a physical simulation.
Both arguments are free, so the same generator can feed a multi-seed benchmark test later.

``make_config(root, ...)`` writes the data to ``root/data/raw`` and a copy of the default config
to ``root/configs``. Paths then resolve against ``root``, so every artefact lands in ``root``.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import yaml

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridhybrid.config import DEFAULT_CONFIG_PATH, Config, load_config  # noqa: E402

UNSTABLE_SHARE = 0.64


def make_synthetic_raw(n_rows: int = 600, seed: int = 0) -> pd.DataFrame:
    """Synthetic table with the 14 raw columns, in the order of ``data.expected_columns``."""
    rng = np.random.default_rng(seed)
    tau = rng.uniform(0.5, 10.0, size=(n_rows, 4))
    gamma = rng.uniform(0.05, 1.0, size=(n_rows, 4))
    p_consumers = rng.uniform(-2.0, -0.5, size=(n_rows, 3))
    p1 = -p_consumers.sum(axis=1)
    score = tau[:, 1:].mean(axis=1) * gamma[:, 1:].mean(axis=1)
    stab = score - np.quantile(score, 1 - UNSTABLE_SHARE)
    df = pd.DataFrame({
        **{f"tau{i + 1}": tau[:, i] for i in range(4)},
        "p1": p1, **{f"p{i + 2}": p_consumers[:, i] for i in range(3)},
        **{f"g{i + 1}": gamma[:, i] for i in range(4)},
        "stab": stab,
    })
    df["stabf"] = np.where(df["stab"] > 0, "unstable", "stable")
    return df


def write_config(root: Path, *, n_rows: int = 600, data_seed: int = 0, seed: int = 42,
                 name: str = "synthetic.yaml") -> Path:
    """Write synthetic data and a config under ``root``; return the config path."""
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    make_synthetic_raw(n_rows, data_seed).to_csv(raw_dir / "synthetic.csv", index=False)
    settings = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    settings["seed"] = seed
    settings["paths"]["raw_csv"] = "data/raw/synthetic.csv"
    settings["data"]["expected_n_rows"] = n_rows
    config_dir = root / "configs"
    config_dir.mkdir(exist_ok=True)
    path = config_dir / name
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def synthetic_raw():
    """Factory ``(n_rows=600, seed=0) -> DataFrame``."""
    return make_synthetic_raw


@pytest.fixture
def make_config(tmp_path):
    """Factory ``(**options) -> (Config, config path)`` rooted in the test's tmp folder.

    Options are those of ``write_config`` (``n_rows``, ``data_seed``, ``seed``, ``name``).
    Two calls with different ``name`` share one folder, so their outputs collide on purpose.
    """
    def factory(root: Path | None = None, **options) -> tuple[Config, Path]:
        path = write_config(root or tmp_path, **options)
        return load_config(path), path

    return factory


# --- The full pipeline on synthetic data, run once per test session ---------------------

PIPELINE_STAGES = ("data", "eda", "baseline", "expert", "hybrid", "tuning", "evaluate")


def run_pipeline(config_path: Path, output_dir: Path | None = None) -> None:
    """Run every stage through the CLI. The report stage is left out: its claim checks are
    statements about the real results and may fail on synthetic data."""
    from gridhybrid.run import main

    extra = [] if output_dir is None else ["--output-dir", str(output_dir)]
    for stage in PIPELINE_STAGES:
        main(["--stage", stage, "--config", str(config_path), *extra])


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    """``(cfg, config_path, root)`` after all stages ran once on 600 synthetic rows."""
    root = tmp_path_factory.mktemp("pipeline")
    path = write_config(root)
    run_pipeline(path)
    return load_config(path), path, root
