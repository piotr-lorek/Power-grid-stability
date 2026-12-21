"""Smoke tests: the package imports, the config loads, seeding is deterministic."""

import random

import numpy as np
import pytest
import torch

import gridhybrid
from gridhybrid.config import DEFAULT_CONFIG_PATH, Config, load_config, set_seeds


@pytest.fixture(scope="module")
def cfg() -> Config:
    return load_config()


def test_package_imports():
    assert gridhybrid.__name__ == "gridhybrid"


def test_config_loads_typed(cfg):
    assert isinstance(cfg, Config)
    assert cfg.seed == 42


def test_split_fractions(cfg):
    assert (cfg.split.train, cfg.split.val, cfg.split.test) == (0.60, 0.20, 0.20)


def test_mlp_inputs_are_15_and_exclude_leaks(cfg):
    assert len(cfg.mlp_inputs) == 15
    for col in ("stab", "stabf", "p1"):
        assert col not in cfg.mlp_inputs
    assert cfg.features.derived_names == ("tau_c_mean", "tau_c_max", "g_c_mean", "g_c_max")


def test_baseline_mlp_matches_course_set_up(cfg):
    m = cfg.mlp_baseline
    assert m.hidden_width == 16
    assert m.learning_rate == 0.001
    assert m.betas == (0.9, 0.999)
    assert m.epochs == 200
    assert m.batch_size is None  # full batch
    assert m.early_stopping is False


def test_hybrid_thresholds_are_the_fixed_values(cfg):
    h = cfg.hybrid
    assert (h.mlp_class_threshold, h.confident_high, h.confident_low) == (0.50, 0.80, 0.20)


def test_fact_quantiles_are_terciles(cfg):
    assert cfg.expert.quantile_low == pytest.approx(1 / 3)
    assert cfg.expert.quantile_high == pytest.approx(2 / 3)


def test_set_seeds_is_deterministic(cfg):
    def draw():
        set_seeds(cfg.seed)
        return random.random(), np.random.rand(), torch.rand(1).item()

    assert draw() == draw()


def test_raw_csv_present(cfg):
    if not cfg.paths.raw_csv.exists():
        pytest.skip(f"dataset not downloaded yet: {cfg.paths.raw_csv}")
    with open(cfg.paths.raw_csv, encoding="utf-8") as fh:
        header = fh.readline().strip().replace('"', "").split(",")
    assert tuple(header) == cfg.data.expected_columns


def test_default_paths_are_inside_the_repo(cfg):
    p = cfg.paths
    assert p.outputs_dir.name == "outputs" and p.processed_dir.name == "processed"
    assert p.report_dir.name == "report" and cfg.plots.figures_dir == p.outputs_dir / "figures"
    assert p.outputs_dir.parent == p.report_dir.parent == p.raw_csv.parents[2]


def test_output_dir_moves_every_writable_folder_but_not_the_raw_csv(cfg, tmp_path):
    moved = load_config(output_dir=tmp_path)
    out = tmp_path.resolve()
    assert moved.paths.outputs_dir == out / "outputs"
    assert moved.paths.processed_dir == out / "processed"
    assert moved.paths.report_dir == out / "report"
    assert moved.plots.figures_dir == out / "outputs" / "figures"
    assert moved.paths.raw_csv == cfg.paths.raw_csv


def test_config_copied_outside_configs_folder_still_finds_the_repo(cfg, tmp_path):
    copy = tmp_path / "my_run.yaml"
    copy.write_text(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    other = load_config(copy)
    assert other.paths == cfg.paths


def test_config_inside_a_configs_folder_uses_its_parent(tmp_path):
    (tmp_path / "configs").mkdir()
    copy = tmp_path / "configs" / "x.yaml"
    copy.write_text(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    other = load_config(copy)
    assert other.paths.raw_csv == tmp_path.resolve() / "data" / "raw" / "Data_for_UCI_named.csv"
    assert other.paths.outputs_dir == tmp_path.resolve() / "outputs"
