"""The whole pipeline on synthetic data: files, columns, row counts, determinism, the frozen guard."""

import json

import pandas as pd
import pytest

from conftest import run_pipeline, write_config
from gridhybrid import data, hybrid, run
from gridhybrid.config import load_config
from gridhybrid.metrics import SYSTEMS

N_ROWS = 600
SPLIT_SIZES = {"train": 360, "val": 120, "test": 120}
SYSTEM_NAMES = [name for name, _, _ in SYSTEMS]
MLP_COLUMNS = ["row_id", "y_true", "p_unstable", "y_pred"]
HYBRID_COLUMNS = ["row_id", "y_true", "p_unstable", "mlp_pred", "expert_pred", "fired_rules", "action",
                  "final_label", "reason"]
EXPERT_COLUMNS = ["row_id", "y_true", "y_pred", "fired_rules", "conflict", "CONSUMERS_SLOW", "CONSUMERS_FAST",
                  "CONSUMERS_SENSITIVE", "CONSUMERS_INSENSITIVE", "PRODUCER_SLOW", "PRODUCER_FAST"]
COLUMNS = {"baseline_mlp": MLP_COLUMNS, "tuned_mlp": MLP_COLUMNS, "expert": EXPERT_COLUMNS,
           "baseline_hybrid": HYBRID_COLUMNS, "tuned_hybrid": HYBRID_COLUMNS}


def _predictions(cfg, split, system):
    return pd.read_csv(cfg.paths.outputs_dir / "predictions" / f"{split}_{system}.csv", dtype=str,
                       keep_default_na=False)


def _prediction_bytes(cfg):
    folder = cfg.paths.outputs_dir / "predictions"
    return {p.name: p.read_bytes() for p in sorted(folder.glob("*.csv"))}


def test_synthetic_data_is_valid_and_has_the_real_class_balance(pipeline):
    cfg = pipeline[0]
    raw = data.load_raw(cfg.paths.raw_csv, cfg)
    assert len(raw) == N_ROWS
    assert list(raw.columns[1:]) == list(cfg.data.expected_columns)
    assert data.make_label(raw, cfg).mean() == pytest.approx(0.64, abs=0.01)


def test_split_is_60_20_20_and_covers_every_row_once(pipeline):
    cfg = pipeline[0]
    split = data.load_split(cfg.paths.processed_dir / "split.csv")
    assert split["split"].value_counts().to_dict() == SPLIT_SIZES
    assert sorted(split["row_id"]) == list(range(N_ROWS))
    counts = pd.read_csv(cfg.paths.outputs_dir / "tables" / "split_counts.csv").set_index("split")
    assert counts["n"].to_dict() == {**SPLIT_SIZES, "all": N_ROWS}


def test_manifest_records_the_data(pipeline):
    cfg = pipeline[0]
    manifest = json.loads((cfg.paths.outputs_dir / "logs" / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_rows"] == N_ROWS
    assert manifest["sha256"] == data.sha256_file(cfg.paths.raw_csv)
    assert (manifest["exact_duplicates"], manifest["permutation_key_duplicates"]) == (0, 0)
    assert not set(manifest["feature_columns"]) & {"stab", "stabf", "p1"}
    assert len(manifest["feature_columns"]) == 15


def test_every_documented_file_exists(pipeline):
    cfg = pipeline[0]
    out, proc = cfg.paths.outputs_dir, cfg.paths.processed_dir
    expected = [proc / "split.csv", proc / "scaler.joblib", proc / "features_original_units.parquet",
                proc / "fact_thresholds.json", out / "models" / "rules.json",
                out / "logs" / "data_manifest.json", out / "logs" / "loss_baseline.csv",
                out / "logs" / "loss_tuned.csv", out / "logs" / "tuning_trials.csv",
                out / "tables" / "results_test.csv", out / "tables" / "results_test.md",
                out / "tables" / "results_val.csv", out / "tables" / "results_val.md",
                out / "tables" / "posthoc_no_rules.csv", out / "tables" / "worked_cases.md"]
    for name in ("baseline_mlp", "tuned_mlp"):
        expected += [out / "models" / f"{name}.pt", out / "models" / f"{name}.json"]
    for k in range(4):
        expected.append(out / "logs" / "tuning" / f"trial_{k}.csv")
    for split in data.SPLITS:
        expected += [out / "predictions" / f"{split}_{system}.csv" for system in SYSTEM_NAMES]
    missing = [str(p.relative_to(cfg.paths.outputs_dir.parent)) for p in expected if not p.is_file()]
    assert not missing


@pytest.mark.parametrize("system", SYSTEM_NAMES)
@pytest.mark.parametrize("split", data.SPLITS)
def test_prediction_files_have_the_documented_columns_and_all_rows(pipeline, split, system):
    cfg = pipeline[0]
    frame = _predictions(cfg, split, system)
    assert list(frame.columns) == COLUMNS[system]
    assert len(frame) == SPLIT_SIZES[split]
    assert frame["row_id"].astype(int).is_unique


@pytest.mark.parametrize("split", data.SPLITS)
def test_all_systems_cover_the_same_rows(pipeline, split):
    cfg = pipeline[0]
    ids = {s: _predictions(cfg, split, s)["row_id"].tolist() for s in SYSTEM_NAMES}
    labels = {s: _predictions(cfg, split, s)["y_true"].tolist() for s in SYSTEM_NAMES}
    assert all(v == ids["baseline_mlp"] for v in ids.values())
    assert all(v == labels["baseline_mlp"] for v in labels.values())


@pytest.mark.parametrize("split", ["val", "test"])
def test_reviews_plus_decided_equal_n_for_all_five_systems(pipeline, split):
    cfg = pipeline[0]
    table = pd.read_csv(cfg.paths.outputs_dir / "tables" / f"results_{'test' if split == 'test' else 'val'}.csv")
    assert table["system"].tolist() == SYSTEM_NAMES
    assert (table["n"] == SPLIT_SIZES[split]).all()
    assert (table["decided"] + table["reviews"] == SPLIT_SIZES[split]).all()
    assert (table["correct"] + table["incorrect"] == table["decided"]).all()
    assert (table["pos_accepted"] + table["pos_reviewed"] + table["pos_missed"] == table["n_pos"]).all()


def test_mlp_outputs_are_probabilities_with_a_consistent_class(pipeline):
    cfg = pipeline[0]
    for system in ("baseline_mlp", "tuned_mlp"):
        frame = pd.read_csv(cfg.paths.outputs_dir / "predictions" / f"test_{system}.csv")
        assert frame["p_unstable"].between(0, 1).all()
        assert ((frame["p_unstable"] >= 0.5).astype(int) == frame["y_pred"]).all()


def test_hybrid_rows_follow_the_policy_table(pipeline):
    cfg = pipeline[0]
    for system in ("baseline_hybrid", "tuned_hybrid"):
        frame = pd.read_csv(cfg.paths.outputs_dir / "predictions" / f"test_{system}.csv", dtype=str,
                            keep_default_na=False)
        assert set(frame["reason"]) <= {"agree", "disagree", "expert_uncertain_mlp_confident",
                                        "expert_uncertain_mlp_unsure"}
        assert ((frame["action"] == "review") == (frame["final_label"] == "review")).all()
        agree = frame[frame["reason"] == "agree"]
        assert (agree["expert_pred"] == agree["mlp_pred"]).all()
        assert (agree["final_label"] == agree["mlp_pred"]).all()
        assert (frame[frame["reason"] == "disagree"]["action"] == "review").all()


def test_hybrid_files_match_a_recomputation_from_the_mlp_and_expert_files(pipeline):
    cfg = pipeline[0]
    pred_dir = cfg.paths.outputs_dir / "predictions"
    for mlp, hyb in (("baseline_mlp", "baseline_hybrid"), ("tuned_mlp", "tuned_hybrid")):
        again = hybrid.apply_hybrid(hybrid.read_predictions(pred_dir, "test", "expert"),
                                    hybrid.read_predictions(pred_dir, "test", mlp), cfg.hybrid)
        assert again.to_csv(index=False) == (pred_dir / f"test_{hyb}.csv").read_text(encoding="utf-8")


def test_the_frozen_rules_cover_both_classes_and_never_conflict(pipeline):
    cfg = pipeline[0]
    rules = json.loads((cfg.paths.outputs_dir / "models" / "rules.json").read_text(encoding="utf-8"))
    assert {r["conclusion"] for r in rules} == {0, 1}
    expert = _predictions(cfg, "test", "expert")
    assert (expert["conflict"] != "both_classes").all()
    assert ((expert["y_pred"] == "uncertain") == (expert["fired_rules"] == "")).all()


def test_tuning_trial_zero_reproduces_the_baseline(pipeline):
    cfg = pipeline[0]
    trials = pd.read_csv(cfg.paths.outputs_dir / "logs" / "tuning_trials.csv")
    baseline = json.loads((cfg.paths.outputs_dir / "models" / "baseline_mlp.json").read_text(encoding="utf-8"))
    assert len(trials) == 4
    assert trials.loc[0, "val_macro_f1"] == baseline["val_metrics"]["macro_f1"]


def test_the_loss_logs_have_one_row_per_epoch(pipeline):
    cfg = pipeline[0]
    for name in ("baseline", "tuned"):
        log = pd.read_csv(cfg.paths.outputs_dir / "logs" / f"loss_{name}.csv")
        assert list(log.columns) == ["epoch", "train_loss", "val_loss"]
        assert log["epoch"].tolist() == list(range(1, cfg.mlp_baseline.epochs + 1))


def test_a_second_run_in_the_same_folder_leaves_predictions_byte_identical(pipeline):
    cfg, path, _ = pipeline
    before = _prediction_bytes(cfg)
    run_pipeline(path)
    assert _prediction_bytes(cfg) == before
    assert len(before) == 15


def test_a_fresh_folder_gives_identical_predictions(pipeline, tmp_path):
    cfg, path, _ = pipeline
    run_pipeline(path, output_dir=tmp_path)
    assert _prediction_bytes(load_config(path, output_dir=tmp_path)) == _prediction_bytes(cfg)


def test_changing_the_seed_raises_the_frozen_error_in_the_same_folder(pipeline):
    cfg, _, root = pipeline
    other = write_config(root, seed=7, name="seed7.yaml")
    before = _prediction_bytes(cfg)
    with pytest.raises(RuntimeError, match="Frozen results are never overwritten"):
        run.run_data_stage(load_config(other))
    assert _prediction_bytes(cfg) == before


def test_changing_the_seed_works_in_a_new_folder(pipeline, tmp_path):
    cfg, _, root = pipeline
    other = write_config(root, seed=7, name="seed7.yaml")
    run_pipeline(other, output_dir=tmp_path)
    moved = load_config(other, output_dir=tmp_path)
    new_split = data.load_split(moved.paths.processed_dir / "split.csv")
    assert not new_split.equals(data.load_split(cfg.paths.processed_dir / "split.csv"))
    table = pd.read_csv(moved.paths.outputs_dir / "tables" / "results_test.csv")
    assert (table["decided"] + table["reviews"] == SPLIT_SIZES["test"]).all()


def test_duplicate_consumer_permutations_stop_the_pipeline(make_config):
    cfg, _ = make_config(n_rows=100)
    raw = pd.read_csv(cfg.paths.raw_csv)
    swapped = raw.iloc[[0]].copy()
    swapped[["tau2", "tau3", "p2", "p3", "g2", "g3"]] = raw.iloc[0][["tau3", "tau2", "p3", "p2", "g3", "g2"]].to_numpy()
    pd.concat([raw.iloc[:99], swapped]).to_csv(cfg.paths.raw_csv, index=False)
    with pytest.raises(RuntimeError, match="grouped split is required"):
        run.run_data_stage(cfg)
