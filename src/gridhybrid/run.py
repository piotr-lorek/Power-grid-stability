"""CLI mirror of the notebook: ``python -m gridhybrid.run --stage data|eda|...|all``.

``--stage all`` also writes the report. ``--stage benchmark`` (not part of ``all``) runs the multi-seed
benchmark. ``--stage benchmark-figures`` (also not part of ``all``) redraws the benchmark figures from the
saved ``outputs/benchmark/*.csv`` without retraining. ``--output-dir DIR`` keeps a rerun out of the frozen folders."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
import torch

from gridhybrid import benchmark, benchmark_plots, data, eda, features, hybrid, metrics, plots, trace, train, tuning
from gridhybrid.config import Config, load_config, set_seeds
from gridhybrid.constants import FROZEN_HINT, UNCERTAIN
from gridhybrid.expert import facts as expert_facts
from gridhybrid.expert import rules as expert_rules
from gridhybrid.expert.engine import ExpertSystem
from gridhybrid.report import ClaimCheckError, write_report


@dataclass
class DataStageResult:
    table: pd.DataFrame          # row_id, split, y, 15 features (original units)
    split_counts: pd.DataFrame
    manifest: dict


def run_data_stage(cfg: Config) -> DataStageResult:
    """Load, validate, split, derive features and fit the train-only scaler."""
    set_seeds(cfg.seed)
    raw = data.load_raw(cfg.paths.raw_csv, cfg)
    dups = data.duplicate_counts(raw, cfg)
    if dups["permutation_key_duplicates"] > 0:
        raise RuntimeError(f"{dups['permutation_key_duplicates']} consumer-permutation duplicates: "
                           "a grouped split is required and is not implemented")

    labels = pd.DataFrame({"row_id": raw["row_id"], "y": data.make_label(raw, cfg)})
    split_df = data.make_split(labels["row_id"], labels["y"], cfg)
    data.save_split(split_df, cfg.paths.processed_dir / "split.csv")
    counts = data.split_counts(split_df, labels)

    table = features.build_feature_table(raw, split_df, cfg)
    scaler = features.fit_scaler(table, cfg)
    features.save_scaler(scaler, cfg.paths.processed_dir / "scaler.joblib")
    table.to_parquet(cfg.paths.processed_dir / "features_original_units.parquet", index=False)

    tables_dir = cfg.paths.outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(tables_dir / "split_counts.csv", index=False)

    manifest = {
        "file": cfg.paths.raw_csv.name,
        "sha256": data.sha256_file(cfg.paths.raw_csv),
        "n_rows": len(raw),
        "columns": [c for c in raw.columns if c != "row_id"],
        **dups,
        "seed": cfg.seed,
        "split_type": "stratified (plain)",
        "feature_columns": data.feature_columns(cfg),
        "excluded_columns": list(cfg.data.excluded_columns),
    }
    logs_dir = cfg.paths.outputs_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    with open(logs_dir / "data_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return DataStageResult(table=table, split_counts=counts, manifest=manifest)


@dataclass
class EDAStageResult:
    directions: pd.DataFrame
    heatmaps: dict[str, tuple[pd.DataFrame, pd.DataFrame]]
    figures: dict[str, plt.Figure]


def run_eda_stage(cfg: Config, result: DataStageResult) -> EDAStageResult:
    """EDA on the training rows only. Writes tables and eda_*.png figures."""
    train = result.table[result.table["split"] == "train"].reset_index(drop=True)
    directions = eda.direction_table(train, cfg)
    tables_dir = cfg.paths.outputs_dir / "tables"
    directions.to_csv(tables_dir / "eda_direction_train.csv", index=False)

    figs = {
        "class_balance": plots.plot_class_balance(result.split_counts, cfg),
        "histograms": plots.plot_feature_histograms(train, data.feature_columns(cfg), cfg),
        "tercile_rates": plots.plot_tercile_rates(directions, float(train["y"].mean()), cfg),
    }
    heatmaps = {}
    for agg in ("mean", "max"):
        tau_col, g_col = f"tau_c_{agg}", f"g_c_{agg}"
        rate, count = eda.tercile_heatmap(train, tau_col, g_col, cfg)
        heatmaps[agg] = (rate, count)
        rate.to_csv(tables_dir / f"eda_heatmap_{agg}_rate_train.csv")
        count.to_csv(tables_dir / f"eda_heatmap_{agg}_count_train.csv")
        figs[f"heatmap_{agg}"] = plots.plot_tercile_heatmap(rate, count, f"eda_heatmap_{agg}.png", cfg)
    return EDAStageResult(directions=directions, heatmaps=heatmaps, figures=figs)


@dataclass
class MLPStageResult:
    name: str
    model: object
    history: pd.DataFrame
    predictions: dict[str, pd.DataFrame]   # split -> MLP output contract
    val_metrics: dict[str, float]


def _model_inputs(cfg: Config, table: pd.DataFrame):
    """Scaled 15-feature matrix (frozen train-only scaler), labels and split masks."""
    scaler = features.load_scaler(cfg.paths.processed_dir / "scaler.joblib")
    X = features.scale(table, scaler, cfg)
    y = table["y"].to_numpy()
    mask = {s: (table["split"] == s).to_numpy() for s in data.SPLITS}
    return X, y, mask


def _save_mlp_outputs(cfg: Config, name: str, loss_file: str, res: train.TrainResult, X, y, mask,
                      table: pd.DataFrame, mlp_cfg, extra: dict) -> MLPStageResult:
    """Freeze weights, write loss log, settings JSON and train/val/test predictions."""
    out = cfg.paths.outputs_dir
    train.save_frozen_model(res.model, out / "models" / f"{name}.pt", cfg.mlp_freeze_atol)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    res.history.to_csv(out / "logs" / loss_file, index=False)

    predictions = {}
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for s in data.SPLITS:
        p = train.predict_proba(res.model, X[mask[s]])
        frame = train.predictions_frame(table.loc[mask[s], "row_id"].to_numpy(), y[mask[s]], p,
                                        mlp_cfg.class_threshold)
        frame.to_csv(out / "predictions" / f"{s}_{name}.csv", index=False)
        predictions[s] = frame

    val = predictions["val"]
    val_metrics = metrics.classification_metrics(val["y_true"], val["y_pred"])
    last = res.history.iloc[-1]
    train.write_settings_json(out / "models" / f"{name}.json", mlp_cfg, {
        "in_dim": int(X.shape[1]), "inputs": data.feature_columns(cfg), "seed": cfg.seed,
        "epochs_run": int(last["epoch"]), "train_loss_final": float(last["train_loss"]),
        "val_loss_final": float(last["val_loss"]), "val_metrics": val_metrics,
        "runtime_s": round(res.runtime_s, 3), **extra,
    })
    return MLPStageResult(name=name, model=res.model, history=res.history,
                          predictions=predictions, val_metrics=val_metrics)


def run_baseline_stage(cfg: Config, result: DataStageResult) -> MLPStageResult:
    """Train the course MLP (frozen once written) and write weights, settings, loss log, predictions.

    Only validation metrics are computed. Test predictions are written, not scored.
    """
    X, y, mask = _model_inputs(cfg, result.table)
    res = train.train_from_config(X[mask["train"]], y[mask["train"]], X[mask["val"]], y[mask["val"]],
                                  cfg.mlp_baseline, seed=cfg.seed)
    return _save_mlp_outputs(cfg, "baseline_mlp", "loss_baseline.csv", res, X, y, mask,
                             result.table, cfg.mlp_baseline, {})


@dataclass
class TuningStageResult:
    grid: tuning.GridResult
    tuned: MLPStageResult
    baseline_val_macro_f1: float


def run_tuning_stage(cfg: Config, result: DataStageResult) -> TuningStageResult:
    """Grid search, trial-0 check, freeze the winner, write tuned MLP outputs and logs."""
    X, y, mask = _model_inputs(cfg, result.table)
    grid = tuning.run_grid(X[mask["train"]], y[mask["train"]], X[mask["val"]], y[mask["val"]], cfg)

    # Trial 0 is the baseline configuration and must reproduce it
    # (val macro-F1 exactly, weights within freeze_atol).
    with open(cfg.paths.outputs_dir / "models" / "baseline_mlp.json", encoding="utf-8") as fh:
        baseline_f1 = json.load(fh)["val_metrics"]["macro_f1"]
    trial0 = grid.trials.iloc[0]
    assert (trial0["width"], trial0["lr"]) == (cfg.mlp_baseline.hidden_width, cfg.mlp_baseline.learning_rate)
    assert trial0["val_macro_f1"] == baseline_f1, "trial 0 does not reproduce the baseline val macro-F1"
    frozen = torch.load(cfg.paths.outputs_dir / "models" / "baseline_mlp.pt", weights_only=True)
    assert train.weights_match(frozen, grid.runs[0].model.state_dict(), cfg.mlp_freeze_atol), \
        f"trial 0 weights differ from the frozen baseline. {FROZEN_HINT}"

    logs = cfg.paths.outputs_dir / "logs"
    (logs / "tuning").mkdir(parents=True, exist_ok=True)
    train.write_log_keep_runtime(grid.trials, logs / "tuning_trials.csv")
    for k, run in enumerate(grid.runs):
        run.history.to_csv(logs / "tuning" / f"trial_{k}.csv", index=False)

    sel = grid.trials.iloc[grid.selected]
    tuned_cfg = dataclasses.replace(cfg.mlp_baseline, hidden_width=int(sel["width"]),
                                    learning_rate=float(sel["lr"]))
    tuned = _save_mlp_outputs(cfg, "tuned_mlp", "loss_tuned.csv", grid.runs[grid.selected], X, y, mask,
                              result.table, tuned_cfg,
                              {"selected_trial": int(sel["trial"]),
                               "selection": f"max val macro-F1 rounded to {cfg.tuning.tie_round_decimals} d.p.; "
                                            f"ties: {', '.join(cfg.tuning.tie_breaks)}"})
    return TuningStageResult(grid=grid, tuned=tuned, baseline_val_macro_f1=baseline_f1)


def expert_summary(pred: pd.DataFrame) -> dict:
    """Coverage and accuracy on decided cases of an expert prediction frame."""
    decided = pred[pred["y_pred"] != UNCERTAIN]
    n = len(pred)
    acc = float((decided["y_pred"].astype(int) == decided["y_true"]).mean()) if len(decided) else "undefined"
    return {"n": n, "decided": len(decided), "coverage": len(decided) / n, "accuracy_decided": acc,
            **{f"conflict_{k}": int((pred["conflict"] == k).sum()) for k in ("none", "no_rule", "both_classes")}}


@dataclass
class ExpertStageResult:
    system: ExpertSystem
    support_train: pd.DataFrame
    support_val: pd.DataFrame
    predictions: dict[str, pd.DataFrame]
    summaries: dict[str, dict]       # train and val only; test is not scored before the final evaluation


def run_expert_stage(cfg: Config, result: DataStageResult) -> ExpertStageResult:
    """Fit thresholds and select rules on train, freeze both, predict every split."""
    table = result.table
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"]

    thresholds = expert_facts.fit_thresholds(train, cfg)
    expert_facts.save_thresholds(thresholds, cfg.paths.processed_dir / "fact_thresholds.json")

    candidates = expert_rules.candidate_rules(cfg)
    support_train = expert_rules.support_table(expert_facts.extract_facts(train, thresholds, cfg),
                                               train["y"], candidates)
    accepted, support_train = expert_rules.select_rules(support_train, candidates, cfg)
    support_val = expert_rules.support_table(expert_facts.extract_facts(val, thresholds, cfg),
                                             val["y"], candidates)

    out = cfg.paths.outputs_dir
    expert_rules.save_rules(accepted, out / "models" / "rules.json")
    support_train.to_csv(out / "tables" / "rule_support_train.csv", index=False)
    support_val.to_csv(out / "tables" / "rule_support_val.csv", index=False)
    (out / "tables" / "rules.md").write_text(expert_rules.rules_to_markdown(accepted, cfg), encoding="utf-8")

    system = ExpertSystem(thresholds, accepted, cfg)
    predictions = {}
    for s in data.SPLITS:
        pred = system.predict(table[table["split"] == s])
        pred.to_csv(out / "predictions" / f"{s}_expert.csv", index=False)
        predictions[s] = pred
    summaries = {s: expert_summary(predictions[s]) for s in ("train", "val")}
    return ExpertStageResult(system, support_train, support_val, predictions, summaries)


@dataclass
class HybridStageResult:
    name: str
    predictions: dict[str, pd.DataFrame]
    sanity_val: pd.DataFrame          # MLP / expert / hybrid on validation only
    reasons_val: pd.Series


def run_hybrid_stage(cfg: Config, mlp_name: str = "baseline_mlp",
                     hybrid_name: str = "baseline_hybrid") -> HybridStageResult:
    """Apply the fixed policy to the frozen expert file and one MLP's predictions (all splits).

    Reads prediction files only: nothing is retrained. Only validation is summarised.
    """
    pred_dir = cfg.paths.outputs_dir / "predictions"
    predictions = {}
    for s in data.SPLITS:
        frame = hybrid.apply_hybrid(hybrid.read_predictions(pred_dir, s, "expert"),
                                    hybrid.read_predictions(pred_dir, s, mlp_name), cfg.hybrid)
        frame.to_csv(pred_dir / f"{s}_{hybrid_name}.csv", index=False)
        predictions[s] = frame

    val_mlp = hybrid.read_predictions(pred_dir, "val", mlp_name)
    val_exp = hybrid.read_predictions(pred_dir, "val", "expert")
    val_hyb = predictions["val"]
    sanity = metrics.metrics_table({
        mlp_name: (val_mlp["y_true"], val_mlp["y_pred"]),
        "expert": (val_exp["y_true"], val_exp["y_pred"]),
        hybrid_name: (val_hyb["y_true"], val_hyb["final_label"]),
    })
    sanity.to_csv(cfg.paths.outputs_dir / "tables" / f"sanity_val_{hybrid_name}.csv", index=False)
    reasons = val_hyb["reason"].value_counts().reindex(
        ["agree", "disagree", "expert_uncertain_mlp_confident", "expert_uncertain_mlp_unsure"], fill_value=0)
    return HybridStageResult(hybrid_name, predictions, sanity, reasons)


@dataclass
class EvaluationResult:
    results_test: pd.DataFrame
    results_val: pd.DataFrame
    delta: pd.DataFrame
    transitions: pd.DataFrame
    transition_counts: dict
    worked_cases: str
    posthoc_stab: pd.DataFrame
    figures: dict


def load_system_outputs(cfg: Config, split: str) -> dict[str, pd.DataFrame]:
    pred_dir = cfg.paths.outputs_dir / "predictions"
    return {name: hybrid.read_predictions(pred_dir, split, name) for name, _, _ in metrics.SYSTEMS}


def posthoc_stab(cfg: Config, outputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Post-hoc only (everything is frozen): |stab| of test cases by outcome, per system.

    stab is never an input; this only asks whether errors sit near the stability boundary.
    """
    raw = data.load_raw(cfg.paths.raw_csv, cfg)
    abs_stab = raw["stab"].abs()
    rows = []
    for name, label, col in metrics.SYSTEMS:
        df = outputs[name]
        oc = metrics.outcomes(df["y_true"], df[col])
        vals = abs_stab.loc[df["row_id"].to_numpy()].to_numpy()
        for outcome in metrics.OUTCOMES:
            m = (oc == outcome).to_numpy()
            rows.append({"system": label, "outcome": outcome, "n": int(m.sum()),
                         "median_abs_stab": float(pd.Series(vals[m]).median()) if m.any() else float("nan")})
    return pd.DataFrame(rows)


def run_evaluation_stage(cfg: Config, result: DataStageResult) -> EvaluationResult:
    """Score the five frozen systems on test (headline) and validation (supplementary)."""
    tables = cfg.paths.outputs_dir / "tables"
    test, val = load_system_outputs(cfg, "test"), load_system_outputs(cfg, "val")
    # Identical test cases for all five systems, and every test row present.
    metrics.check_same_cases(test)
    test_ids = set(result.table.loc[result.table["split"] == "test", "row_id"])
    assert all(set(df["row_id"]) == test_ids for df in test.values()), "a system is missing test rows"

    res_test, res_val = metrics.results_table(test), metrics.results_table(val)
    res_test.to_csv(tables / "results_test.csv", index=False)
    (tables / "results_test.md").write_text(
        metrics.results_markdown(res_test, "Table 1 - test set (headline)"), encoding="utf-8")
    res_val.to_csv(tables / "results_val.csv", index=False)
    (tables / "results_val.md").write_text(
        metrics.results_markdown(res_val, "Supplementary - validation set (used for design and selection)"),
        encoding="utf-8")

    delta = metrics.delta_table(res_test)
    matrix, counts = metrics.hybrid_transitions(test["baseline_hybrid"], test["tuned_hybrid"])
    delta.to_csv(tables / "hybrid_delta_test.csv", index=False)
    matrix.to_csv(tables / "hybrid_transitions_test.csv")
    with open(tables / "hybrid_transition_counts_test.json", "w", encoding="utf-8") as fh:
        json.dump(counts, fh, indent=2)

    logs = cfg.paths.outputs_dir / "logs"
    figs = {
        "loss_curves": plots.plot_loss_curves({
            "Baseline MLP (width 16, lr 0.001)": pd.read_csv(logs / "loss_baseline.csv"),
            f"Tuned MLP (width {cfg_tuned_width(cfg)}, lr {cfg_tuned_lr(cfg)})": pd.read_csv(logs / "loss_tuned.csv"),
        }, cfg),
        "outcomes_stacked": plots.plot_outcomes_stacked(res_test, cfg),
    }

    system = ExpertSystem(expert_facts.load_thresholds(cfg.paths.processed_dir / "fact_thresholds.json"),
                          expert_rules.load_rules(cfg.paths.outputs_dir / "models" / "rules.json"), cfg)
    case_a = trace.select_case_a(test["baseline_hybrid"])
    case_b = trace.select_case_b(test["baseline_hybrid"], cfg.hybrid)
    worked = "\n".join([
        "## Worked cases (test set, selected from the baseline hybrid)", "",
        trace.format_case("Case A - agreement", case_a, result.table, system,
                          test["baseline_hybrid"], test["tuned_hybrid"]),
        trace.format_case("Case B - disagreement", case_b, result.table, system,
                          test["baseline_hybrid"], test["tuned_hybrid"]),
    ])
    (tables / "worked_cases.md").write_text(worked, encoding="utf-8")

    stab = posthoc_stab(cfg, test)
    stab.to_csv(tables / "posthoc_stab_test.csv", index=False)
    return EvaluationResult(res_test, res_val, delta, matrix, counts, worked, stab, figs)


@dataclass
class RulesCheckResult:
    table: pd.DataFrame          # test and validation, each hybrid next to its no-rules variant
    figure: plt.Figure


def run_rules_check(cfg: Config) -> RulesCheckResult:
    """Post-hoc, after the final evaluation: what do the rules add beyond the option to abstain?

    Reads the saved predictions only. Nothing is trained, selected or changed.
    """
    parts = {}
    for split, name in (("test", "test"), ("val", "validation")):
        parts[split] = metrics.no_rules_table(load_system_outputs(cfg, split), cfg.hybrid)
        parts[split].insert(0, "split", name)
    table = pd.concat(parts.values(), ignore_index=True)
    table.to_csv(cfg.paths.outputs_dir / "tables" / "posthoc_no_rules.csv", index=False)
    results = metrics.results_table(load_system_outputs(cfg, "test"))
    return RulesCheckResult(table, plots.plot_coverage_accuracy(results, parts["test"], cfg))


def _tuned_settings(cfg: Config) -> dict:
    with open(cfg.paths.outputs_dir / "models" / "tuned_mlp.json", encoding="utf-8") as fh:
        return json.load(fh)


def cfg_tuned_width(cfg: Config) -> int:
    return int(_tuned_settings(cfg)["hidden_width"])


def cfg_tuned_lr(cfg: Config) -> float:
    return float(_tuned_settings(cfg)["learning_rate"])


def _print_data(result: DataStageResult) -> None:
    print("Data manifest:", json.dumps({k: result.manifest[k] for k in
          ("sha256", "n_rows", "exact_duplicates", "permutation_key_duplicates")}))
    print("\nSplit counts:\n", result.split_counts.to_string(index=False))


def _print_eda(cfg: Config, result: DataStageResult) -> None:
    eda_result = run_eda_stage(cfg, result)
    print("\nDirection table (train):\n", eda_result.directions.round(4).to_string(index=False))
    for agg, (rate, _count) in eda_result.heatmaps.items():
        print(f"\nUnstable rate, tau_c_{agg} (rows) x g_c_{agg} (cols), train:\n", rate.round(3).to_string())
    plt.close("all")


def _print_baseline(cfg: Config, result: DataStageResult) -> None:
    mlp_result = run_baseline_stage(cfg, result)
    last = mlp_result.history.iloc[-1]
    print(f"\nBaseline MLP: {int(last['epoch'])} epochs, final train BCE {last['train_loss']:.4f}, "
          f"val BCE {last['val_loss']:.4f}")
    print("Validation metrics:", {k: round(v, 4) for k, v in mlp_result.val_metrics.items()})


def _print_expert(cfg: Config, result: DataStageResult) -> None:
    ex = run_expert_stage(cfg, result)
    cols = ["rule", "if", "then", "support", "support_pct", "precision", "lift", "decision"]
    print("\nRule support (train):\n", ex.support_train[cols].round(4).to_string(index=False))
    print("\nRule support (val, transparency only):\n", ex.support_val[cols[:-1]].round(4).to_string(index=False))
    print("\nFrozen rule base:\n" + expert_rules.rules_to_markdown(ex.system.rules, cfg))
    for s, summ in ex.summaries.items():
        print(f"Expert {s}:", {k: round(v, 4) if isinstance(v, float) else v for k, v in summ.items()})


def _print_hybrid(cfg: Config) -> None:
    hy = run_hybrid_stage(cfg)
    print("\nValidation sanity table (not the test results):\n", hy.sanity_val.round(4).to_string(index=False))
    print("\nBaseline hybrid reasons (val):\n", hy.reasons_val.to_string())


def _print_tuning(cfg: Config, result: DataStageResult) -> None:
    tu = run_tuning_stage(cfg, result)
    trials = tu.grid.trials.drop(columns="runtime_s").round(4)
    print("\nTuning trials (validation):\n", trials.to_string(index=False))
    print(f"Trial 0 reproduces the baseline: val macro-F1 {tu.baseline_val_macro_f1:.4f}")
    sel = tu.grid.trials.iloc[tu.grid.selected]
    print(f"Selected trial {int(sel['trial'])}: width {int(sel['width'])}, lr {sel['lr']}, "
          f"val macro-F1 {sel['val_macro_f1']:.4f}")
    th = run_hybrid_stage(cfg, mlp_name="tuned_mlp", hybrid_name="tuned_hybrid")
    print("\nValidation sanity table, tuned (not the test results):\n",
          th.sanity_val.round(4).to_string(index=False))
    print("\nTuned hybrid reasons (val):\n", th.reasons_val.to_string())


def _print_evaluation(cfg: Config, result: DataStageResult) -> None:
    ev = run_evaluation_stage(cfg, result)
    print("\n" + metrics.results_markdown(ev.results_test, "Table 1 - test set (headline)"))
    print(metrics.results_markdown(ev.results_val, "Supplementary - validation set"))
    print("Baseline -> tuned hybrid (test):\n", ev.delta.to_string(index=False))
    print("\nOutcome transitions (rows baseline, columns tuned):\n", ev.transitions.to_string())
    print("\nTransition counts:", ev.transition_counts)
    print("\n" + ev.worked_cases)
    print("Post-hoc, rules switched off:\n", run_rules_check(cfg).table[
        ["split", "label", "decided", "accuracy_decided", "incorrect", "pos_missed", "false_alarms"]
    ].round(4).to_string(index=False), "\n")
    print("Post-hoc |stab| by outcome (test):\n", ev.posthoc_stab.round(4).to_string(index=False))
    plt.close("all")


def _print_report(cfg: Config, default_folder: bool = True) -> None:
    """Write the report. A failed claim check is an error for the default folder and a warning otherwise."""
    try:
        path = write_report(cfg)
    except ClaimCheckError as err:
        if default_folder:
            raise SystemExit(f"error: {err}") from None
        print(f"\nwarning: {err}", file=sys.stderr)
        return
    print(f"\nReport written to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        help="benchmark runs the multi-seed benchmark; benchmark-figures redraws its figures "
                             "from the saved CSVs; all runs the original pipeline and the report",
                        choices=["data", "eda", "baseline", "expert", "hybrid", "tuning", "evaluate", "benchmark",
                                 "benchmark-figures", "all"])
    parser.add_argument("--workers", type=int, default=None,
                        help="parallel seeds for --stage benchmark (default: benchmark.workers in the config)")
    parser.add_argument("--config", default=None, help="YAML settings (default: configs/default.yaml)")
    parser.add_argument("--output-dir", default=None,
                        help="write processed data, outputs, figures and report here instead of the "
                             "frozen default folders")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, output_dir=args.output_dir)
    stage = args.stage

    result = run_data_stage(cfg)
    pd.set_option("display.width", 140)
    _print_data(result)
    if stage in ("eda", "all"):
        _print_eda(cfg, result)
    if stage in ("baseline", "all"):
        _print_baseline(cfg, result)
    if stage in ("expert", "all"):
        _print_expert(cfg, result)
    if stage in ("hybrid", "all"):
        _print_hybrid(cfg)
    if stage in ("tuning", "all"):
        _print_tuning(cfg, result)
    if stage in ("evaluate", "all"):
        _print_evaluation(cfg, result)
    if stage == "benchmark":
        benchmark.run_benchmark(cfg, args.workers)
        print(f"\nBenchmark written to {cfg.paths.outputs_dir / 'benchmark'}")
    if stage == "benchmark-figures":
        train = result.table[result.table["split"] == "train"]
        paths = benchmark_plots.draw_all(cfg, train)
        print(f"\nBenchmark figures written: {', '.join(p.name for p in paths)}")
    if stage == "all":
        _print_report(cfg, default_folder=args.output_dir is None)


if __name__ == "__main__":
    main()
