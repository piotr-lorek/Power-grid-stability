"""CLI mirror of the notebook: ``python -m gridhybrid.run --stage data|eda|all``."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd

from gridhybrid import data, eda, features, metrics, plots, train
from gridhybrid.config import Config, load_config, set_seeds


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
                           "a grouped split is required (D-05) and is not implemented")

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


def run_baseline_stage(cfg: Config, result: DataStageResult) -> MLPStageResult:
    """Train the lab MLP (frozen after M2) and write weights, settings, loss log, predictions.

    Only validation metrics are computed. Test predictions are written, not scored.
    """
    name = "baseline_mlp"
    table = result.table
    scaler = features.load_scaler(cfg.paths.processed_dir / "scaler.joblib")
    X = features.scale(table, scaler, cfg)
    y = table["y"].to_numpy()
    mask = {s: (table["split"] == s).to_numpy() for s in data.SPLITS}

    m = cfg.mlp_baseline
    res = train.train_from_config(X[mask["train"]], y[mask["train"]], X[mask["val"]], y[mask["val"]],
                                  m, seed=cfg.seed)

    out = cfg.paths.outputs_dir
    train.save_frozen_model(res.model, out / "models" / f"{name}.pt")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    res.history.to_csv(out / "logs" / "loss_baseline.csv", index=False)

    predictions = {}
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for s in data.SPLITS:
        p = train.predict_proba(res.model, X[mask[s]])
        frame = train.predictions_frame(table.loc[mask[s], "row_id"].to_numpy(), y[mask[s]], p,
                                        m.class_threshold)
        frame.to_csv(out / "predictions" / f"{s}_{name}.csv", index=False)
        predictions[s] = frame

    val = predictions["val"]
    val_metrics = metrics.classification_metrics(val["y_true"], val["y_pred"])
    last = res.history.iloc[-1]
    train.write_settings_json(out / "models" / f"{name}.json", m, {
        "in_dim": int(X.shape[1]), "inputs": data.feature_columns(cfg), "seed": cfg.seed,
        "epochs_run": int(last["epoch"]), "train_loss_final": float(last["train_loss"]),
        "val_loss_final": float(last["val_loss"]), "val_metrics": val_metrics,
        "runtime_s": round(res.runtime_s, 3),
    })
    return MLPStageResult(name=name, model=res.model, history=res.history,
                          predictions=predictions, val_metrics=val_metrics)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["data", "eda", "baseline", "all"], default="all")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    result = run_data_stage(cfg)
    pd.set_option("display.width", 140)
    print("Data manifest:", json.dumps({k: result.manifest[k] for k in
          ("sha256", "n_rows", "exact_duplicates", "permutation_key_duplicates")}))
    print("\nSplit counts:\n", result.split_counts.to_string(index=False))
    if args.stage in ("eda", "all"):
        eda_result = run_eda_stage(cfg, result)
        print("\nDirection table (train):\n", eda_result.directions.round(4).to_string(index=False))
        for agg, (rate, count) in eda_result.heatmaps.items():
            print(f"\nUnstable rate, tau_c_{agg} (rows) x g_c_{agg} (cols), train:\n",
                  rate.round(3).to_string())
        plt.close("all")
    if args.stage in ("baseline", "all"):
        mlp_result = run_baseline_stage(cfg, result)
        last = mlp_result.history.iloc[-1]
        print(f"\nBaseline MLP: {int(last['epoch'])} epochs, final train BCE {last['train_loss']:.4f}, "
              f"val BCE {last['val_loss']:.4f}")
        print("Validation metrics:", {k: round(v, 4) for k, v in mlp_result.val_metrics.items()})


if __name__ == "__main__":
    main()
