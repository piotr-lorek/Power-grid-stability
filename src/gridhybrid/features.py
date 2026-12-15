"""Derived consumer features, the feature table and the train-only scaler (M1).

Spec: docs/DATA_PIPELINE.md §4-5. Derived features are per-row (no fitting);
the scaler is fitted on training rows only.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from gridhybrid.config import Config
from gridhybrid.data import feature_columns, make_label


def add_derived_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Return a copy of ``df`` with tau_c_mean, tau_c_max, g_c_mean, g_c_max (original units)."""
    out = df.copy()
    for f in cfg.features.derived:
        values = out[list(f.columns)]
        out[f.name] = values.mean(axis=1) if f.agg == "mean" else values.max(axis=1)
    return out


def build_feature_table(raw: pd.DataFrame, split_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """``row_id, split, y`` + the 15 inputs in original units. No excluded column survives."""
    with_derived = add_derived_features(raw, cfg)
    cols = feature_columns(cfg)
    table = pd.DataFrame({"row_id": raw["row_id"].to_numpy(), "y": make_label(raw, cfg).to_numpy()})
    table = table.join(with_derived[cols].reset_index(drop=True))
    table = table.merge(split_df, on="row_id", validate="one_to_one")
    table = table[["row_id", "split", "y", *cols]].sort_values("row_id").reset_index(drop=True)
    assert len(table) == len(raw), "rows were dropped while building the feature table"
    return table


def fit_scaler(table: pd.DataFrame, cfg: Config) -> StandardScaler:
    """StandardScaler fitted on the training rows only (REQ-D3)."""
    train = table.loc[table["split"] == "train", feature_columns(cfg)]
    return StandardScaler().fit(train.to_numpy())


def scale(table: pd.DataFrame, scaler: StandardScaler, cfg: Config) -> np.ndarray:
    """Apply the frozen scaler to any rows of the table, in the fixed column order."""
    return scaler.transform(table[feature_columns(cfg)].to_numpy())


def save_scaler(scaler: StandardScaler, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: str | Path) -> StandardScaler:
    return joblib.load(path)
