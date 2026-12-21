"""Load, validate, label and split the UCI grid-stability table (M1).

The label comes from `stabf`; `stab` (whose sign is the label) and `p1`
(fully determined by p2+p3+p4) never reach a model or rule.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from gridhybrid.config import Config
from gridhybrid.constants import FROZEN_HINT

SPLITS = ("train", "val", "test")
CONSUMERS = (2, 3, 4)


# --- 1. Load and validate ----------------------------------------------------

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_raw(df: pd.DataFrame, cfg: Config) -> None:
    """Assert columns, no NaNs, known labels, stab/stabf agreement and energy balance."""
    d = cfg.data
    missing = set(d.expected_columns) - set(df.columns)
    assert not missing, f"missing columns: {sorted(missing)}"
    assert not df[list(d.expected_columns)].isna().any().any(), "NaNs present; no imputation by design"
    labels = set(df[d.label_source].unique())
    assert labels <= {d.positive_label, d.negative_label}, f"unexpected labels: {labels}"
    # Sanity check of the leak (logged, never used as a feature).
    leak_ok = (df["stab"] > 0) == (df[d.label_source] == d.positive_label)
    assert leak_ok.all(), f"stab sign disagrees with stabf on {int((~leak_ok).sum())} rows"
    balance = (df["p1"] + df["p2"] + df["p3"] + df["p4"]).abs()
    assert (balance < d.energy_balance_tol).all(), f"energy balance violated, max {balance.max()}"


def load_raw(path: str | Path, cfg: Config) -> pd.DataFrame:
    """Read the raw CSV, validate it and add ``row_id`` (original 0-based index)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset not found: {path}. Fetch it with: python -m gridhybrid.download")
    df = pd.read_csv(path)
    assert len(df) == cfg.data.expected_n_rows, f"expected {cfg.data.expected_n_rows} rows, got {len(df)}"
    validate_raw(df, cfg)
    df = df.reset_index(drop=True)
    df.insert(0, "row_id", np.arange(len(df), dtype=int))
    return df


# --- Duplicate checks ----------------------------------------------------------

def permutation_key(df: pd.DataFrame) -> pd.Series:
    """Key that is identical for rows differing only by a permutation of consumers 2-4.

    Producer values (tau1, g1) plus the sorted list of consumer (tau, p, g) triples.
    ``p1`` is omitted: it is determined by p2+p3+p4, which is permutation-invariant.
    """
    def key(row) -> tuple:
        consumers = sorted((row[f"tau{i}"], row[f"p{i}"], row[f"g{i}"]) for i in CONSUMERS)
        return (row["tau1"], row["g1"], *consumers)

    return df.apply(key, axis=1)


def duplicate_counts(df: pd.DataFrame, cfg: Config) -> dict[str, int]:
    """Exact duplicate rows and duplicates of the permutation-invariant key."""
    cols = list(cfg.data.expected_columns)
    return {
        "exact_duplicates": int(df[cols].duplicated().sum()),
        "permutation_key_duplicates": int(permutation_key(df).duplicated().sum()),
    }


# --- 2. Label and inputs ------------------------------------------------------

def make_label(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """y = 1 iff stabf == "unstable" (the positive class is unstable)."""
    return (df[cfg.data.label_source] == cfg.data.positive_label).astype(int).rename("y")


def feature_columns(cfg: Config) -> list[str]:
    """The 15 model/rule inputs. Leakage guard: never stab, stabf or p1."""
    cols = list(cfg.mlp_inputs)
    leaked = set(cols) & set(cfg.data.excluded_columns)
    assert not leaked, f"leakage: {sorted(leaked)} in feature list"
    return cols


# --- 3. Split -----------------------------------------------------------------

def make_split(row_id: pd.Series | np.ndarray, y: pd.Series | np.ndarray, cfg: Config) -> pd.DataFrame:
    """Stratified 60/20/20 split, done as two seeded ``train_test_split`` calls.

    Returns a frame ``row_id, split`` sorted by ``row_id``.
    """
    row_id = np.asarray(row_id)
    y = np.asarray(y)
    s = cfg.split
    strat = y if s.stratify else None
    rid_train, rid_rest, _, y_rest = train_test_split(
        row_id, y, test_size=s.val + s.test, stratify=strat, random_state=cfg.seed
    )
    strat_rest = y_rest if s.stratify else None
    rid_val, rid_test = train_test_split(
        rid_rest, test_size=s.test / (s.val + s.test), stratify=strat_rest, random_state=cfg.seed
    )
    parts = [pd.DataFrame({"row_id": r, "split": name})
             for r, name in zip((rid_train, rid_val, rid_test), SPLITS, strict=True)]
    return pd.concat(parts).sort_values("row_id").reset_index(drop=True)


def split_counts(split_df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Table ``split, n, n_unstable, n_stable, pct_unstable`` plus an ``all`` row.

    ``labels`` has columns ``row_id, y``.
    """
    merged = split_df.merge(labels[["row_id", "y"]], on="row_id", validate="one_to_one")
    assert len(merged) == len(split_df) == len(labels), "split and labels do not cover the same rows"
    rows = []
    for name in (*SPLITS, "all"):
        part = merged if name == "all" else merged[merged["split"] == name]
        n_pos = int(part["y"].sum())
        rows.append({"split": name, "n": len(part), "n_unstable": n_pos,
                     "n_stable": len(part) - n_pos,
                     "pct_unstable": round(100.0 * n_pos / len(part), 2)})
    return pd.DataFrame(rows)


def save_split(split_df: pd.DataFrame, path: str | Path) -> None:
    """Write split.csv once. If it exists it must be identical: never re-split."""
    path = Path(path)
    if path.exists():
        existing = load_split(path)
        if not existing.equals(split_df):
            raise RuntimeError(f"{path} exists and differs from the recomputed split. {FROZEN_HINT}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(path, index=False)


def load_split(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"row_id": int, "split": str})
