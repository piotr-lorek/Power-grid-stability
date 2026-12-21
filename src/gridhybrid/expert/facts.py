"""Named facts from training-tercile thresholds, in original units (REQ-E1).

LOW  : value <= q_low   (q at cfg.expert.quantile_low,  fitted on train)
HIGH : value >= q_high  (q at cfg.expert.quantile_high, fitted on train)
The middle band yields no fact, so no firm decision is forced there.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridhybrid.config import Config, FactSpec
from gridhybrid.constants import FROZEN_HINT
from gridhybrid.eda import tercile_thresholds

Thresholds = dict[str, dict[str, float | str | int]]


def fact_features(cfg: Config) -> list[str]:
    """Features used by facts, in first-use order."""
    return list(dict.fromkeys(f.feature for f in cfg.expert.facts))


def fit_thresholds(train: pd.DataFrame, cfg: Config) -> Thresholds:
    """Tercile thresholds per fact feature, from the training rows passed in."""
    units = {f.feature: f.unit for f in cfg.expert.facts}
    out: Thresholds = {}
    for col in fact_features(cfg):
        q_low, q_high = tercile_thresholds(train[col], cfg)
        out[col] = {"q_low": q_low, "q_high": q_high, "unit": units[col], "n_train": int(len(train))}
    return out


def fact_value(value, threshold: dict, band: str):
    """True if ``value`` is in the fact's band. Works on scalars and arrays."""
    if band == "high":
        return np.asarray(value) >= threshold["q_high"]
    return np.asarray(value) <= threshold["q_low"]


def facts_for_row(values: dict[str, float], thresholds: Thresholds, specs: tuple[FactSpec, ...]) -> dict[str, bool]:
    return {f.name: bool(fact_value(values[f.feature], thresholds[f.feature], f.band)) for f in specs}


def extract_facts(df: pd.DataFrame, thresholds: Thresholds, cfg: Config) -> pd.DataFrame:
    """One boolean column per fact, index aligned with ``df``."""
    return pd.DataFrame({f.name: fact_value(df[f.feature].to_numpy(), thresholds[f.feature], f.band)
                         for f in cfg.expert.facts}, index=df.index)


def save_thresholds(thresholds: Thresholds, path: str | Path) -> None:
    """Write once; an existing file must hold identical thresholds (frozen after M3)."""
    path = Path(path)
    if path.exists():
        if load_thresholds(path) != thresholds:
            raise RuntimeError(f"{path} is frozen and differs from the refitted thresholds. {FROZEN_HINT}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")


def load_thresholds(path: str | Path) -> Thresholds:
    return json.loads(Path(path).read_text(encoding="utf-8"))
