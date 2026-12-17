"""Grid search over the lab MLP (M5, REQ-T1...T3: 4 trials, lab-style, full batch).

Every trial uses the same split, the same 15 scaled inputs, Adam, full batch,
200 fixed epochs, no early stopping, and is re-seeded with cfg.seed (inside
``train_mlp``), so trial 0 reproduces the frozen baseline exactly.
Selection: highest validation macro-F1 at threshold 0.50, compared after
rounding to ``tie_round_decimals``; ties go to the smaller width, then the
lower trial number.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gridhybrid.config import Config
from gridhybrid.metrics import classification_metrics
from gridhybrid.train import TrainResult, predict_label, predict_proba, train_from_config


def grid_trials(cfg: Config) -> list[dict]:
    """Trials in the fixed loop order width -> lr -> batch."""
    t = cfg.tuning
    combos = itertools.product(t.hidden_widths, t.learning_rates, t.batch_sizes)
    return [{"trial": k, "width": w, "lr": lr, "batch_size": "full" if b is None else b}
            for k, (w, lr, b) in enumerate(combos)]


@dataclass
class GridResult:
    trials: pd.DataFrame                 # the tuning_trials.csv log
    runs: list[TrainResult]              # index = trial number
    selected: int


def run_grid(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
             cfg: Config) -> GridResult:
    rows, runs = [], []
    for spec in grid_trials(cfg):
        if spec["batch_size"] != "full":
            raise ValueError("only full-batch trials are allowed (lab protocol)")
        res = train_from_config(X_train, y_train, X_val, y_val, cfg.mlp_baseline, seed=cfg.seed,
                                hidden=spec["width"], lr=spec["lr"])
        p_val = predict_proba(res.model, X_val)
        m = classification_metrics(y_val, predict_label(p_val, cfg.tuning.selection_threshold))
        last = res.history.iloc[-1]
        rows.append({**spec, "epochs_run": int(last["epoch"]),
                     "train_loss_final": float(last["train_loss"]), "val_loss_final": float(last["val_loss"]),
                     "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"],
                     "runtime_s": round(res.runtime_s, 3)})
        runs.append(res)
    trials = pd.DataFrame(rows)
    selected = select_trial(trials, cfg)
    trials["selected"] = trials["trial"] == selected
    return GridResult(trials=trials, runs=runs, selected=selected)


def select_trial(trials: pd.DataFrame, cfg: Config) -> int:
    """Highest rounded val macro-F1; ties -> smaller width, then lower trial number."""
    t = cfg.tuning
    if t.selection_metric != "val_macro_f1":
        raise ValueError(f"unsupported selection metric {t.selection_metric}")
    keys = {"smaller_width": ("width", True), "lower_trial": ("trial", True)}
    ranked = trials.assign(score=trials["val_macro_f1"].round(t.tie_round_decimals))
    by = ["score"] + [keys[k][0] for k in t.tie_breaks]
    ascending = [False] + [keys[k][1] for k in t.tie_breaks]
    return int(ranked.sort_values(by, ascending=ascending).iloc[0]["trial"])
