"""Metrics: accuracy / macro-F1 for model selection, and the coverage-aware
system metrics of HYBRID_AND_EVALUATION.md §2 for MLP, expert and hybrids.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

UNDEFINED = "undefined"


def _as_decision(value) -> int | None:
    """0 / 1 for a decided case (int or its text), None for review / uncertain."""
    if isinstance(value, str):
        v = value.strip()
        return int(v) if v in {"0", "1"} else None
    if value in (0, 1):
        return int(value)
    raise ValueError(f"invalid final label {value!r}")


def system_metrics(y_true, final_label) -> dict[str, int | float | str]:
    """decided, reviews, coverage, accuracy on decided, recall*, positive breakdown, false alarms.

    recall* = true unstable accepted as unstable / all actual unstable (reviewed
    positives stay in the denominator). Accuracy on decided is "undefined" when
    nothing is decided.
    """
    y = np.asarray(y_true).astype(int)
    dec = [_as_decision(v) for v in final_label]
    decided_mask = np.array([d is not None for d in dec])
    pred = np.array([d if d is not None else -1 for d in dec])
    n, n_decided = len(y), int(decided_mask.sum())
    correct = int((pred[decided_mask] == y[decided_mask]).sum())
    pos = y == 1
    pos_accepted = int((pos & (pred == 1)).sum())
    pos_reviewed = int((pos & ~decided_mask).sum())
    pos_missed = int((pos & (pred == 0)).sum())
    n_pos = int(pos.sum())
    assert pos_accepted + pos_reviewed + pos_missed == n_pos, "positive breakdown does not reconcile"
    return {
        "n": n, "decided": n_decided, "reviews": n - n_decided,
        "coverage": n_decided / n,
        "accuracy_decided": correct / n_decided if n_decided else UNDEFINED,
        "correct": correct, "incorrect": n_decided - correct,
        "recall_star": pos_accepted / n_pos if n_pos else UNDEFINED,
        "n_pos": n_pos, "pos_accepted": pos_accepted, "pos_reviewed": pos_reviewed, "pos_missed": pos_missed,
        "false_alarms": int(((y == 0) & (pred == 1)).sum()),
    }


def metrics_table(systems: dict[str, tuple]) -> pd.DataFrame:
    """One row per system from {name: (y_true, final_label)}; all must share N."""
    rows = [{"system": name, **system_metrics(y, f)} for name, (y, f) in systems.items()]
    table = pd.DataFrame(rows)
    assert table["n"].nunique() == 1, "systems evaluated on different numbers of cases"
    assert ((table["decided"] + table["reviews"]) == table["n"]).all()
    return table


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy and macro-F1 (both classes weighted equally)."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0))}
