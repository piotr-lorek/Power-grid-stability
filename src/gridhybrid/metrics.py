"""Metrics. M2 needs only accuracy and macro-F1 for a fully-decided classifier.

The coverage / recall* / review metrics of HYBRID_AND_EVALUATION.md §2 are
added in M4/M6.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy and macro-F1 (both classes weighted equally)."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0))}
