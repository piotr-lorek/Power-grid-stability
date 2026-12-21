"""Metrics: accuracy / macro-F1 for model selection, and the coverage-aware
system metrics (coverage, accuracy on decided cases, recall*) for MLP, expert and hybrids.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from gridhybrid.config import HybridConfig
from gridhybrid.constants import REVIEW, UNCERTAIN
from gridhybrid.hybrid import review_band_labels

UNDEFINED = "undefined"


def as_decision(value) -> int | None:
    """0 / 1 for a decided case (int or its text), None for review / uncertain.

    Any other value raises ValueError, so a typo cannot silently count as a review.
    """
    if isinstance(value, str):
        v = value.strip()
        if v in {"0", "1"}:
            return int(v)
        if v in {REVIEW, UNCERTAIN}:
            return None
        raise ValueError(f"invalid final label {value!r}")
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
    dec = [as_decision(v) for v in final_label]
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


# --- Final evaluation (M6): five systems on identical cases -------------------

# (file name, table label, column holding the final 0 / 1 / review decision)
SYSTEMS = (
    ("baseline_mlp", "Baseline MLP", "y_pred"),
    ("expert", "Expert system", "y_pred"),
    ("baseline_hybrid", "Baseline hybrid", "final_label"),
    ("tuned_mlp", "Tuned MLP", "y_pred"),
    ("tuned_hybrid", "Tuned hybrid", "final_label"),
)
OUTCOMES = ("correct", "incorrect", REVIEW)


def check_same_cases(outputs: dict[str, pd.DataFrame]) -> None:
    """All systems must hold the identical set of row_ids with identical y_true."""
    ref_name, ref = next(iter(outputs.items()))
    ref_truth = ref.set_index("row_id")["y_true"].sort_index()
    for name, df in outputs.items():
        truth = df.set_index("row_id")["y_true"].sort_index()
        if not truth.index.is_unique or not truth.index.equals(ref_truth.index):
            raise AssertionError(f"{name} does not cover the same row_ids as {ref_name}")
        if not truth.equals(ref_truth):
            raise AssertionError(f"{name} disagrees with {ref_name} on y_true")


def results_table(outputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Numeric results, one row per system in SYSTEMS order (outputs keyed by file name)."""
    check_same_cases(outputs)
    table = metrics_table({name: (outputs[name]["y_true"], outputs[name][col]) for name, _, col in SYSTEMS})
    table.insert(1, "label", [label for _, label, _ in SYSTEMS])
    return table


def _fmt_rate(v, pct: bool = False) -> str:
    if v == UNDEFINED:
        return UNDEFINED
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def results_markdown(table: pd.DataFrame, title: str) -> str:
    """The course table (first six columns) plus the project additions (REQ-P7)."""
    header = ("| System | Decided / total | Coverage | Acc. decided | Recall* | Reviews "
              "| Unstable reviewed | Unstable missed | False alarms |")
    lines = [f"**{title}**", "", header, "|" + "---|" * 9]
    for _, r in table.iterrows():
        lines.append(f"| {r['label']} | {r['decided']}/{r['n']} | {_fmt_rate(r['coverage'], pct=True)} "
                     f"| {_fmt_rate(r['accuracy_decided'])} | {_fmt_rate(r['recall_star'])} | {r['reviews']} "
                     f"| {r['pos_reviewed']} | {r['pos_missed']} | {r['false_alarms']} |")
    n_pos = int(table["n_pos"].iloc[0])
    lines += ["", f"N = {int(table['n'].iloc[0])} cases, {n_pos} actually unstable. Recall* = unstable accepted "
              f"as unstable / {n_pos}; reviewed unstable cases stay in the denominator."]
    return "\n".join(lines) + "\n"


def outcomes(y_true, final_label) -> pd.Series:
    """Per case: correct / incorrect / review."""
    out = []
    for y, f in zip(np.asarray(y_true).astype(int), final_label, strict=True):
        d = as_decision(f)
        out.append(REVIEW if d is None else ("correct" if d == y else "incorrect"))
    return pd.Series(out)


def hybrid_transitions(base: pd.DataFrame, tuned: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Case-by-case baseline -> tuned hybrid comparison (REQ-T5).

    Returns the 3x3 outcome matrix (rows = baseline, columns = tuned) and named counts.
    """
    check_same_cases({"baseline_hybrid": base, "tuned_hybrid": tuned})
    b = base.sort_values("row_id").reset_index(drop=True)
    t = tuned.sort_values("row_id").reset_index(drop=True)
    ob, ot = outcomes(b["y_true"], b["final_label"]), outcomes(t["y_true"], t["final_label"])
    matrix = pd.crosstab(pd.Categorical(ob, OUTCOMES), pd.Categorical(ot, OUTCOMES), dropna=False)
    matrix.index.name, matrix.columns.name = "baseline", "tuned"
    reviewed_b, reviewed_t = ob == REVIEW, ot == REVIEW
    counts = {
        "review_to_accept": int((reviewed_b & ~reviewed_t).sum()),
        "review_to_accept_correct": int((reviewed_b & (ot == "correct")).sum()),
        "review_to_accept_incorrect": int((reviewed_b & (ot == "incorrect")).sum()),
        "accept_to_review": int((~reviewed_b & reviewed_t).sum()),
        "correct_to_incorrect": int(((ob == "correct") & (ot == "incorrect")).sum()),
        "incorrect_to_correct": int(((ob == "incorrect") & (ot == "correct")).sum()),
        "unchanged_outcome": int((ob == ot).sum()),
        "reason_changed": int((b["reason"] != t["reason"]).sum()),
    }
    assert int(matrix.to_numpy().sum()) == len(b)
    return matrix, counts


def delta_table(results: pd.DataFrame) -> pd.DataFrame:
    """Baseline hybrid -> tuned hybrid change in the headline numbers."""
    r = results.set_index("system")
    b, t = r.loc["baseline_hybrid"], r.loc["tuned_hybrid"]
    rows = []
    for key, label in (("decided", "Decided"), ("reviews", "Reviews"), ("correct", "Accepted correct"),
                       ("incorrect", "Accepted incorrect"), ("pos_accepted", "Unstable accepted"),
                       ("pos_reviewed", "Unstable reviewed"), ("pos_missed", "Unstable missed"),
                       ("false_alarms", "False alarms")):
        rows.append({"metric": label, "baseline_hybrid": int(b[key]), "tuned_hybrid": int(t[key]),
                     "change": int(t[key]) - int(b[key])})
    return pd.DataFrame(rows)


def no_rules_table(outputs: dict[str, pd.DataFrame], h: HybridConfig) -> pd.DataFrame:
    """Post-hoc: each hybrid next to the same MLP with the same review band but no rules.

    Separates the two things a hybrid adds to its MLP: the option to abstain, and the rules.
    """
    check_same_cases(outputs)
    rows = []
    for mlp, label in (("baseline_mlp", "Baseline"), ("tuned_mlp", "Tuned")):
        hyb = outputs[mlp.replace("_mlp", "_hybrid")]
        rows.append({"label": f"{label} hybrid", **system_metrics(hyb["y_true"], hyb["final_label"])})
        m = outputs[mlp]
        rows.append({"label": f"{label} MLP + review band, no rules",
                     **system_metrics(m["y_true"], review_band_labels(m["p_unstable"], h))})
    return pd.DataFrame(rows)
