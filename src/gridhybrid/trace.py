"""Deterministic worked-case selection and traces (REQ-R4, HYBRID_AND_EVALUATION.md §5).

Cases are selected from the *baseline* hybrid on test, then also shown under the
tuned hybrid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gridhybrid.expert.engine import ExpertSystem
from gridhybrid.metrics import as_decision

CLASS_NAMES = {0: "stable", 1: "unstable"}


@dataclass(frozen=True)
class CaseChoice:
    row_id: int
    category: str          # which rule of the selection procedure picked it
    note: str              # counts that explain the choice


def _correct(df: pd.DataFrame) -> pd.Series:
    return pd.Series([as_decision(f) == y for f, y in zip(df["final_label"], df["y_true"])], index=df.index)


def _has_rule(fired: pd.Series, rule_id: str) -> pd.Series:
    return fired.fillna("").map(lambda s: rule_id in s.split(";"))


def select_case_a(hyb: pd.DataFrame) -> CaseChoice:
    """Agreement: reason == agree and correct; prefer R1 fired; lowest row_id."""
    pool = hyb[(hyb["reason"] == "agree") & _correct(hyb)]
    if pool.empty:
        raise ValueError("no correct agreement case")
    r1 = pool[_has_rule(pool["fired_rules"], "R1")]
    chosen, cat = (r1, "agree, correct, R1 fired") if not r1.empty else (pool, "agree, correct (no R1 case)")
    return CaseChoice(int(chosen["row_id"].min()), cat,
                      f"{len(pool)} correct agreements, {len(r1)} with R1")


def select_case_b(hyb: pd.DataFrame, h) -> CaseChoice:
    """Disagreement with the largest |p - 0.5|; fallbacks as specified. Ties -> lowest row_id."""
    n_dis = int((hyb["reason"] == "disagree").sum())
    n_unsure = int((hyb["reason"] == "expert_uncertain_mlp_unsure").sum())
    if n_dis:
        pool = hyb[hyb["reason"] == "disagree"].assign(key=lambda d: -(d["p_unstable"] - 0.5).abs())
        cat = "disagree, MLP most confident"
    elif n_unsure:
        pool = hyb[hyb["reason"] == "expert_uncertain_mlp_unsure"].assign(key=lambda d: (d["p_unstable"] - 0.5).abs())
        cat = "no disagreements; expert uncertain, MLP closest to 0.5"
    else:
        unc = hyb[hyb["expert_pred"].astype(str) == "uncertain"]
        dist = np.minimum((unc["p_unstable"] - h.confident_low).abs(), (unc["p_unstable"] - h.confident_high).abs())
        pool = unc.assign(key=dist)
        cat = "no disagreements or unsure cases; expert uncertain, p nearest the 0.20/0.80 boundary"
    best = pool.sort_values(["key", "row_id"]).iloc[0]
    return CaseChoice(int(best["row_id"]), cat,
                      f"disagree: {n_dis}, expert-uncertain + MLP unsure: {n_unsure}")


def _hybrid_line(row: pd.Series) -> str:
    final = as_decision(row["final_label"])
    correct = "review (no decision)" if final is None else ("yes" if final == int(row["y_true"]) else "no")
    return f"{row['action']} ({row['reason']}) → final {row['final_label']}        correct: {correct}"


def format_case(title: str, choice: CaseChoice, table: pd.DataFrame, system: ExpertSystem,
                base_hyb: pd.DataFrame, tuned_hyb: pd.DataFrame) -> str:
    """The trace block of §5, plus the same row under the tuned hybrid."""
    b = base_hyb.set_index("row_id").loc[choice.row_id]
    t = tuned_hyb.set_index("row_id").loc[choice.row_id]
    lines = [f"### {title}", "", f"Selection: {choice.category} ({choice.note}).", "", "```",
             system.explain_row_id(table, choice.row_id),
             f"MLP (baseline): p={b['p_unstable']:.4f} → {int(b['mlp_pred'])}",
             f"hybrid (baseline): {_hybrid_line(b)}",
             f"MLP (tuned):    p={t['p_unstable']:.4f} → {int(t['mlp_pred'])}",
             f"hybrid (tuned):    {_hybrid_line(t)}",
             "```", ""]
    return "\n".join(lines)
