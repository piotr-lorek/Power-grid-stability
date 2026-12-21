"""Course hybrid decision policy (fixed, never tuned).

| Expert         | MLP                        | Action | final_label | reason                          |
|----------------|----------------------------|--------|-------------|---------------------------------|
| 0 or 1         | same class                 | accept | that class  | agree                           |
| 0 or 1         | different class            | review | review      | disagree                        |
| uncertain      | p >= 0.80 or p <= 0.20     | accept | mlp_pred    | expert_uncertain_mlp_confident  |
| uncertain      | 0.20 < p < 0.80            | review | review      | expert_uncertain_mlp_unsure     |

mlp_pred = 1 if p >= 0.50. Raw floats are compared; p is never rounded.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from gridhybrid.config import HybridConfig
from gridhybrid.constants import REVIEW, UNCERTAIN


def parse_expert(value) -> int | str:
    """Normalise an expert output (0 / 1 / 'uncertain', possibly read back as text)."""
    if isinstance(value, str):
        value = value.strip()
        if value == UNCERTAIN:
            return UNCERTAIN
        if value in {"0", "1"}:
            return int(value)
    elif value in (0, 1) and not isinstance(value, bool):
        return int(value)
    raise ValueError(f"invalid expert output {value!r}")


def mlp_class(p: float, h: HybridConfig) -> int:
    return 1 if p >= h.mlp_class_threshold else 0


def decide(expert_pred, p: float, h: HybridConfig) -> tuple[str, int | str, str]:
    """Pure policy: returns (action, final_label, reason)."""
    expert = parse_expert(expert_pred)
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be a probability, got {p}")
    mlp = mlp_class(p, h)
    if expert != UNCERTAIN:
        if expert == mlp:
            return "accept", expert, "agree"
        return "review", REVIEW, "disagree"
    if p >= h.confident_high or p <= h.confident_low:
        return "accept", mlp, "expert_uncertain_mlp_confident"
    return "review", REVIEW, "expert_uncertain_mlp_unsure"


def review_band_labels(p_unstable, h: HybridConfig) -> list[int | str]:
    """Post-hoc variant without rules: the same policy with an expert that is always silent."""
    return [decide(UNCERTAIN, p, h)[1] for p in p_unstable]


def policy_markdown(h: HybridConfig) -> str:
    """The decision table as markdown, with the thresholds read from the config."""
    hi, lo = f"{h.confident_high:.2f}", f"{h.confident_low:.2f}"
    return "\n".join([
        "| Rules say | MLP says | Action | Final label | Why |",
        "|---|---|---|---|---|",
        "| stable or unstable | the same class | **accept** | that class | both agree |",
        "| stable or unstable | the other class | **review** | none | they disagree |",
        f"| nothing (no rule fires) | p ≥ {hi} or p ≤ {lo} | **accept** | MLP class | MLP is confident |",
        f"| nothing (no rule fires) | {lo} < p < {hi} | **review** | none | MLP is unsure |",
    ]) + "\n"


def apply_hybrid(expert: pd.DataFrame, mlp: pd.DataFrame, h: HybridConfig) -> pd.DataFrame:
    """Row-wise policy on frozen expert and MLP prediction frames of one split.

    Output contract: row_id, y_true, p_unstable, mlp_pred, expert_pred, fired_rules,
    action, final_label, reason.
    """
    if set(expert["row_id"]) != set(mlp["row_id"]) or len(expert) != len(mlp):
        raise ValueError("expert and MLP predictions cover different rows")
    merged = expert[["row_id", "y_true", "y_pred", "fired_rules"]].rename(columns={"y_pred": "expert_pred"}).merge(
        mlp[["row_id", "y_true", "p_unstable"]], on="row_id", suffixes=("", "_mlp"), validate="one_to_one")
    if not (merged["y_true"] == merged["y_true_mlp"]).all():
        raise ValueError("expert and MLP files disagree on y_true")
    merged["expert_pred"] = merged["expert_pred"].map(parse_expert)
    merged["fired_rules"] = merged["fired_rules"].fillna("")
    merged["mlp_pred"] = [mlp_class(p, h) for p in merged["p_unstable"]]
    decisions = [decide(e, p, h) for e, p in zip(merged["expert_pred"], merged["p_unstable"], strict=True)]
    merged["action"], merged["final_label"], merged["reason"] = zip(*decisions, strict=True)
    out = merged[["row_id", "y_true", "p_unstable", "mlp_pred", "expert_pred", "fired_rules",
                  "action", "final_label", "reason"]].sort_values("row_id").reset_index(drop=True)
    assert len(out) == len(expert), "hybrid dropped rows"
    return out


def read_predictions(pred_dir: str | Path, split: str, system: str) -> pd.DataFrame:
    return pd.read_csv(Path(pred_dir) / f"{split}_{system}.csv", dtype={"fired_rules": str})
