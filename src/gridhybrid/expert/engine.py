"""Generic forward-chaining engine with conflict resolution (REQ-E3...E5).

Per row: insert values into working memory -> derive facts -> match every rule
(no early stop) -> resolve conflicts -> record output, fired rules, conflict
status and every fact.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from gridhybrid.config import Config
from gridhybrid.constants import CLASS_NAMES, UNCERTAIN
from gridhybrid.data import feature_columns
from gridhybrid.expert.facts import Thresholds, facts_for_row
from gridhybrid.expert.rules import Rule


@dataclass(frozen=True)
class Inference:
    output: int | str              # 0, 1 or "uncertain"
    fired: tuple[tuple[str, int], ...]   # (rule_id, conclusion), sorted by id
    conflict: str                  # none / no_rule / both_classes


def resolve(fired: list[tuple[str, int]]) -> Inference:
    """Conflict resolution: one class supported -> it; no rule or both classes -> uncertain."""
    fired_sorted = tuple(sorted(fired))
    classes = {c for _, c in fired_sorted}
    if not classes:
        return Inference(UNCERTAIN, fired_sorted, "no_rule")
    if len(classes) == 1:
        return Inference(classes.pop(), fired_sorted, "none")
    return Inference(UNCERTAIN, fired_sorted, "both_classes")


class ExpertSystem:
    def __init__(self, thresholds: Thresholds, rules: list[Rule], cfg: Config):
        self.thresholds = thresholds
        self.rules = list(rules)
        self.cfg = cfg
        self.inputs = feature_columns(cfg)
        self.fact_names = [f.name for f in cfg.expert.facts]

    def working_memory(self, row: pd.Series) -> dict:
        """Observed values (15 inputs, original units) plus derived facts."""
        memory = {c: float(row[c]) for c in self.inputs}
        memory.update(facts_for_row(memory, self.thresholds, self.cfg.expert.facts))
        return memory

    def evaluate(self, memory: dict) -> Inference:
        fired = [(r.id, r.conclusion) for r in self.rules if r.fires(memory)]
        return resolve(fired)

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        """Expert output contract: row_id, y_true, y_pred, fired_rules, conflict, one column per fact."""
        records = []
        for _, row in table.iterrows():
            memory = self.working_memory(row)
            inf = self.evaluate(memory)
            records.append({"row_id": int(row["row_id"]), "y_true": int(row["y"]), "y_pred": inf.output,
                            "fired_rules": ";".join(rid for rid, _ in inf.fired), "conflict": inf.conflict,
                            **{f: memory[f] for f in self.fact_names}})
        out = pd.DataFrame.from_records(records)
        assert len(out) == len(table), "expert dropped rows"
        return out

    def explain(self, row: pd.Series) -> str:
        """Readable trace: values -> facts -> fired rules -> conclusion."""
        memory = self.working_memory(row)
        inf = self.evaluate(memory)
        units = {f.feature: f.unit for f in self.cfg.expert.facts}
        used = list(dict.fromkeys(f.feature for f in self.cfg.expert.facts))
        lines = [f"row_id: {int(row['row_id'])}        true label: {int(row['y'])} ({CLASS_NAMES[int(row['y'])]})"]
        lines.append("inputs (original units): " + " ".join(f"{c}={memory[c]:.3f}" for c in self.inputs))
        lines.append("thresholds: " + "; ".join(
            f"{c}: low<={self.thresholds[c]['q_low']:.4f}, high>={self.thresholds[c]['q_high']:.4f} {units[c]}"
            for c in used))
        lines.append("facts:  " + ", ".join(f"{f}={memory[f]}" for f in self.fact_names))
        fired = ", ".join(f"{rid} → {c}" for rid, c in inf.fired) or "none"
        lines.append(f"fired rules: {fired}        conflict: {inf.conflict}        expert: {inf.output}")
        return "\n".join(lines)

    def explain_row_id(self, table: pd.DataFrame, row_id: int) -> str:
        return self.explain(table.loc[table["row_id"] == row_id].iloc[0])
