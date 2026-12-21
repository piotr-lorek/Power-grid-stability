"""Production rules as data, training support table and acceptance (REQ-E2, M3).

Acceptance (computed on train only, then frozen):
keep a rule if precision >= min_precision and support >= min_support_frac of
train. If no class-0 rule passes, accept the best class-0 rule with
precision >= class0_fallback_min_precision (and enough support), and log it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from gridhybrid.config import Config, RuleSpec
from gridhybrid.constants import CLASS_NAMES, FROZEN_HINT


@dataclass(frozen=True)
class Rule:
    id: str
    conditions: tuple[str, ...]   # fact names, all ANDed
    conclusion: int               # 0 = stable, 1 = unstable
    description: str

    @classmethod
    def from_spec(cls, spec: RuleSpec) -> Rule:
        return cls(id=spec.id, conditions=tuple(spec.conditions), conclusion=spec.conclusion,
                   description=spec.description)

    def fires(self, facts: dict[str, bool]) -> bool:
        return all(facts[c] for c in self.conditions)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["conditions"] = list(self.conditions)
        return d


def candidate_rules(cfg: Config) -> list[Rule]:
    return [Rule.from_spec(s) for s in cfg.expert.candidate_rules]


def fired_mask(facts: pd.DataFrame, rule: Rule) -> pd.Series:
    return facts[list(rule.conditions)].all(axis=1)


def support_table(facts: pd.DataFrame, y: pd.Series, rules: list[Rule]) -> pd.DataFrame:
    """support, support %, precision and lift of each rule on the rows given."""
    y = pd.Series(y.to_numpy(), index=facts.index)
    rows = []
    for r in rules:
        m = fired_mask(facts, r)
        support = int(m.sum())
        precision = float((y[m] == r.conclusion).mean()) if support else float("nan")
        base = float((y == r.conclusion).mean())
        rows.append({"rule": r.id, "if": " AND ".join(r.conditions), "then": r.conclusion,
                     "support": support, "support_pct": 100.0 * support / len(y),
                     "precision": precision, "base_rate": base, "lift": precision / base})
    return pd.DataFrame(rows)


def select_rules(train_support: pd.DataFrame, rules: list[Rule], cfg: Config) -> tuple[list[Rule], pd.DataFrame]:
    """Apply the acceptance criteria. Returns accepted rules and the table with a decision column."""
    ra = cfg.expert.rule_acceptance
    table = train_support.copy()
    enough = table["support_pct"] >= 100.0 * ra.min_support_frac
    precise = table["precision"] >= ra.min_precision
    table["accepted"] = enough & precise
    table["decision"] = [
        "accepted" if a else ("rejected: support" if not e else "rejected: precision")
        for a, e in zip(table["accepted"], enough, strict=True)
    ]

    for cls in (0, 1):
        if (table["accepted"] & (table["then"] == cls)).sum() >= ra.min_rules_per_class:
            continue
        if cls == 1:
            raise RuntimeError("no class-1 rule passes the acceptance criteria")
        pool = table[(table["then"] == 0) & enough & (table["precision"] >= ra.class0_fallback_min_precision)]
        if pool.empty:
            raise RuntimeError("no class-0 rule reaches even the fallback precision")
        best = pool.sort_values(["precision", "support"], ascending=False).index[0]
        table.loc[best, "accepted"] = True
        table.loc[best, "decision"] = (f"accepted: class-0 fallback "
                                       f"(precision >= {ra.class0_fallback_min_precision:.2f})")

    if table["accepted"].sum() > ra.max_rules:
        raise RuntimeError(f"more than {ra.max_rules} rules accepted")
    accepted_ids = set(table.loc[table["accepted"], "rule"])
    return [r for r in rules if r.id in accepted_ids], table


def rules_to_markdown(rules: list[Rule], cfg: Config | None = None) -> str:
    """Generated rule list for the report (never retyped by hand)."""
    readings = {f.name: f.reading for f in cfg.expert.facts} if cfg else {}
    lines = ["| ID | IF | THEN | Rationale |", "|---|---|---|---|"]
    for r in rules:
        cond = " ∧ ".join(f"`{c}`" for c in r.conditions)
        then = f"{r.conclusion} ({CLASS_NAMES[r.conclusion]})"
        why = r.description
        if readings:
            why += " — " + "; ".join(readings[c] for c in r.conditions)
        lines.append(f"| {r.id} | {cond} | {then} | {why} |")
    return "\n".join(lines) + "\n"


def save_rules(rules: list[Rule], path: str | Path) -> None:
    """Write once; an existing file must hold the identical rule base (frozen after M3)."""
    path = Path(path)
    payload = [r.to_dict() for r in rules]
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise RuntimeError(f"{path} is frozen and differs from the newly selected rules. {FROZEN_HINT}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_rules(path: str | Path) -> list[Rule]:
    return [Rule(id=d["id"], conditions=tuple(d["conditions"]), conclusion=int(d["conclusion"]),
                 description=d["description"])
            for d in json.loads(Path(path).read_text(encoding="utf-8"))]
