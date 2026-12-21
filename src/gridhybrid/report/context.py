"""Values and tables derived from the artefacts, computed once and shared by the prose sections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from gridhybrid.config import Config
from gridhybrid.metrics import as_decision
from gridhybrid.report.artefacts import Artefacts
from gridhybrid.report.case_b import case_b_paragraph
from gridhybrid.report.fmt import f, pct


@dataclass
class Context:
    s: pd.DataFrame  # split counts, indexed by split
    d: pd.DataFrame  # direction table, indexed by feature
    r: pd.DataFrame  # test results, indexed by system
    sup: pd.DataFrame  # training rule support, indexed by rule
    th: dict[str, Any]  # fact thresholds
    sel: pd.Series  # selected tuning trial
    rb: dict[str, int]  # baseline hybrid reason counts
    rt: dict[str, int]  # tuned hybrid reason counts
    versions: dict[str, str]
    n: int  # test cases
    conf_wrong: int  # confident MLP errors accepted while the rules were silent (tuned hybrid)
    dis_total: int  # tuned hybrid disagreements
    dis_mlp_right: int  # ... in which the MLP was right
    tuned_incorrect: int
    case_b_text: str
    case_b_limitation: str
    fallback_txt: str
    trials_tbl: pd.DataFrame
    sup_tbl: pd.DataFrame
    dir_tbl: pd.DataFrame
    split_tbl: pd.DataFrame
    delta_tbl: pd.DataFrame
    norules_tbl: pd.DataFrame
    stab_wrong: str  # median |stab| of the tuned hybrid's wrong and correct accepts (post hoc)
    stab_right: str

    def hb(self, key: str) -> int:
        return int(self.r.loc["baseline_hybrid", key])

    def ht(self, key: str) -> int:
        return int(self.r.loc["tuned_hybrid", key])


def _reason_counts(df: pd.DataFrame) -> dict[str, int]:
    return df["reason"].value_counts().to_dict()


def _median_stab(a: Artefacts, system: str, outcome: str) -> str:
    row = a.stab[(a.stab["system"] == system) & (a.stab["outcome"] == outcome)].iloc[0]
    return f(row["median_abs_stab"], 4)


def _norules_table(a: Artefacts) -> pd.DataFrame:
    keep = ["split", "label", "decided", "reviews", "coverage", "accuracy_decided", "incorrect", "pos_reviewed",
            "pos_missed", "false_alarms"]
    t = a.norules[keep].copy()
    t["coverage"] = t["coverage"].map(lambda x: pct(x))
    t["accuracy_decided"] = t["accuracy_decided"].map(f)
    return t.rename(columns={"label": "system", "accuracy_decided": "acc. decided", "pos_reviewed": "unstable reviewed",
                             "pos_missed": "unstable missed", "false_alarms": "false alarms"})


def make_context(a: Artefacts, cfg: Config) -> Context:
    r = a.results
    dis = a.th[a.th["reason"] == "disagree"]
    conf = a.th[a.th["reason"] == "expert_uncertain_mlp_confident"]
    case_b_text, case_b_limitation = case_b_paragraph(a, cfg)

    fallback = a.support[a.support["decision"].str.contains("fallback")]
    fallback_txt = ""
    if not fallback.empty:
        fb = fallback.iloc[0]
        val_precision = f(a.support_val.set_index("rule").loc[fb["rule"], "precision"])
        ra = cfg.expert.rule_acceptance
        fallback_txt = (
            f" No stable-class (0) candidate reached precision {ra.min_precision:.2f}, so the documented fallback "
            f"accepted the best one above {ra.class0_fallback_min_precision:.2f}: {fb['rule']} "
            f"(precision {f(fb['precision'])}; {val_precision} on validation)."
        )

    trials_tbl = a.trials[["trial", "width", "lr", "batch_size", "train_loss_final", "val_loss_final",
                           "val_macro_f1", "val_accuracy", "selected"]].copy()
    for c in ("train_loss_final", "val_loss_final", "val_macro_f1", "val_accuracy"):
        trials_tbl[c] = trials_tbl[c].map(lambda x: f(x, 4))
    trials_tbl["selected"] = trials_tbl["selected"].map(lambda x: "✔" if x else "")

    sup_tbl = a.support[["rule", "if", "then", "support", "support_pct", "precision", "lift", "decision"]].copy()
    sup_tbl["support_pct"] = sup_tbl["support_pct"].map(lambda x: f"{x:.1f} %")
    for c in ("precision", "lift"):
        sup_tbl[c] = sup_tbl[c].map(f)

    dir_tbl = a.directions[["feature", "q_low", "q_high", "rate_low", "rate_mid", "rate_high", "direction"]].copy()
    for c in ("q_low", "q_high"):
        dir_tbl[c] = dir_tbl[c].map(lambda x: f(x, 3))
    for c in ("rate_low", "rate_mid", "rate_high"):
        dir_tbl[c] = dir_tbl[c].map(lambda x: pct(x))

    split_tbl = a.split.copy()
    split_tbl["pct_unstable"] = split_tbl["pct_unstable"].map(lambda x: f"{x:.1f} %")
    delta_tbl = a.delta.copy()
    delta_tbl["change"] = delta_tbl["change"].map(lambda x: f"{x:+d}")

    c = Context(
        s=a.split.set_index("split"),
        d=a.directions.set_index("feature"),
        r=r,
        sup=a.support.set_index("rule"),
        th=a.thresholds,
        sel=a.trials[a.trials["selected"]].iloc[0],
        rb=_reason_counts(a.bh),
        rt=_reason_counts(a.th),
        versions=a.manifest["library_versions"] if "library_versions" in a.manifest else a.base["library_versions"],
        n=int(r["n"].iloc[0]),
        conf_wrong=int(sum(as_decision(x) != y for x, y in zip(conf["final_label"], conf["y_true"], strict=True))),
        dis_total=len(dis),
        dis_mlp_right=int((dis["mlp_pred"] == dis["y_true"]).sum()),
        tuned_incorrect=int(r.loc["tuned_hybrid", "incorrect"]),
        case_b_text=case_b_text,
        case_b_limitation=case_b_limitation,
        fallback_txt=fallback_txt,
        trials_tbl=trials_tbl,
        sup_tbl=sup_tbl,
        dir_tbl=dir_tbl,
        split_tbl=split_tbl,
        delta_tbl=delta_tbl,
        norules_tbl=_norules_table(a),
        stab_wrong=_median_stab(a, "Tuned hybrid", "incorrect"),
        stab_right=_median_stab(a, "Tuned hybrid", "correct"),
    )
    return c
