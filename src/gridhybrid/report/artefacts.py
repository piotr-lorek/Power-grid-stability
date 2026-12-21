"""Load every generated artefact the report reads."""

from __future__ import annotations

import json

import pandas as pd

from gridhybrid.config import Config


class Artefacts:
    def __init__(self, cfg: Config):
        out, proc = cfg.paths.outputs_dir, cfg.paths.processed_dir
        t = out / "tables"
        self.manifest = json.loads((out / "logs" / "data_manifest.json").read_text())
        self.split = pd.read_csv(t / "split_counts.csv")
        self.directions = pd.read_csv(t / "eda_direction_train.csv")
        self.heat_rate = pd.read_csv(t / "eda_heatmap_mean_rate_train.csv", index_col=0)
        self.heat_count = pd.read_csv(t / "eda_heatmap_mean_count_train.csv", index_col=0)
        self.thresholds = json.loads((proc / "fact_thresholds.json").read_text())
        self.support = pd.read_csv(t / "rule_support_train.csv")
        self.support_val = pd.read_csv(t / "rule_support_val.csv")
        self.rules_md = (t / "rules.md").read_text()
        self.rules = json.loads((out / "models" / "rules.json").read_text())
        self.base = json.loads((out / "models" / "baseline_mlp.json").read_text())
        self.tuned = json.loads((out / "models" / "tuned_mlp.json").read_text())
        self.trials = pd.read_csv(out / "logs" / "tuning_trials.csv")
        self.results = pd.read_csv(t / "results_test.csv").set_index("system")
        self.results_val = pd.read_csv(t / "results_val.csv").set_index("system")
        self.results_md = (t / "results_test.md").read_text()
        self.results_val_md = (t / "results_val.md").read_text()
        self.delta = pd.read_csv(t / "hybrid_delta_test.csv")
        self.trans = json.loads((t / "hybrid_transition_counts_test.json").read_text())
        self.trans_matrix = pd.read_csv(t / "hybrid_transitions_test.csv", index_col=0)
        self.worked = (t / "worked_cases.md").read_text()
        self.stab = pd.read_csv(t / "posthoc_stab_test.csv")
        self.norules = pd.read_csv(t / "posthoc_no_rules.csv")
        pred = out / "predictions"
        self.bh = pd.read_csv(pred / "test_baseline_hybrid.csv", dtype={"fired_rules": str})
        self.th = pd.read_csv(pred / "test_tuned_hybrid.csv", dtype={"fired_rules": str})
        self.loss_base = pd.read_csv(out / "logs" / "loss_baseline.csv")
        self.loss_tuned = pd.read_csv(out / "logs" / "loss_tuned.csv")

    def no_rules_row(self, split: str, system: str) -> pd.Series:
        """Post-hoc row: the same MLP with the same review band and no rules."""
        df = self.norules
        return df[(df["split"] == split) & (df["label"] == f"{system} MLP + review band, no rules")].iloc[0]

    def hybrid_row(self, split: str, system: str) -> pd.Series:
        """Post-hoc table row of the hybrid itself (``system`` is "Baseline" or "Tuned")."""
        df = self.norules
        return df[(df["split"] == split) & (df["label"] == f"{system} hybrid")].iloc[0]
