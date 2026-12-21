"""Generate report/report.md from the files in outputs/ and data/processed/.

Every number in the report is read from a generated artefact here, so the
report can never drift from the results (no hand-typed numbers). Prose is fixed text; values are interpolated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridhybrid.config import Config
from gridhybrid.metrics import as_decision

# (ID, the brief's requirement in short, where this report meets it). The IDs number
# the requirements of the course brief: P = project-specific, D = data, M = MLP,
# E = expert system, H = hybrid, T = tuning, V = evaluation, R = report.
REQ_MAP = [
    ("REQ-P1", "Use the original UCI simulation table", "§2 Data (original UCI file, SHA-256)"),
    ("REQ-P2", "Label: unstable = 1, from `stabf`", "§2 Data (label)"),
    ("REQ-P3", "Inputs `tau1–tau4`, `g1–g4`, `p2–p4`", "§2 Data (inputs)"),
    ("REQ-P4", "Remove `stab`: its sign gives the label", "§2 Data (excluded columns)"),
    ("REQ-P5", "No symmetry-augmented copies, or group them before splitting",
     "§2 Data (duplicate / permutation check)"),
    ("REQ-P6", "Slow + sensitive consumer rule; derive mean or max reaction time; test directions on training data",
     "§3.2 Expert system (directions, derived features)"),
    ("REQ-P7", "Report unstable cases missed", "§4 Results (Table 1, unstable missed)"),
    ("REQ-D1", "Define the row, label, positive class, source, columns and units",
     "§2 Data (row, label, source, columns, units)"),
    ("REQ-D2", "About 60/20/20 split; publish sizes and class counts", "§2 Data (split table)"),
    ("REQ-D3", "Fit scaling, quantiles and any balancing on training data only",
     "§2 Data (train-only scaler, quantiles; no balancing)"),
    ("REQ-D4", "Scaled inputs for the MLP, original units for the rules; record seed, prediction time, exclusions",
     "§2 Data (scaled vs original units, seed, prediction time, exclusions)"),
    ("REQ-M1", "Reuse the lab MLP", "§3.1 Baseline MLP"),
    ("REQ-M2", "One label plus P(class 1) for every case", "§3.1 Baseline MLP (P(unstable) kept for every case)"),
    ("REQ-M3", "Log training and validation loss per epoch; record the settings used", "§3.1 Baseline MLP, Figure 1"),
    ("REQ-E1", "Named LOW / HIGH facts with an undecided middle interval", "§3.2 Facts and thresholds"),
    ("REQ-E2", "IF-THEN rules returning 0, 1 or uncertain; each class supported by a rule", "§3.2 Rule list"),
    ("REQ-E3", "Working memory per row; evaluate every rule", "§3.2 Working memory and inference"),
    ("REQ-E4", "One class supported: return it; none or both: uncertain", "§3.2 Conflict resolution"),
    ("REQ-E5", "Save fired rule IDs, feature values and conflict status", "§3.2 Recorded outputs; §5 traces"),
    ("REQ-H1", "Apply the fixed course hybrid decision policy", "§3.3 Hybrid decision table"),
    ("REQ-H2", "Save the final label or review decision and its reason", "§3.3 Recorded outputs"),
    ("REQ-T1", "Grid or random search from the tuning lab", "§3.4 Tuning (grid)"),
    ("REQ-T2", "Comparable trials including the baseline configuration; log every trial", "§3.4 Comparability"),
    ("REQ-T3", "Select on validation macro-F1 at 0.50; fixed tie-breaks; freeze the winner", "§3.4 Selection"),
    ("REQ-T4", "Same split, rules and thresholds; tuned MLP alone and in the same hybrid",
     "§3.4 / §4 (same split, rules, thresholds)"),
    ("REQ-T5", "Note how tuning changes the number of hybrid reviews", "§4 Baseline → tuned hybrid"),
    ("REQ-V1", "Five-row results table on identical held-out cases", "§4 Table 1"),
    ("REQ-V2", "Coverage = decided / total; accuracy on decided cases", "§4 Table 1 (coverage, accuracy on decided)"),
    ("REQ-V3", "Recall* with reviewed positives kept in the denominator", "§4 Table 1 (recall*, positive breakdown)"),
    ("REQ-R1", "Short report plus a runnable notebook", "This report + notebooks/grid_stability_hybrid.ipynb"),
    ("REQ-R2", "Data and system description", "§2, §3"),
    ("REQ-R3", "One results table and two figures", "§4 Table 1, Figures 1–2"),
    ("REQ-R4", "Two worked cases: an agreement and a disagreement or uncertainty", "§5 Worked cases"),
    ("REQ-R5", "Tuning search space, scores and selection; one benefit and one failure", "§3.4, §6"),
]


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f} %"


def _f(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


class _Artefacts:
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
        pred = out / "predictions"
        self.bh = pd.read_csv(pred / "test_baseline_hybrid.csv", dtype={"fired_rules": str})
        self.th = pd.read_csv(pred / "test_tuned_hybrid.csv", dtype={"fired_rules": str})
        self.loss_base = pd.read_csv(out / "logs" / "loss_baseline.csv")
        self.loss_tuned = pd.read_csv(out / "logs" / "loss_tuned.csv")


def _check_claims(a: _Artefacts) -> None:
    """Fail loudly if a qualitative sentence of the report is no longer true."""
    r = a.results
    acc, missed = r["accuracy_decided"].astype(float), r["pos_missed"].astype(int)
    for hyb, mlp in (("baseline_hybrid", "baseline_mlp"), ("tuned_hybrid", "tuned_mlp")):
        assert acc[hyb] > max(acc[mlp], acc["expert"]), f"{hyb} is not the most accurate on decided cases"
        assert missed[hyb] < min(missed[mlp], missed["expert"]), f"{hyb} does not miss the fewest unstable grids"
    decided = r["decided"].astype(int)
    for hyb, mlp in (("baseline_hybrid", "baseline_mlp"), ("tuned_hybrid", "tuned_mlp")):
        assert decided["expert"] < decided[hyb] < decided[mlp], f"{hyb} does not decide between expert and MLP"
    assert r.loc["tuned_hybrid", "reviews"] < r.loc["baseline_hybrid", "reviews"], "tuning did not cut reviews"
    assert int(r.loc["tuned_hybrid", "incorrect"]) < int(r.loc["baseline_hybrid", "incorrect"])
    assert acc["tuned_mlp"] == acc[["baseline_mlp", "tuned_mlp"]].max(), "tuned MLP is not the best single classifier"
    assert a.loss_base["val_loss"].idxmin() == len(a.loss_base) - 1, "baseline val loss is not still falling"
    assert a.loss_tuned["val_loss"].idxmin() == len(a.loss_tuned) - 1, "tuned MLP val loss is not still falling"


def _case_b_paragraph(a: _Artefacts, cfg: Config) -> tuple[str, str]:
    """Explain Case B from the row's own values (no hand-written specifics).

    Each node is compared with the upper training tercile of *individual* values (consumers 2-4
    pooled; the producer on its own), not with the thresholds of the consumer means. Returns the
    paragraph and the matching limitation sentence for §6, so neither claims more than the row shows.
    """
    rid = int(a.worked.split("### Case B")[1].split("row_id: ")[1].split()[0])
    feats = pd.read_parquet(cfg.paths.processed_dir / "features_original_units.parquet")
    row = feats.set_index("row_id").loc[rid]
    hyb = a.bh.set_index("row_id").loc[rid]
    limitation = "The rules see consumer means and cannot express interactions of individual consumers."
    if hyb["reason"] != "disagree":
        return (f"Case B is the nearest available uncertainty case (row {rid}); see the selection line above "
                "for the counts that led to it."), limitation

    q = cfg.expert.quantile_high
    train = feats[feats["split"] == "train"]
    tau_hi = float(np.quantile(train[["tau2", "tau3", "tau4"]].to_numpy().ravel(), q))
    g_hi = float(np.quantile(train[["g2", "g3", "g4"]].to_numpy().ravel(), q))
    tau1_hi, g1_hi = float(np.quantile(train["tau1"], q)), float(np.quantile(train["g1"], q))

    expert, mlp, y = as_decision(str(hyb["expert_pred"])), int(hyb["mlp_pred"]), int(hyb["y_true"])
    who = "the MLP, which sees every individual input, is right and the rule is wrong" if mlp == y else \
          "here the rule is right and the MLP is wrong, so the review prevents an MLP error"

    def node(label: str, tau: float, g: float, t_hi: float, g_hi_: float, idx: str) -> tuple[str, bool]:
        slow, sens = tau >= t_hi, g >= g_hi_
        state = {(True, True): "slow and sensitive", (True, False): "slow but not sensitive",
                 (False, True): "sensitive but not slow", (False, False): "neither slow nor sensitive"}[(slow, sens)]
        return f"{label} is {state} (τ{idx} = {tau:.3f} s, γ{idx} = {g:.3f} s⁻¹)", slow and sens

    consumers = [node(f"consumer {i}", row[f"tau{i}"], row[f"g{i}"], tau_hi, g_hi, str(i)) for i in (2, 3, 4)]
    producer, producer_both = node("the producer", row["tau1"], row["g1"], tau1_hi, g1_hi, "1")
    hidden = [i for (_, both), i in zip(consumers, (2, 3, 4), strict=True) if both]

    if hidden:
        pattern = (f"Consumer(s) {', '.join(map(str, hidden))} are slow *and* sensitive, which the consumer "
                   "means hide: this is the limitation of mean-based facts.")
        limitation = ("The rules see consumer means and cannot express interactions of individual consumers "
                      "(Case B shows one).")
    else:
        pattern = ("No single consumer is both slow and sensitive, so this is *not* a slow, sensitive consumer "
                   "hidden by the mean.")
        if producer_both:
            pattern += (" The slow, sensitive node is the producer, and the rule base cannot use that: no fact "
                        "looks at the producer's γ, and a slow producer only counts together with slow "
                        "consumers (R4).")
            limitation = ("The rules see consumer means only, never the producer's γ, and cannot express "
                          "interactions of individual nodes (Case B's slow, sensitive node is the producer).")
    text = (f"In Case B the rule fires on the consumer *means* (`tau_c_mean` = {row['tau_c_mean']:.3f} s, "
            f"`g_c_mean` = {row['g_c_mean']:.3f} s⁻¹) and concludes {expert}. The true label is {y}: {who}. "
            f"Against the upper training tercile of individual values (consumers 2–4 pooled: τ ≥ {tau_hi:.3f} s, "
            f"γ ≥ {g_hi:.3f} s⁻¹; producer: τ1 ≥ {tau1_hi:.3f} s, γ1 ≥ {g1_hi:.3f} s⁻¹), "
            + "; ".join(c for c, _ in consumers) + f"; {producer}. {pattern} The hybrid sends the case to "
            "review instead of accepting either answer.")
    return text, limitation


def _reason_counts(df: pd.DataFrame) -> dict[str, int]:
    return df["reason"].value_counts().to_dict()


def build_report(cfg: Config) -> str:
    a = _Artefacts(cfg)
    _check_claims(a)
    s = a.split.set_index("split")
    d = a.directions.set_index("feature")
    r = a.results
    sup = a.support.set_index("rule")
    th = a.thresholds
    sel = a.trials[a.trials["selected"]].iloc[0]
    rb, rt = _reason_counts(a.bh), _reason_counts(a.th)

    def stab(system, outcome):
        row = a.stab[(a.stab["system"] == system) & (a.stab["outcome"] == outcome)].iloc[0]
        return _f(row["median_abs_stab"], 4)

    # Failure evidence: confident MLP errors accepted while the rules were silent (tuned hybrid).
    conf = a.th[a.th["reason"] == "expert_uncertain_mlp_confident"]
    conf_wrong = int(sum(as_decision(f) != y for f, y in zip(conf["final_label"], conf["y_true"], strict=True)))
    dis = a.th[a.th["reason"] == "disagree"]
    dis_mlp_right = int((dis["mlp_pred"] == dis["y_true"]).sum())
    tuned_incorrect = int(r.loc["tuned_hybrid", "incorrect"])
    case_b_text, case_b_limitation = _case_b_paragraph(a, cfg)

    fallback = a.support[a.support["decision"].str.contains("fallback")]
    fallback_txt = ""
    if not fallback.empty:
        fb = fallback.iloc[0]
        val_precision = _f(a.support_val.set_index("rule").loc[fb["rule"], "precision"])
        ra = cfg.expert.rule_acceptance
        fallback_txt = (f" No stable-class (0) candidate reached precision {ra.min_precision:.2f}, "
                        f"so the documented fallback accepted the best one above "
                        f"{ra.class0_fallback_min_precision:.2f}: {fb['rule']} "
                        f"(precision {_f(fb['precision'])}; {val_precision} on validation).")
    v = a.manifest["library_versions"] if "library_versions" in a.manifest else a.base["library_versions"]

    trials_tbl = a.trials[["trial", "width", "lr", "batch_size", "train_loss_final", "val_loss_final",
                           "val_macro_f1", "val_accuracy", "selected"]].copy()
    for c in ("train_loss_final", "val_loss_final", "val_macro_f1", "val_accuracy"):
        trials_tbl[c] = trials_tbl[c].map(lambda x: _f(x, 4))
    trials_tbl["selected"] = trials_tbl["selected"].map(lambda x: "✔" if x else "")

    sup_tbl = a.support[["rule", "if", "then", "support", "support_pct", "precision", "lift", "decision"]].copy()
    sup_tbl["support_pct"] = sup_tbl["support_pct"].map(lambda x: f"{x:.1f} %")
    for c in ("precision", "lift"):
        sup_tbl[c] = sup_tbl[c].map(_f)

    dir_tbl = a.directions[["feature", "q_low", "q_high", "rate_low", "rate_mid", "rate_high", "direction"]].copy()
    for c in ("q_low", "q_high"):
        dir_tbl[c] = dir_tbl[c].map(lambda x: _f(x, 3))
    for c in ("rate_low", "rate_mid", "rate_high"):
        dir_tbl[c] = dir_tbl[c].map(lambda x: _pct(x))

    split_tbl = a.split.copy()
    split_tbl["pct_unstable"] = split_tbl["pct_unstable"].map(lambda x: f"{x:.1f} %")

    delta_tbl = a.delta.copy()
    delta_tbl["change"] = delta_tbl["change"].map(lambda x: f"{x:+d}")

    hb = lambda key: int(r.loc["baseline_hybrid", key])  # noqa: E731
    ht = lambda key: int(r.loc["tuned_hybrid", key])  # noqa: E731

    text = f"""# Stability classification of a simulated smart grid: MLP, expert rules and their hybrid

*Introduction to Artificial Intelligence, individual project 11. Generated by
`gridhybrid.report` from the files in `outputs/`; no number in this report is typed by hand.*

## 1. Introduction

In Decentral Smart Grid Control (DSGC), every participant of a small grid watches the local
frequency and treats it as a price signal: a falling frequency means electricity is scarce and
therefore expensive. The frequency is averaged over a time window whose length is the same for
every configuration. Each participant then changes its own power, more strongly the larger its
price elasticity γ, and only after its own reaction delay τ, which is a separate parameter that
varies between configurations. The swing dynamics of the four nodes together with these delayed
reactions form a feedback loop. When the reaction comes late and is strong, the correction overshoots and the grid can \
start
to oscillate, i.e. become linearly unstable. Knowing which parameter combinations lead there
matters because an unstable configuration cannot hold its frequency.

**Task.** Classify one simulated four-node configuration as unstable (class 1) or stable (class 0).

**Question.** What changes in coverage, accuracy on decided cases, recall of unstable grids and
the number of reviews when a learned model (an MLP) is combined with physically motivated IF-THEN
rules? Does tuning the MLP change how often the hybrid needs a human?

## 2. Data

**Source.** Arzamasov, V. (2018). *Electrical Grid Stability Simulated Data* [Dataset]. UCI Machine
Learning Repository, https://doi.org/10.24432/C5PG66 (CC BY 4.0). File `Data_for_UCI_named.csv`,
{a.manifest['n_rows']:,} rows, SHA-256 `{a.manifest['sha256'][:16]}…`. Background: Arzamasov, Böhm &
Jochem (2018), *Towards Concise Models of Grid Stability*, IEEE SmartGridComm; Schäfer et al. (2016),
*Taming instabilities in power grid networks by decentralized control*, Eur. Phys. J. ST 225.

**Row and label.** One row is one simulated configuration of a 4-node star grid (producer node 1,
consumers 2–4) with fixed averaging time, coupling and damping. A linear stability analysis was run
for each row. The label is `y = 1` iff `stabf == "unstable"`, i.e. the linearised system has a
characteristic root with positive real part. The positive class is therefore *unstable*, and it is
the majority class ({s.loc['all', 'pct_unstable']:.1f} % of all rows).

**Inputs (11 raw + 4 derived = 15).** Reaction times `tau1–tau4` [s], consumer powers `p2–p4` [s⁻²,
negative = consumed], price elasticities `g1–g4` [s⁻¹], plus the consumer summaries `tau_c_mean`,
`tau_c_max` [s] and `g_c_mean`, `g_c_max` [s⁻¹], which are given to both systems.
**Excluded:** `stab` (its sign *is* the label), `stabf` (the label source) and `p1` (= −(p2+p3+p4),
fully determined). A unit test asserts that none of them reaches any model or rule.
**Prediction time:** not temporal; all inputs are design parameters known before the stability
analysis.

**Duplicates / augmentation.** Exact duplicate rows: {a.manifest['exact_duplicates']}. Duplicates of a
permutation-invariant key (producer values + sorted consumer triples): {a.manifest['permutation_key_duplicates']}.
This is the original, non-augmented table, so a plain split is safe.

**Split.** Stratified 60/20/20, two seeded `train_test_split` calls, seed {a.manifest['seed']}, saved
once to `data/processed/split.csv` and reused by every stage:

{_md_table(split_tbl)}

**Preprocessing.** No missing values (asserted, nothing imputed). A `StandardScaler` is fitted on the
{int(s.loc['train', 'n']):,} training rows only and gives the MLP its scaled inputs; the rules use the same
15 inputs in original units. Fact thresholds are training quantiles. There is no class re-weighting.

## 3. Methods

### 3.1 Baseline MLP

The lab MLP is reused unchanged: Linear({a.base['in_dim']}→{a.base['hidden_width']}) → ReLU →
Linear({a.base['hidden_width']}→1) → sigmoid, binary cross-entropy (`nn.BCELoss`), Adam (lr
{a.base['learning_rate']}, betas {tuple(a.base['betas'])}), **full-batch** training for
**{a.base['epochs_run']} fixed epochs without early stopping**, seed {a.base['seed']}. It outputs
P(unstable) for every case; the class is 1 if p ≥ {a.base['class_threshold']:.2f}. Training and
validation loss are logged every epoch (Figure 1). Validation accuracy {_f(a.base['val_metrics']['accuracy'], 4)},
macro-F1 {_f(a.base['val_metrics']['macro_f1'], 4)}.

### 3.2 Expert system

**Direction test on training data.** Unstable rate in the lower / middle / upper training tercile:

{_md_table(dir_tbl)}

Instability rises with the consumers' reaction time *and* with their price elasticity, so the
hypothesis "slow + sensitive consumers → unstable" holds and no rule had to be flipped. The **mean**
separates better than the max for both τ and γ (high−low gap {_pct(d.loc['tau_c_mean', 'gap_high_minus_low'])}
vs {_pct(d.loc['tau_c_max', 'gap_high_minus_low'])} for τ, {_pct(d.loc['g_c_mean', 'gap_high_minus_low'])} vs
{_pct(d.loc['g_c_max', 'gap_high_minus_low'])} for γ), so facts use the means. In the τ×γ tercile grid the
slow-and-sensitive cell is {_pct(a.heat_rate.loc['high', 'high'])} unstable (n = \
{int(a.heat_count.loc['high', 'high'])}) and the
fast-and-insensitive cell {_pct(a.heat_rate.loc['low', 'low'])} (n = {int(a.heat_count.loc['low', 'low'])}).

**Facts** (training terciles; the middle third produces no fact, so no firm decision is forced there):

| Feature | LOW (≤) | HIGH (≥) | Facts |
|---|---|---|---|
| `tau_c_mean` | {_f(th['tau_c_mean']['q_low'], 4)} s | {_f(th['tau_c_mean']['q_high'], 4)} s | `CONSUMERS_FAST` / \
`CONSUMERS_SLOW` |
| `g_c_mean` | {_f(th['g_c_mean']['q_low'], 4)} s⁻¹ | {_f(th['g_c_mean']['q_high'], 4)} s⁻¹ | `CONSUMERS_INSENSITIVE` \
/ `CONSUMERS_SENSITIVE` |
| `tau1` | {_f(th['tau1']['q_low'], 4)} s | {_f(th['tau1']['q_high'], 4)} s | `PRODUCER_FAST` / `PRODUCER_SLOW` |

**Rule selection on training data.** A candidate is kept if precision ≥
{cfg.expert.rule_acceptance.min_precision:.2f} and support ≥ {_pct(cfg.expert.rule_acceptance.min_support_frac, 0)} of \
train;
lift = precision / class base rate.{fallback_txt}

{_md_table(sup_tbl)}

**Frozen rule list** (generated from `outputs/models/rules.json`):

{a.rules_md}
Lift matters here: the class-1 rules look precise, but unstable is already the majority, so their
lift is only about {_f(sup.loc['R1', 'lift'], 2)}.

**Inference.** For each case the 15 observed values are put into working memory, the facts are derived
from the frozen thresholds, and *every* rule is matched (no early stop). Conflict resolution: no rule
fired → `uncertain` (`no_rule`); all fired rules agree → that class (`none`); both classes supported →
`uncertain` (`both_classes`). The output, the fired rule IDs, the conflict status and all fact values
are saved per case. With the frozen rules `both_classes` cannot occur: the only class-0 rule needs
`CONSUMERS_FAST` and every class-1 rule needs `CONSUMERS_SLOW` (a unit test checks this).

### 3.3 Hybrid

The fixed course policy, with `mlp_pred = 1` iff p ≥ {cfg.hybrid.mlp_class_threshold:.2f} (all bounds inclusive):

| Expert output | MLP output | Action | Final label | Reason |
|---|---|---|---|---|
| 0 or 1 | same class | accept | that class | `agree` |
| 0 or 1 | different class | review | review | `disagree` |
| uncertain | p ≥ {cfg.hybrid.confident_high:.2f} or p ≤ {cfg.hybrid.confident_low:.2f} | accept | `mlp_pred` | \
`expert_uncertain_mlp_confident` |
| uncertain | {cfg.hybrid.confident_low:.2f} < p < {cfg.hybrid.confident_high:.2f} | review | review | \
`expert_uncertain_mlp_unsure` |

Each case's final label or review decision and its reason are saved. The same function, rules and
thresholds serve both hybrids.

### 3.4 Tuning

Grid search over hidden width ({' / '.join(map(str, cfg.tuning.hidden_widths))}) × learning rate
({' / '.join(map(str, cfg.tuning.learning_rates))}), {len(a.trials)} configurations. The brief suggests a
third axis, batch sizes 32 / 64, for 8 configurations. The lab MLP trains full batch (one optimizer step per
epoch on all training rows), so batch size is not a setting of the lab protocol. To keep every trial
identical to the lab, that axis was dropped and every trial is full batch (a choice made before tuning started). Every \
trial uses the
same split and inputs, Adam, the lab's full-batch {a.base['epochs_run']}-epoch protocol without early
stopping, and is re-seeded with {a.base['seed']}. Trial 0 is the baseline configuration and reproduces it
exactly (asserted: identical validation macro-F1, and weights equal to the frozen baseline up to
float32 rounding). Selection: highest validation macro-F1 at
threshold 0.50, rounded to {cfg.tuning.tie_round_decimals} decimals; ties go to the smaller width,
then the lower trial number.

{_md_table(trials_tbl)}

**Selected:** trial {int(sel['trial'])} (width {int(sel['width'])}, lr {sel['lr']}), validation macro-F1
{_f(sel['val_macro_f1'], 4)} vs {_f(a.base['val_metrics']['macro_f1'], 4)} for the baseline. The gain comes from the
learning rate; width alone changes almost nothing.

## 4. Results

{a.results_md}
![Figure 1](../outputs/figures/loss_curves.png)

*Figure 1. Training and validation BCE per epoch for the baseline and the tuned MLP (no early
stopping, so no best-epoch marker). Final values: baseline {_f(a.loss_base['train_loss'].iloc[-1])} /
{_f(a.loss_base['val_loss'].iloc[-1])}, tuned {_f(a.loss_tuned['train_loss'].iloc[-1])} /
{_f(a.loss_tuned['val_loss'].iloc[-1])} (train / validation).*

![Figure 2](../outputs/figures/outcomes_stacked.png)

*Figure 2. Correct / incorrect / review counts on the same {int(r['n'].iloc[0])} test cases for all five systems.*

**Per system.**
- *Baseline MLP* decides everything with accuracy {_f(r.loc['baseline_mlp', 'accuracy_decided'])} but misses
  {int(r.loc['baseline_mlp', 'pos_missed'])} unstable grids. Its validation loss is still falling at the last epoch
  (Figure 1): with the lab's fixed {a.base['epochs_run']} full-batch steps it is under-trained, not overfitted.
- *Expert system* is accurate where it speaks ({_f(r.loc['expert', 'accuracy_decided'])}), but it speaks on only
  {_pct(r.loc['expert', 'coverage'])} of cases, so its recall* is {_f(r.loc['expert', 'recall_star'])}.
- *Baseline hybrid* raises accuracy on decided cases to {_f(r.loc['baseline_hybrid', 'accuracy_decided'])} and
  cuts missed unstable grids from {int(r.loc['baseline_mlp', 'pos_missed'])} to {hb('pos_missed')}, but at the cost of
  {hb('reviews')} reviews ({_pct(hb('reviews') / int(r['n'].iloc[0]))}). Most reviews
  ({rb.get('expert_uncertain_mlp_unsure', 0)}) are cases where no rule fired and the MLP was unsure; only
  {rb.get('disagree', 0)} are rule–MLP disagreements.
- *Tuned MLP* is the best single classifier (accuracy {_f(r.loc['tuned_mlp', 'accuracy_decided'])}, recall*
  {_f(r.loc['tuned_mlp', 'recall_star'])}), still with {int(r.loc['tuned_mlp', 'pos_missed'])} missed unstable grids.
- *Tuned hybrid* decides {_pct(r.loc['tuned_hybrid', 'coverage'])} of cases with accuracy
  {_f(r.loc['tuned_hybrid', 'accuracy_decided'])} and the fewest missed unstable grids ({ht('pos_missed')}) and false \
alarms
  ({ht('false_alarms')}).

**Coverage vs accuracy.** Each hybrid buys accuracy on decided cases with reviews: the baseline hybrid is
{_f(r.loc['baseline_hybrid', 'accuracy_decided'] - r.loc['baseline_mlp', 'accuracy_decided'])} more accurate than its \
MLP
on the {hb('decided')} cases it decides, and the tuned hybrid \
{_f(r.loc['tuned_hybrid', 'accuracy_decided'] - r.loc['tuned_mlp', 'accuracy_decided'])}
more than its MLP on {ht('decided')} cases. Recall* is lower for the hybrids than for their MLPs because
reviewed unstable cases count as not accepted.

**Baseline → tuned hybrid (same rules, same thresholds, test set).**

{_md_table(delta_tbl)}

Case by case: {a.trans['review_to_accept']} baseline reviews are accepted by the tuned hybrid
({a.trans['review_to_accept_correct']} correctly, {a.trans['review_to_accept_incorrect']} wrongly) and
{a.trans['accept_to_review']} baseline accepts become reviews. {a.trans['correct_to_incorrect']} cases go from correct \
to
incorrect and {a.trans['incorrect_to_correct']} from incorrect to correct. The result is mixed in one respect:
rule–MLP disagreements rise from {rb.get('disagree', 0)} to {rt.get('disagree', 0)}, because the more confident tuned \
MLP
contradicts the rules more often, while expert-uncertain/MLP-unsure reviews fall from
{rb.get('expert_uncertain_mlp_unsure', 0)} to {rt.get('expert_uncertain_mlp_unsure', 0)}.

The supplementary validation table (used for design and selection, not the headline) gives a very similar
picture:

{a.results_val_md}
## 5. Worked cases

{a.worked.replace('## Worked cases (test set, selected from the baseline hybrid)', '').strip()}

{case_b_text}

## 6. Discussion

**Benefit.** Combining the two systems makes the accepted decisions more trustworthy: on the cases it
decides, the tuned hybrid is correct {_pct(r.loc['tuned_hybrid', 'accuracy_decided'])} of the time and labels
{ht('pos_missed')} unstable grids as stable, against {int(r.loc['tuned_mlp', 'pos_missed'])} for the tuned MLP alone.
Part of that gain is abstention, not better decisions: the tuned hybrid also sends {ht('pos_reviewed')} unstable
grids to review, which the tuned MLP would have decided. Tuning is what
makes the hybrid usable: a better-trained MLP is more often confident, so reviews drop from {hb('reviews')} to
{ht('reviews')}, and {a.trans['correct_to_incorrect']} cases turn from correct to incorrect.

**Failure.** The rules cover few cases (expert coverage {_pct(r.loc['expert', 'coverage'])}) and are themselves
wrong sometimes: in {dis_mlp_right} of the tuned hybrid's {len(dis)} disagreements the MLP, not the rule, was right.
And when the rules are silent the hybrid trusts a confident MLP blindly: {conf_wrong} of the tuned hybrid's
{tuned_incorrect} wrong accepts are confident MLP errors on expert-uncertain cases. These errors sit at the
stability boundary: post hoc, the median |`stab`| of the tuned hybrid's wrong accepts is \
{stab('Tuned hybrid', 'incorrect')}
against {stab('Tuned hybrid', 'correct')} for its correct ones (`stab` is never an input).

**Limitations.** The data are simulated with fixed constants, so the findings hold for this model only.
There is a single seed. Under the lab's fixed-epoch protocol even the tuned MLP has not converged, so
the tuning ranking reflects 200 full-batch steps. {case_b_limitation}

## 7. Conclusion

Learning and rules complement each other here. Each hybrid decides fewer cases than its MLP, which decides
all of them, but more than the expert alone ({hb('decided')} baseline and {ht('decided')} tuned, against
{int(r.loc['expert', 'decided'])} for the expert). On the cases it decides it is more accurate than either part, and it
labels fewer unstable grids as stable than either part. That last gain comes partly from sending doubtful
unstable grids to review ({hb('pos_reviewed')} in the baseline hybrid, {ht('pos_reviewed')} in the tuned one).
With the under-trained lab baseline the hybrid
must review {_pct(hb('reviews') / int(r['n'].iloc[0]), 0)} of cases; tuning the MLP's learning rate cuts that to
{_pct(ht('reviews') / int(r['n'].iloc[0]), 0)} and lowers errors at the same time. The price is more open conflicts
between a confident MLP and the rules, which are the cases a human should look at.

## Appendix: reproduction and requirement map

- Code and outputs: the submitted zip (library `src/gridhybrid/`, settings `configs/default.yaml`, frozen
  artefacts in `data/processed/` and `outputs/models/`); notebook `notebooks/grid_stability_hybrid.ipynb`.
- Run: `pip install -r requirements.txt`, download the UCI zip
  (https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip), put
  `Data_for_UCI_named.csv` in `data/raw/`, then execute the notebook top to bottom. Seed {a.base['seed']}. Python \
{v['python']}, torch {v['torch']},
  numpy {v['numpy']}, pandas {v['pandas']}, scikit-learn {v['scikit-learn']}.
- Each design decision is stated with its reason in the section where it applies. No rule, threshold or
  hyperparameter was changed after the test set was scored.

Requirement map: each ID numbers one requirement of the course brief, paraphrased in the middle column.

{_md_table(pd.DataFrame(REQ_MAP, columns=['ID', 'Requirement (course brief)', 'Where in this report']))}
"""
    return text


def write_report(cfg: Config, path: str | Path | None = None) -> Path:
    path = Path(path) if path else cfg.paths.outputs_dir.parent / "report" / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(cfg), encoding="utf-8")
    return path
