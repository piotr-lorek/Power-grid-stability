# Design

How the pipeline is built and why. The numbers quoted here come from files in `outputs/` and
`data/processed/`; the generated report (`report/report.md`) has the full results.

## 1. Data and split

- **Row:** one simulated 4-node star grid (producer node 1, consumers 2–4). **Label:** `y = 1` iff
  `stabf == "unstable"`. The positive class is the majority (63.8 %), which matters when reading recall.
- **Loader** (`data.py`) checks the 14 columns, no missing values, `stabf ∈ {stable, unstable}`,
  `(stab > 0) == (stabf == "unstable")` and `|p1+p2+p3+p4| < 1e-6`. It records the file's SHA-256 and the
  duplicate counts in `outputs/logs/data_manifest.json`.
- **Duplicates:** the original table has no exact duplicates and no duplicates of the permutation-invariant
  key (producer values plus the sorted consumer triples). A plain split is therefore safe. If the key ever
  has duplicates (an augmented copy), the pipeline raises instead of splitting. A grouped split is not
  implemented.
- **Split:** stratified 60/20/20 by two seeded `train_test_split` calls (seed 42): 6,000 / 2,000 / 2,000 rows.
  Row indices are saved once to `data/processed/split.csv`, and every stage reads that file. `save_split`
  refuses to overwrite it with a different split.

## 2. Leakage guards

- `stab` is the maximal real part of the characteristic root, and its sign *is* the label. `stabf` is the
  label itself. `p1 = −(p2+p3+p4)` is fully determined by the other powers. None of the three is an input
  to any model or rule (`configs/default.yaml: data.excluded_columns`, asserted in `tests/test_data.py`).
- `stab` is used only after freezing, to look at where the errors lie (`outputs/tables/posthoc_stab_test.csv`).
- Everything that is fitted (scaler, fact thresholds, rule acceptance) uses the training rows only. The scaler is
  refitted and rewritten on every run; the split, thresholds, rules and MLP weights are the frozen artefacts.
- The test split is scored once, after every stage is frozen. No rule, threshold or hyperparameter of the original
  five systems is changed after looking at test results (the extended study is different, see section 11).

## 3. Features

15 inputs, in this order: `tau1–tau4`, `p2–p4`, `g1–g4` and four consumer summaries `tau_c_mean`,
`tau_c_max`, `g_c_mean`, `g_c_max`. The summaries go to both systems, so they see the same physical
information. The MLP gets the inputs scaled by a `StandardScaler` fitted on train
(`data/processed/scaler.joblib`). The rules get the same 15 columns in original units (s, s⁻¹)
(`data/processed/features_original_units.parquet`). There is no class re-weighting: the positive class is the
majority and model selection uses macro-F1.

**Mean, not max.** On training terciles the unstable rate rises with `tau_c_mean` from 40.2 % to 85.5 %
(gap 45.3 points) and with `g_c_mean` from 41.0 % to 82.7 % (gap 41.8). The max has a smaller gap for τ
(17.3, flat at the top) and for γ (34.8). The facts therefore use the means
(`outputs/tables/eda_direction_train.csv`). Both directions agree with the physics: late and strong
feedback destabilises the grid.

## 4. MLP and training protocol

`Linear(15→16) → ReLU → Linear(16→1) → sigmoid`, `nn.BCELoss`, Adam (lr 0.001, betas 0.9/0.999), **full-batch**
training for **200 fixed epochs**, no early stopping, seed 42 (`random`, `numpy`, `torch`). This is the
protocol of the course MLP, and the original study keeps it unchanged. A consequence is visible in the loss logs:
validation loss is still falling at epoch 200 in every run, so the baseline is under-trained, not overfitted,
and the tuning ranking reflects how far each configuration gets in 200 steps.

**Tuning:** grid over width {16, 32} × learning rate {0.001, 0.01}, four trials in loop order. There is no
batch-size axis, because training is full batch and a batch size would change the protocol. Every trial is
re-seeded, so trial 0 reproduces the baseline. Selection: highest validation macro-F1 at threshold 0.50,
rounded to 4 decimals; ties go to the smaller width, then the lower trial number. The winner (width 32,
lr 0.01) is frozen as the tuned MLP. The learning rate drives the gain; width alone changes almost nothing.
All trials are in `outputs/logs/tuning_trials.csv`.

## 5. Facts, rules and acceptance

- **Facts:** training terciles of `tau_c_mean`, `g_c_mean` and `tau1`. LOW means ≤ q₁/₃ and HIGH means ≥ q₂/₃.
  The middle third gives no fact, so no firm decision is forced where the classes are mixed. Thresholds are
  in `data/processed/fact_thresholds.json`.
- **Candidate rules** (`configs/default.yaml: expert.candidate_rules`): R1 SLOW ∧ SENSITIVE → 1,
  R2 FAST ∧ INSENSITIVE → 0, R3 FAST ∧ PRODUCER_FAST → 0, R4 SLOW ∧ PRODUCER_SLOW → 1.
- **Acceptance on train:** keep a rule if precision ≥ 0.80 and support ≥ 2 % of the rows. If no class-0 rule
  qualifies, accept the best one with precision ≥ 0.70, so that each class has a rule. Result: R1 (0.981),
  R4 (0.940) and R2 (0.794, via the fallback) are kept; R3 (0.738) is rejected. Validation precision is
  reported for transparency and changes nothing (`outputs/tables/rule_support_*.csv`).
- **Lift:** unstable is already 63.8 %, so the class-1 rules have a lift of only about 1.5. R2 has the highest
  lift (2.19) because stable is the minority.
- **Engine:** forward chaining over a working-memory dict. Every rule is matched, with no early stop.
  No rule fired → `uncertain` (`no_rule`). All fired rules agree → that class (`none`). Both classes →
  `uncertain` (`both_classes`). With the frozen rules `both_classes` cannot occur: R2 needs
  `CONSUMERS_FAST`, and R1 and R4 need `CONSUMERS_SLOW`. A test checks this on the frozen rules.
- **R4 despite a non-monotone `tau1`:** the acceptance gate decides, and R4 passes it. It is not redundant with
  R1: R4 alone fires on 448 training rows at precision 0.911.

## 6. Hybrid policy

Let `p` be the MLP probability of *unstable* and `mlp_pred = 1` iff `p ≥ 0.50`. All comparisons are inclusive
and use raw floats.

| Expert | MLP | Action | Final label | Reason |
|---|---|---|---|---|
| 0 or 1 | same class | accept | that class | `agree` |
| 0 or 1 | other class | review | `review` | `disagree` |
| uncertain | `p ≥ 0.80` or `p ≤ 0.20` | accept | `mlp_pred` | `expert_uncertain_mlp_confident` |
| uncertain | `0.20 < p < 0.80` | review | `review` | `expert_uncertain_mlp_unsure` |

The thresholds 0.50 / 0.80 / 0.20 are fixed and never tuned. One pure function, `hybrid.decide`, serves both
the baseline and the tuned hybrid, with the same frozen expert predictions.

## 7. Metrics

For N cases of one system: **decided** = cases with a final label 0/1 (all N for an MLP); **reviews** = N − decided;
**coverage** = decided / N; **accuracy on decided** = correct / decided (the string `undefined` if nothing is
decided); **recall\*** = unstable cases accepted as unstable / all actual unstable cases, so reviewed positives stay
in the denominator. Every actual-unstable case is exactly one of `pos_accepted`, `pos_reviewed` or `pos_missed`
(asserted to sum to the positives). `false_alarms` counts stable cases labelled unstable. Every system is scored
on the same N test cases, and the stage asserts identical `row_id`s and labels.

## 8. Freezing and cross-machine tolerance

Stages run in a fixed order: split → baseline MLP → rules → hybrid → tuning. Once written, an artefact is
re-verified, never changed: `save_split`, the fact thresholds, `rules.json` and the MLP weights refuse different
contents. Rerunning the pipeline gives identical tables.

A different CPU rounds float32 differently. On a second machine with the same library versions, retrained
weights differed by at most 8.9e-8 (baseline) and 1.3e-6 (tuned), and `p_unstable` by at most 7.7e-7. A different
seed moves weights by about 1e-1. The weight guard therefore accepts a retrain within an absolute tolerance
`mlp.freeze_atol = 1e-4` and then loads the frozen weights back, so predictions come from exactly the frozen
weights. The closest probability to a hybrid threshold is 7.7e-6 away, so no decision flips. On another machine
`p_unstable` and the per-epoch loss logs can still differ in the last digits; class decisions and tables do not.

## 9. Output files

| File | Content |
|---|---|
| `outputs/predictions/{split}_{system}.csv` | One per split and system. `system` ∈ `baseline_mlp`, `expert`, `baseline_hybrid`, `tuned_mlp`, `tuned_hybrid` |
| `outputs/logs/loss_{baseline,tuned}.csv` | `epoch, train_loss, val_loss` |
| `outputs/logs/tuning_trials.csv`, `tuning/trial_k.csv` | One row per trial; per-epoch loss per trial |
| `outputs/logs/data_manifest.json` | SHA-256, row count, duplicate counts, seed, split type, feature and excluded columns |
| `outputs/models/*.pt`, `*.json`, `rules.json` | Frozen weights, the settings used, the accepted rules |
| `outputs/tables/results_{test,val}.{csv,md}` | The five-row results table |
| `outputs/tables/posthoc_no_rules.csv` | Each hybrid next to the same MLP with the same review band and no rules |
| `outputs/benchmark/*.csv`, `summary.md` | Per-seed tables and the mean ± sd summary of the multi-seed benchmark (section 11) |
| `outputs/figures/bench_*.png` | Benchmark figures, drawn by `--stage benchmark-figures` |

All prediction files have `row_id, y_true`, plus:

| System | Extra columns |
|---|---|
| MLP | `p_unstable, y_pred` |
| expert | `y_pred` (`0` / `1` / `uncertain`), `fired_rules` (`;`-joined IDs), `conflict` (`none` / `no_rule` / `both_classes`), one column per fact |
| hybrid | `p_unstable, mlp_pred, expert_pred, fired_rules, action` (`accept` / `review`), `final_label` (`0` / `1` / `review`), `reason` |

## 10. Main findings that shaped the text

- Tuning (learning rate 0.001 → 0.01) cuts reviews on test from 889 to 254 and moves no correct decision to a wrong
  one, but disagreements with the rules rise from 12 to 58.
- The hybrids are more accurate on the cases they decide, but the same MLP with the same review band and no rules is
  more accurate still on test (0.984 vs 0.977 tuned; 0.959 vs 0.915 baseline) and level on validation. The gain comes
  from abstaining. Where a rule fires (about 30 % of cases) the rules add a readable reason and a disagreement flag; in
  52 of the tuned hybrid's 58 disagreements the MLP was right.
- The rules see consumer means only, never the producer's γ. A case where the slow, sensitive node is the producer
  is invisible to them (the report's Case B).

## 11. Extended study

Everything here was added after the original five systems were frozen. It reads the frozen split, models and rules
and changes none of them. All settings are in `configs/default.yaml` under `extended` and `benchmark`.

- **Symmetric net** (`symmetric.py`). The three consumers are interchangeable, so a classifier should not react to their
  order. The net is a Deep Sets model: one shared sub-network `phi` takes `[tau_i, p_i, g_i]` of a consumer plus the
  producer's `tau1, g1`; the three outputs are summed, and a second network `rho` maps the sum and the producer's values
  to a logit. Its flip rate under consumer reordering is 0 by construction (`flip_rate` in
  `outputs/benchmark/models.csv`). Inputs are the 11 raw columns, scaled by a `ConsumerScaler` that gives all consumers
  the same affine map. Training uses shuffled mini-batches, Adam and early stopping on validation loss.
- **Plain MLP control** (`fit_plain_mlp`). The same MLP and training as the symmetric net (11 raw inputs, two layers of
  64 units, mini-batches, early stopping), with no symmetry. It separates the effect of the symmetry from that of
  better training, size and inputs, which the tuned course MLP (16 to 32 units, 200 full-batch epochs, 15 features)
  cannot. The step from the tuned MLP to the plain MLP changes all three. The plain MLP has 4,993 parameters against
  8,897 for the symmetric net and is not tuned separately (its settings were chosen for the symmetric net).
- **MLP on reordered copies** (`fit_augmented_mlp`). The plain MLP trained on all six orderings of every training row.
  It tests whether the symmetry needs a special architecture or only the knowledge of the symmetry.
- **Delay-gain rule** (`delay_gain.py`). The sum of `tau_i * gamma_i` over the four nodes measures how late and strong
  the feedback is. A value at or above a training quantile is unstable. A value at or below a grid quantile is stable
  only if the training rows there are at least 95 % stable; otherwise the stable side stays empty. Both cut-offs are
  fitted on training rows.
- **Benchmark** (`benchmark.py`, `--stage benchmark`). For each seed in `benchmark.seeds` (43 to 52) a new stratified
  60/20/20 split is drawn, and every model is refitted on that split's training rows and scored on its test rows.
  `split.csv` is never touched. Validation rows serve only for early stopping. `stab` is read only after fitting, for
  the post-hoc table by distance to the stability boundary. Results do not depend on the number of workers. Models:
  logistic regression, gradient boosting, the course MLP, the tuned MLP (width 32, lr 0.01), the plain MLP control, the
  MLP on reordered copies and the symmetric net. The hybrid policy of section 6 is applied to the tuned MLP and the
  symmetric net, each with the original rules refitted on the split and with the delay-gain rule.
- **Metrics.** Accuracy, macro-F1, ROC AUC, Brier score, expected calibration error (10 equal-width bins), missed
  unstable grids and false alarms. Paired comparisons count seeds won, tied and lost. For abstention, a hybrid is
  compared with its model alone on the same number of cases, taken by largest `|p - 0.5|`.
- **Honest limits.** The symmetric design and the tuned settings were chosen on the published seed-42 split, which the
  benchmark leaves out. Its test scores were seen while the symmetric design and its settings were explored, so the rule
  "nothing changed after looking at the test set" holds only for the original five systems. The 10 splits redraw the
  same 10,000 rows, so they are not independent of each other and the sd understates the uncertainty about new data. The
  data are simulated, four-node star only.
- **Figures.** `bench_*.png` are redrawn from the saved CSVs by `--stage benchmark-figures` without retraining. The
  boundary and importance figures are post hoc analyses, not selection criteria.

## 12. Report and claim checks

`report/report.md` is generated from `outputs/` and `data/processed/`; no number in it is typed by hand. Qualitative
sentences ("the rules do not raise accuracy", "the symmetric net beats the tuned MLP on every split") are guarded by
claim checks in `report/claims.py` and `report/extended.py`. If `outputs/benchmark/` is missing, the extended section
is left out with a one-line note naming `gridhybrid --stage benchmark`.

A failed claim raises `ClaimCheckError`, which says that the report text describes the published configuration and
which claim failed. The CLI has then already written every other artefact. With `--output-dir` it prints a warning and
exits normally; without it, it exits with an error, because the committed outputs and report would disagree. The
README's benchmark table is checked against `outputs/benchmark/summary.csv` in `tests/test_readme.py`.
