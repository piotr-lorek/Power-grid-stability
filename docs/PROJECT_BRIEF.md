# Project brief: requirements

Source: *Introduction to Artificial Intelligence — Individual physics projects*
(R. Salgotra, AGH, slides dated 2 Dec 2026), project 11, *Stability
classification in a simulated power grid*. This file restates the brief as
numbered requirements, so that code, plan and report can point to them. If the
wording here and the slides ever disagree, the slides win.

## Project-specific requirements (project 11)

| ID | Requirement |
|---|---|
| REQ-P1 | Use the **original** UCI simulation table. |
| REQ-P2 | Target: **unstable = 1**, derived from `stabf`. |
| REQ-P3 | Inputs: reaction times `tau1–tau4`, coefficients `g1–g4`, independent loads `p2–p4`. |
| REQ-P4 | **Remove `stab`**: its sign gives the label. |
| REQ-P5 | Use the file *without symmetry augmentation*, or group consumer-permuted copies before splitting. |
| REQ-P6 | Starting rule idea: combine **slow consumer response** and **high sensitivity**. Derive the mean or maximum consumer reaction time for both systems (MLP and rules). Test the direction of each effect on training cases. |
| REQ-P7 | Report **unstable cases missed**. |

## Shared workflow (all projects)

### Data table
| ID | Requirement |
|---|---|
| REQ-D1 | Define one row: the physical object/event. Write the label definition and positive class in your own words. Record the source file, columns, units and any subset selection. |
| REQ-D2 | Partition first: about 60/20/20 train/val/test. Publish the actual sizes and class counts. |
| REQ-D3 | Prevent leakage: fit imputation, scaling, quantiles and class balancing on train only, then apply them to val and test. |
| REQ-D4 | Use scaled features for the MLP and original units for the rules, with the same physical inputs available to both. Record the seed, prediction time and excluded columns. |

### Stage 1 — Baseline MLP
| ID | Requirement |
|---|---|
| REQ-M1 | Reuse the lab MLP. Example: 1 hidden layer with 16 units, ReLU, sigmoid output, BCE loss and Adam. |
| REQ-M2 | Predict one binary label and keep P(class 1) for every case. |
| REQ-M3 | Save training and validation loss by epoch. Record the settings actually used. |

### Stage 2 — Expert system
| ID | Requirement |
|---|---|
| REQ-E1 | Turn measurements into named facts. Start with 2–3 interpretable features. Define LOW/HIGH using stated units or training quantiles, and leave a middle interval where a firm decision would mislead. |
| REQ-E2 | Use IF-THEN production rules returning class 0, class 1 or `uncertain`. At least one rule must be able to support each class. |
| REQ-E3 | Working memory per row: observed values plus derived facts. Evaluate every rule and collect its conclusions. |
| REQ-E4 | Conflict resolution: if all fired rules support one class, return it. If no rule fires or both classes have support, return `uncertain`. |
| REQ-E5 | Save the fired rule IDs, feature values and conflict status. |

### Stage 3 — Hybrid
| ID | Requirement |
|---|---|
| REQ-H1 | Apply the fixed lab decision policy (see `HYBRID_AND_EVALUATION.md`). |
| REQ-H2 | Save the final label or review decision and its reason. |

### Stage 4 — Tuning
| ID | Requirement |
|---|---|
| REQ-T1 | Use grid search or random search from the tuning lab. Suggested grid: widths {16, 32} × learning rates {0.001, 0.01} × batch sizes {32, 64}, giving 8 configurations. |
| REQ-T2 | Keep trials comparable: same splits, optimizer family, seed policy, epoch limit and early-stopping rule. Include the baseline configuration. Log every trial. |
| REQ-T3 | Select on **validation macro-F1** at threshold 0.50. Break ties by smaller hidden width, then fixed trial order. Freeze the winning weights and configuration. |
| REQ-T4 | Keep the split, rule base and hybrid thresholds fixed. Evaluate the tuned MLP alone and inside the same hybrid. |
| REQ-T5 | Note cases where tuning helps the MLP but changes the number of hybrid reviews. A negative or mixed result is a valid finding. |

### Evaluation
| ID | Requirement |
|---|---|
| REQ-V1 | Five-row results table (baseline MLP, expert system, baseline hybrid, tuned MLP, tuned hybrid) on **identical** held-out cases. Columns: decided/total, coverage, accuracy on decided cases, recall*, reviews. |
| REQ-V2 | Coverage = decided/total. Accuracy on decided = correct/decided, or *undefined* if nothing was decided. Every `uncertain` or `review` counts as a review. |
| REQ-V3 | Recall* = accepted true positives / **all** actual positives, with reviewed positives kept in the denominator. Also report how many positives were reviewed and how many were labelled negative. |

### Deliverables
| ID | Requirement |
|---|---|
| REQ-R1 | Short report plus a runnable notebook (no conference paper). |
| REQ-R2 | Data and system: dataset citation, target, units, split counts, preprocessing, class frequencies, MLP description, list of expert rules and the hybrid decision table. |
| REQ-R3 | One table (the five-row comparison) and two figures: (a) training/validation loss, and (b) a stacked bar of correct / incorrect / review counts for all five systems on the same test population. |
| REQ-R4 | Two worked cases: one agreement, and one disagreement or uncertainty case. Show inputs, facts, fired rules, MLP probability, hybrid action and true label. If a category never occurs, show its count and analyse the nearest case. |
| REQ-R5 | Tuning: search space, validation scores and selected settings. Interpret one benefit and one failure. |

## Grading-risk checklist

Run this before submission. Each line should point to a notebook cell or a
report section.

- [x] `stab`, `stabf` and `p1` are absent from every feature matrix (and a test asserts it) → `tests/test_data.py::test_feature_list_excludes_stab_stabf_p1`, `test_feature_table_contains_no_leak_column`; notebook §1; report §2
- [x] Split sizes and class counts are printed and match the report → notebook §1 prints `split_counts`; report §2 table is generated from the same `outputs/tables/split_counts.csv`
- [x] All five systems are evaluated on exactly the same test `row_id`s → `metrics.check_same_cases` + full-coverage assert in `run_evaluation_stage` (notebook §7); `tests/test_evaluation.py`
- [x] Reviews in the table = `uncertain` (expert) or `review` (hybrid) counts → `metrics.system_metrics`; `tests/test_metrics.py`; Table 1 (report §4)
- [x] Recall* denominator = all actual unstable in test → `metrics.system_metrics` (reconciliation assert); `tests/test_metrics.py::test_hand_example_hybrid`; Table 1 footnote
- [x] "Unstable missed" (actual 1 → final 0) is reported for every system → Table 1 column *Unstable missed* (report §4, notebook §7)
- [x] The rule list in the report is copied from the code (generated, not retyped) → `rules_to_markdown()` → `outputs/tables/rules.md` → report §3.2
- [x] The notebook runs end to end from a fresh clone → verified on a copy of the committed files plus the downloaded CSV; all outputs byte-identical (D-17)
