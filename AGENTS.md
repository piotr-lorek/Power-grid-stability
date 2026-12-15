# AGENTS.md — instructions for the coding agent

This is a small, graded university ML project. Correctness, reproducibility and
traceability to the assignment matter more than cleverness. Read this file
first, then `docs/PLAN.md`, then the spec for the milestone you are on.

## How to work

1. **Find the current milestone** in `docs/PLAN.md`. It is the first one with
   unchecked boxes. Work on that milestone only.
2. **Read its spec doc(s)** before writing code. The docs are the source of
   truth. If code and docs disagree, stop and fix one of them on purpose. Log
   the change in `docs/DECISIONS.md`.
3. **Write tests with the code.** Every function that implements a rule from
   the brief (split, leakage guard, conflict resolution, hybrid policy, metrics)
   gets a unit test with hand-checked numbers.
4. **Tick checkboxes** in `docs/PLAN.md` as tasks finish. Add any decision you
   made, plus its reason, to `docs/DECISIONS.md`.
5. **Ask the human** when an item is listed under *Open questions* in
   `docs/DECISIONS.md` and affects your milestone. Otherwise use the stated
   default and carry on.
6. **Milestone workflow:** develop one milestone, stop and report to the
   human. The human reviews it; only then is it committed, and only then does
   the next milestone start. Commit messages use conventional prefixes, e.g.
   `feat: add fact extraction with training quantiles` or
   `docs: log mean vs max decision`. Do **not** add any `Co-Authored-By`
   or other agent attribution line to commits.

## Hard invariants (never violate)

- **Label:** `y = 1` iff `stabf == "unstable"`. The positive class is
  *unstable*.
- **Leakage:** `stab` and `stabf` are never model or rule inputs. `stab` is the
  maximal real part of the characteristic root, and its sign *is* the label.
  `p1` is excluded too, because it is fully determined by `p2+p3+p4`. A unit
  test must assert this.
- **One split for everything:** a stratified 60/20/20 train/val/test split,
  seeded. Its row indices are saved once to `data/processed/split.csv` and
  reused by every stage. After milestone M1, never re-split.
- **Fit on train only:** the scaler, the quantile thresholds for facts and any
  class weighting are fitted on the training rows only. Then they are applied
  unchanged to validation and test.
- **MLP uses scaled features; rules use original units** (seconds, s⁻¹).
  Both see the same physical inputs (see `docs/DATA_PIPELINE.md`).
- **Test set discipline:** rules are designed on training data. Tuning selects
  on validation data. The test set is only used to fill the final results table,
  figures and worked cases. Never change a rule, threshold or hyperparameter
  after looking at test results. If that becomes necessary, log it as a
  deviation in `DECISIONS.md` and in the report.
- **Freeze order:** split → baseline MLP → rule base → hybrid thresholds →
  tuned MLP. Once something is frozen, later stages may read it but not change
  it. Rule base and hybrid thresholds stay identical for the baseline and tuned
  hybrids.
- **Hybrid policy is fixed by the course** (`docs/HYBRID_AND_EVALUATION.md`).
  Its thresholds are 0.50, 0.80 and 0.20, with inclusive comparisons as
  specified. Do not tune them.
- **Determinism:** every random source uses the seed from
  `configs/default.yaml`. Running the notebook twice must give identical
  tables.
- **Count every case:** no system may drop rows. Results tables always
  reconcile to the same N test cases.

## Tech defaults

- Python 3.12 (the shared `intro-to-ai/.venv`), `numpy`, `pandas`, `scikit-learn` (split, scaler, metrics),
  `matplotlib`, `pyyaml`, `pytest`, `jupyter`/`nbconvert`.
- **MLP framework:** use **exactly** the lab5 MLP set-up
  (`intro_to_ai/lab5/main.ipynb`): PyTorch, `Linear→ReLU→Linear→sigmoid`,
  `nn.BCELoss`, Adam (lr 0.001, betas 0.9/0.999), full-batch training for 200
  fixed epochs, no early stopping. Port it into `src/gridhybrid/mlp.py` and keep
  its structure. This is non-negotiable (D-08).
- All hyperparameters, seeds, fractions, quantiles and thresholds live in
  `configs/default.yaml`. No magic numbers in `src/`.
- Library code goes in `src/gridhybrid/`. The notebook stays thin: it calls
  library functions, shows tables and figures and explains them in markdown.
  The notebook must still run top to bottom from a fresh clone (add
  `src/` to `sys.path` in the first cell).
- Plots: matplotlib, one figure per function in `plots.py`, saved to
  `outputs/figures/` as PNG (dpi 200) and shown inline.

## Output contracts

Every system writes one CSV per split to `outputs/predictions/`, named
`{split}_{system}.csv`, where system ∈ `baseline_mlp, expert, baseline_hybrid,
tuned_mlp, tuned_hybrid`. All files contain `row_id, y_true`, plus:

| System | Extra columns |
|---|---|
| MLP | `p_unstable, y_pred` |
| expert | `y_pred` (`0`/`1`/`uncertain`), `fired_rules` (`;`-joined IDs), `conflict` (`none`/`no_rule`/`both_classes`), one column per fact |
| hybrid | `p_unstable, mlp_pred, expert_pred, fired_rules, action` (`accept`/`review`), `final_label` (`0`/`1`/`review`), `reason` |

Logs: `outputs/logs/loss_{baseline|tuned}.csv` (`epoch, train_loss, val_loss`)
and `outputs/logs/tuning_trials.csv`.
Table: `outputs/tables/results_test.csv` (+ `.md`).

## Commands

```bash
pytest -q                                   # must pass before every commit
python -m gridhybrid.run --stage all        # optional CLI mirror of the notebook
jupyter nbconvert --to notebook --execute notebooks/grid_stability_hybrid.ipynb
```

## Out of scope

There is no conference paper, and no extra models beyond the five systems in
the brief. The 60,000-row symmetry-augmented copies found online are not used.
No regression on `stab`. Optional extras are listed as *stretch* in
`docs/PLAN.md`. Do them only after everything required is done.
