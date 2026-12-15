# Plan and progress

Work top to bottom. A milestone is done when every box is ticked **and** its
*Done when* line holds. Test-set metrics are computed only in M6. Earlier
milestones may *write* test predictions but must not inspect test scores.

---

## M0 — Repository setup
- [x] Create the layout from `README.md` (empty packages with `__init__.py`)
- [x] `requirements.txt` with pinned versions (Python 3.12, D-09): numpy, pandas, scikit-learn, torch (CPU), matplotlib, pyyaml, joblib, pyarrow, pytest, jupyter, nbconvert
- [x] `.gitignore`: `data/raw/`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, large model files if any
- [x] `configs/default.yaml` with every value from the specs: `seed`, split fractions, derived-feature list, MLP baseline (lab set-up, D-08), tuning grid, fact quantiles (1/3, 2/3), rule acceptance criteria, hybrid thresholds (0.50/0.80/0.20)
- [x] `src/gridhybrid/config.py` loads the YAML into a typed dataclass and sets all seeds (`random`, `numpy`, `torch`)
- [x] Download the UCI zip (dataset 471) and place `Data_for_UCI_named.csv` in `data/raw/` (done by the agent, D-10)
- [x] A smoke test (`tests/test_smoke.py`) imports the package and loads the config

**Done when:** `pytest -q` passes on a fresh clone and the CSV is found.

## M1 — Data pipeline and EDA  → `docs/DATA_PIPELINE.md`, `docs/DATASET.md`
- [x] Loader with validation asserts, SHA-256 manifest and `row_id`
- [x] Duplicate and permutation-key check (decide plain vs grouped split, log D-05)
- [x] Label `y` from `stabf`. Drop `stab`, `stabf` and `p1` from features. Leakage-guard test
- [x] Stratified 60/20/20 split saved to `data/processed/split.csv`. Split-count table
- [x] Derived features `tau_c_mean`, `tau_c_max`, `g_c_mean`, `g_c_max`
- [x] Train-only `StandardScaler` saved
- [x] EDA (train only): class balance, per-class histograms, unstable rate by tercile of each derived feature, τ×γ tercile heat map. Save figures to `outputs/figures/eda_*.png`
- [x] Write the direction findings (τ and γ) into `DECISIONS.md` (D-04)
- [x] Freeze the MLP input list (15 features, or as amended, logged)

**Done when:** split counts are printed, the tests in `test_data.py` pass, and the EDA shows the τ/γ directions.

## M2 — Baseline MLP  → `docs/MLP_AND_TUNING.md`
- [x] Port the lab MLP (or the PyTorch default, see Q1) into `mlp.py`
- [x] Lab training loop (full batch, 200 fixed epochs, no early stopping) with per-epoch train/val loss
- [x] Train the baseline. Save weights, settings JSON and `loss_baseline.csv`
- [x] Save train/val/test predictions (`p_unstable`, `y_pred`)
- [x] Report **validation** accuracy and macro-F1 only

**Done when:** a re-run gives identical val metrics, and the baseline is frozen.

## M3 — Expert system  → `docs/EXPERT_SYSTEM.md`
- [x] Fit tercile thresholds on train and save `fact_thresholds.json` (original units)
- [x] Fact extraction, `Rule` dataclass, generic engine with conflict resolution
- [x] Compute the training support table for the candidate rules. Apply the acceptance criteria. At least one rule per class
- [x] Freeze `rules.json`. Generate the markdown rule list
- [x] Save expert predictions for train/val/test with facts, fired rules and conflict status
- [x] `test_expert.py` passes. Note whether `both_classes` can occur with the real rule base

**Done when:** the rule support table exists, the rules are frozen, and validation coverage/accuracy of the expert is printed.

## M4 — Baseline hybrid  → `docs/HYBRID_AND_EVALUATION.md` §1
- [x] `decide()` pure function plus row-wise application
- [x] `test_hybrid.py`: four branches, boundaries and the course example
- [x] Save baseline hybrid predictions (all splits)
- [x] Validation-only sanity table for MLP / expert / hybrid

**Done when:** the hybrid tests pass and the validation sanity table reconciles (decided + reviews = N).

## M5 — Tuning  → `docs/MLP_AND_TUNING.md` §Tuning
- [x] Answer Q6, then run the grid (4 trials by default) in fixed order, re-seeding every trial
- [x] Assert that trial 0 reproduces the baseline's val macro-F1
- [x] Log `tuning_trials.csv` and per-trial losses. Apply the selection and tie-breaks
- [x] Freeze the tuned model. Save tuned MLP predictions and `loss_tuned.csv`
- [x] Run the **same** hybrid with the tuned probabilities and save the predictions

**Done when:** the selected configuration and its validation macro-F1 are logged, and the tuned hybrid files exist.

## M6 — Final evaluation on test  → `docs/HYBRID_AND_EVALUATION.md` §2–5
- [x] Assert that all five systems share identical test `row_id`s
- [x] Five-row results table (+ positive breakdown, false alarms), CSV and markdown
- [x] Supplementary validation table
- [x] Baseline→tuned hybrid delta and transition counts (REQ-T5)
- [x] Figure 1: loss curves. Figure 2: stacked outcome bars
- [x] Worked cases A and B (deterministic selection), plus the same rows under the tuned hybrid
- [x] Optional post-hoc: hybrid errors vs `stab` magnitude

**Done when:** the table and figures regenerate from a single notebook run, and the numbers reconcile.

## M7 — Notebook, report and submission
- [x] `notebooks/grid_stability_hybrid.ipynb`: sections mirror M1–M6, with markdown explaining each result. Runs top to bottom from a fresh clone
- [x] `report/report.md` written from `docs/REPORT_OUTLINE.md`. All numbers pulled from `outputs/` (no hand-typed numbers)
- [x] Run the grading-risk checklist in `docs/PROJECT_BRIEF.md`
- [ ] Package the submission as a zip of the repository plus the markdown report (Q4, D-17), after the final commit. Tag only if the human asks

**Done when:** every REQ-ID in `PROJECT_BRIEF.md` maps to a report section or notebook cell.

---

## Stretch (only after M7)
- [ ] Seed-robustness: 3–5 seeds for the baseline vs tuned MLP (mean ± sd)
- [ ] Histogram of `p` for expert-uncertain cases with the review band shaded
- [ ] Sensitivity of the hybrid to mean- vs max-based facts, as an *analysis*. The frozen system does not change
