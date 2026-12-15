# MLP and tuning spec (milestones M2 and M5)

Covers REQ-M1…M3 and REQ-T1…T5. Code: `src/gridhybrid/mlp.py`, `train.py`,
`tuning.py`.

## Baseline MLP (stage 1)

| Setting | Value |
|---|---|
| Input | 15 standardised features (`DATA_PIPELINE.md` §5) |
| Architecture | Linear(15→16) → ReLU → Linear(16→1) → sigmoid |
| Loss | Binary cross-entropy (use the logits + `BCEWithLogitsLoss` form for numerical stability; it is the same loss) |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 32, shuffled every epoch with a seeded generator |
| Epoch limit | 200 |
| Early stopping | Monitor **validation loss**. Patience 20 epochs, min_delta 0. Restore the weights of the best epoch. |
| Seed | `config.seed` (42) for weight initialisation and shuffling |
| Class threshold | Predict 1 if `p ≥ 0.50` |

Keep these values in `configs/default.yaml` under `mlp.baseline`. If the lab
implementation differs (e.g. no early stopping, or a different framework),
**the lab version wins**. Update this table and log it in `DECISIONS.md`.

### Outputs
- `outputs/logs/loss_baseline.csv` with columns `epoch, train_loss, val_loss`.
  Log every epoch until training stops, and mark the restored best epoch.
- `outputs/models/baseline_mlp.pt` plus `baseline_mlp.json` holding the exact
  settings used, best epoch, runtime and library versions.
- Predictions for **train, val and test**:
  `outputs/predictions/{split}_baseline_mlp.csv` (`row_id, y_true,
  p_unstable, y_pred`). Validation predictions are reused to sanity-check the
  hybrid; test predictions fill the results table.

### Freeze
After M2, the baseline weights and settings are frozen. Nothing in M3–M5 may
retrain or overwrite them.

## Tuning (stage 4)

### Search space (grid search, 8 trials, fixed order)

| Trial | Hidden width | Learning rate | Batch size |
|---|---|---|---|
| 0 | 16 | 0.001 | 32 | ← baseline configuration (REQ-T2) |
| 1 | 16 | 0.001 | 64 |
| 2 | 16 | 0.01 | 32 |
| 3 | 16 | 0.01 | 64 |
| 4 | 32 | 0.001 | 32 |
| 5 | 32 | 0.001 | 64 |
| 6 | 32 | 0.01 | 32 |
| 7 | 32 | 0.01 | 64 |

Trial order is the loop order `width → lr → batch`. It is the final
tie-breaker, so it must be deterministic and logged.

### Comparability rules (REQ-T2)
- Same split, same 15 scaled inputs, Adam for every trial.
- Same epoch limit (200) and early-stopping rule (val loss, patience 20,
  restore best).
- Same seed policy: re-seed with `config.seed` at the start of **every**
  trial, so that trial 0 reproduces the baseline exactly. Test this: trial 0's
  val macro-F1 must equal the baseline's.

### Selection (REQ-T3)
1. Score = **validation macro-F1** at threshold 0.50.
2. Highest score wins. Ties (compare after rounding to 4 decimals and log the
   rounding) go to the **smaller hidden width**, then the **lower trial
   number**.
3. Freeze the winning weights and configuration in
   `outputs/models/tuned_mlp.pt` / `.json`. If trial 0 wins, the tuned MLP is
   identical to the baseline. That is a valid result and must be reported
   honestly.

### Log (`outputs/logs/tuning_trials.csv`)
`trial, width, lr, batch_size, best_epoch, epochs_run, val_loss_best,
val_macro_f1, val_accuracy, runtime_s, selected`

Also save each trial's per-epoch loss to `outputs/logs/tuning/trial_{k}.csv`.
The tuned model's curve becomes `outputs/logs/loss_tuned.csv`.

### After selection
- Predict train/val/test with the tuned MLP and save
  `{split}_tuned_mlp.csv`.
- Re-run the **same** hybrid (same rule outputs, same thresholds) with the
  tuned probabilities and save `{split}_tuned_hybrid.csv`.
- REQ-T5 analysis: compare the baseline and tuned hybrids case by case on
  test. Count cases that moved review→accept, accept→review, and correct ↔
  incorrect. Note especially cases where the tuned MLP is *more confident*:
  more p outside [0.2, 0.8] means fewer reviews for expert-uncertain cases,
  but possibly more confident disagreements with the rules. Report a mixed
  result as mixed.

## Stretch (only after all required milestones)
- Repeat baseline and tuned training with 3–5 seeds and report the mean ± sd
  of validation macro-F1, to show that the tuning gain exceeds seed noise.
  Keep the single-seed results as the primary table.
