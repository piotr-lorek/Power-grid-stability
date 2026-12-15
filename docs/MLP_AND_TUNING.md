# MLP and tuning spec (milestones M2 and M5)

Covers REQ-M1…M3 and REQ-T1…T5. Code: `src/gridhybrid/mlp.py`, `train.py`,
`tuning.py`.

## Baseline MLP (stage 1)

This is **exactly the lab5 set-up** (`intro_to_ai/lab5/main.ipynb`, class
`MLP` / `TunableMLP`, function `train_mlp`). It is non-negotiable (D-08).

| Setting | Value |
|---|---|
| Framework | PyTorch (CPU) |
| Input | 15 standardised features (`DATA_PIPELINE.md` §5) |
| Architecture | `hidden = Linear(15→16)` → ReLU → `output = Linear(16→1)` → sigmoid inside `forward` |
| Loss | `nn.BCELoss` on the sigmoid output (as in the lab) |
| Optimizer | Adam, learning rate 0.001, betas (0.9, 0.999) |
| Batch | **Full batch**: one `zero_grad → loss → backward → step` per epoch on all training rows |
| Epochs | **200, fixed**. No early stopping; the weights after epoch 200 are the model |
| Seed | `set_seeds(config.seed)` (42) right before the model is built: `random`, `numpy`, `torch` |
| Class threshold | Predict 1 if `p ≥ 0.50` |

The values live in `configs/default.yaml` under `mlp.baseline`. Validation
loss is computed every epoch for logging only (`torch.no_grad()`); it never
changes training.

### Outputs
- `outputs/logs/loss_baseline.csv` with columns `epoch, train_loss, val_loss`
  for all 200 epochs.
- `outputs/models/baseline_mlp.pt` plus `baseline_mlp.json` holding the exact
  settings used, runtime and library versions.
- Predictions for **train, val and test**:
  `outputs/predictions/{split}_baseline_mlp.csv` (`row_id, y_true,
  p_unstable, y_pred`). Validation predictions are reused to sanity-check the
  hybrid; test predictions fill the results table.

### Freeze
After M2, the baseline weights and settings are frozen. Nothing in M3–M5 may
retrain or overwrite them.

## Tuning (stage 4)

### Search space (grid search, 4 trials, fixed order)

The lab trains full batch, so batch size is not a free setting. The brief's
suggested grid has widths {16, 32} × learning rates {0.001, 0.01} × batch sizes
{32, 64}. We keep the width and learning-rate axes and train every trial full
batch. Whether to add a batch-size axis (a departure from the lab) is open
question **Q6**, decided before M5.

| Trial | Hidden width | Learning rate | Batch |
|---|---|---|---|
| 0 | 16 | 0.001 | full | ← baseline configuration (REQ-T2) |
| 1 | 16 | 0.01 | full |
| 2 | 32 | 0.001 | full |
| 3 | 32 | 0.01 | full |

Trial order is the loop order `width → lr`. It is the final tie-breaker, so it
must be deterministic and logged.

### Comparability rules (REQ-T2)
- Same split, same 15 scaled inputs, Adam for every trial.
- Same training protocol as the lab: full batch, 200 fixed epochs, no early
  stopping.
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
`trial, width, lr, batch_size, epochs_run, train_loss_final, val_loss_final,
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
