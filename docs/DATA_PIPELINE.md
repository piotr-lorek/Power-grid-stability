# Data pipeline spec (milestone M1)

Covers REQ-D1…D4 and REQ-P1…P5. Code: `src/gridhybrid/data.py`,
`src/gridhybrid/features.py`.

## 1. Load and validate

```
load_raw(path) -> DataFrame
```
- Read `data/raw/Data_for_UCI_named.csv`. Compute and log its SHA-256 (store
  it in `outputs/logs/data_manifest.json` together with the row count and
  column list).
- Assert that the 14 expected columns exist: `tau1..4, p1..4, g1..4, stab,
  stabf`.
- Assert that there are no NaNs, that `stabf ∈ {stable, unstable}`, and that
  `(stab > 0) == (stabf == "unstable")` for every row (a sanity check of the
  leak, logged and not used).
- Assert that `|p1 + p2 + p3 + p4| < 1e-6` (sanity check of the energy
  balance).
- Duplicate checks: exact duplicate rows, and duplicates of the
  permutation-invariant key (see `DATASET.md` §Leakage 3). Log both counts.
  If the key has duplicates, switch to the grouped split in §3.
- Add `row_id` = the original 0-based row index. It is the join key for every
  output file.

## 2. Row, label, inputs

- **Row:** one simulated 4-node DSGC star-grid configuration.
- **Label:** `y = 1` if `stabf == "unstable"`, else `0`. The positive class is
  *unstable*, meaning the linearised system has a characteristic root with
  positive real part.
- **Raw inputs (11):** `tau1, tau2, tau3, tau4, p2, p3, p4, g1, g2, g3, g4`.
- **Excluded columns:** `stab` (label leak), `stabf` (label source), `p1`
  (deterministic, = −(p2+p3+p4)).
- **Prediction time:** not applicable in a temporal sense. All inputs are
  design parameters known before the stability analysis. State this in the
  report, because REQ-D4 asks for it.

## 3. Split (do this before any fitting)

- **Default:** `train_test_split` twice, stratified on `y`, with
  `seed = config.seed` (42). Sizes are 60/20/20, giving 6,000 / 2,000 / 2,000
  rows.
- **If key duplicates exist (augmented file):** use `StratifiedGroupKFold`
  (or a group shuffle) with `groups = permutation key`, so that all
  permutations of a grid fall in one split.
- Save `data/processed/split.csv` with columns `row_id, split`. All later
  stages read this file and never re-split.
- Print and save a table of `split, n, n_unstable, n_stable, pct_unstable`.
  It goes straight into the report.
- Test: splits are disjoint, cover all rows, and class proportions are within
  ±1 percentage point of the overall rate.

## 4. Derived features (original units, computed per row, no fitting)

These summarise the *consumer* side, as REQ-P6 asks. They are used by **both**
the rules and the MLP (see decision D-03 in `DECISIONS.md`).

| Name | Formula | Units |
|---|---|---|
| `tau_c_mean` | mean(tau2, tau3, tau4) | s |
| `tau_c_max` | max(tau2, tau3, tau4) | s |
| `g_c_mean` | mean(g2, g3, g4) | s⁻¹ |
| `g_c_max` | max(g2, g3, g4) | s⁻¹ |

Producer features `tau1` and `g1` are already available as raw inputs.
Possible additions after EDA (log them in DECISIONS if added, *before* the
baseline MLP is trained): `p_c_max_abs = max(|p2|,|p3|,|p4|)`, or a
consumer-level "slow and sensitive" product such as `max_i(tau_i * g_i)`. Every
derived feature must be added before M2 starts, because the MLP input set is
frozen with the baseline.

## 5. Preprocessing

- **MLP matrix:** the 11 raw inputs + 4 derived features = **15 columns**.
  A `StandardScaler` is fitted on train rows only and saved to
  `data/processed/scaler.joblib`. It is applied unchanged to val and test.
- **Rule table:** the same columns in **original units, unscaled**.
- No imputation is needed, because there are no missing values. Assert this
  rather than silently imputing.
- **Class balancing:** none by default. Unstable is the majority (~64 %), and
  the brief selects on macro-F1, which already weights both classes. If you
  add class weights, fit them on train counts only and log the decision.

## 6. Artefacts produced by M1

```
data/processed/split.csv
data/processed/scaler.joblib
data/processed/features_original_units.parquet   # row_id, split, y, 15 features
outputs/logs/data_manifest.json                  # sha256, n_rows, columns, dup counts, seed
outputs/tables/split_counts.csv
```

## 7. Tests (tests/test_data.py)

- Feature list excludes `stab`, `stabf` and `p1` (**leakage guard**).
- The scaler's mean is computed from train rows only. Test this by comparing it
  with `X_train.mean()`.
- Split reproducibility: running twice with the same seed gives an identical
  `split.csv`.
- Derived features are correct on a hand-made 2-row frame.
