# Report outline (short report, not a conference paper)

Target length: about 4–6 pages including the table and the two figures. Every
number is read from `outputs/` (generated tables or JSON), never retyped. The
REQ-IDs show what each section satisfies.

## 1. Introduction (½ page)
- The DSGC idea in 3–4 sentences, and why stability matters (see
  `DATASET.md`, physics paragraph, rewritten in your own words).
- Task: classify a 4-node grid configuration as unstable (1) or stable (0).
- Question: what changes when learning and rules are combined, and does
  tuning the MLP change how many cases need review?

## 2. Data (REQ-D1…D4, REQ-P1…P5, REQ-R2)
- Dataset citation (UCI DOI) and the background papers.
- Row definition, label definition, positive class. Columns and units
  (s, s⁻¹, s⁻²).
- Excluded columns and why: `stab` (its sign is the label), `stabf` (the
  label source), `p1` (= −Σ consumer powers).
- Augmentation and duplicate check result (original 10,000-row file, and the
  key-uniqueness result).
- Split: method, seed and the **table of sizes and class counts per split**.
- Preprocessing: train-only scaler, derived features, and no imputation needed.
- Prediction time: not temporal; all inputs are design parameters.

## 3. Methods
### 3.1 Baseline MLP (REQ-M1…M3)
- Architecture, loss, optimizer, lr, full-batch training, 200 fixed epochs
  (no early stopping, as in the lab) and seed: the settings *actually used*,
  from `baseline_mlp.json`.
### 3.2 Expert system (REQ-E1…E5, REQ-P6)
- Evidence for the directions: unstable rate by tercile of τ and γ (one small
  table or the heat map from EDA).
- Fact definitions with numeric thresholds in original units.
- **Rule list** (generated), with the training support / precision / lift
  table.
- Conflict-resolution policy.
### 3.3 Hybrid (REQ-H1…H2)
- The decision table, copied exactly from the course policy.
### 3.4 Tuning (REQ-T1…T3, REQ-R5)
- Search space (4 configurations, or as decided in Q6), comparability rules, selection criterion
  and tie-breaks.
- **Table of all trials** with validation macro-F1, and the selected
  settings.

## 4. Results (REQ-V1…V3, REQ-R3, REQ-P7)
- **Table 1:** the five-row comparison on test (+ unstable reviewed / missed,
  false alarms).
- **Figure 1:** training/validation loss (baseline and tuned).
- **Figure 2:** stacked correct / incorrect / review bars, five systems, same N.
- A short paragraph per system. Spell out the coverage vs accuracy trade-off
  explicitly.
- Baseline → tuned hybrid deltas and transition counts (REQ-T5).

## 5. Worked cases (REQ-R4)
- Case A (agreement) and Case B (disagreement or uncertainty) as trace blocks.
  If a category never occurs, give its count and the nearest case.
- Where each case lands under the tuned hybrid.

## 6. Discussion (REQ-R5)
- **One benefit** of combining/tuning (e.g. the hybrid's accuracy on decided
  cases exceeds the MLP's, at the cost of N reviews; or tuning raises
  confidence and removes reviews).
- **One failure** (e.g. a confident MLP error accepted because the rules were
  silent; rules that cover few cases; tuning that improved macro-F1 but added
  reviews). Optional: relate errors to |`stab`| near 0.
- Limitations: the data are simulated (claims apply to this model with its
  fixed constants), there is a single seed, and the rules can't see
  individual-consumer interactions.

## 7. Conclusion (3–5 sentences)
Answer the research question directly. A negative or mixed result is fine.

## Appendix / submission notes
- Repository link or zip, notebook name, how to run it (`README.md`
  quickstart), seed, and library versions.
