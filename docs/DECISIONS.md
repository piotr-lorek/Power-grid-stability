# Decisions and open questions

Append-only log. Each entry records what was decided, why, and when.
Changes after a freeze point are marked **DEVIATION** and also mentioned in
the report.

## Open questions for the human

| ID | Question | Default until answered | Affects |
|---|---|---|---|
| Q1 | Where is the lab MLP implementation, and which framework does it use (NumPy from scratch / PyTorch / Keras)? | PyTorch CPU, architecture as in `MLP_AND_TUNING.md` | M2 |
| Q2 | Does the instructor accept a notebook that imports from `src/`, or must it be fully self-contained? | Thin notebook + `src/` on `sys.path`, runs from a fresh clone | M7 |
| Q3 | Did the tuning lab use early stopping? If not, which fixed epoch count? | Early stopping on val loss, patience 20, limit 200 | M2, M5 |
| Q4 | Submission format and deadline (PDF report? zipped repo? UPeL upload?) | PDF report + notebook + repo zip | M7 |
| Q5 | Does "derive mean or maximum consumer reaction time *for both systems*" mean the derived feature goes to both the MLP and the rules? | Yes, see D-03 | M1 |
| Q6 | The lab MLP trains full batch, so the brief's batch-size axis {32, 64} has no meaning. Keep a 4-trial grid (width × lr), or add a mini-batch axis as a documented departure from the lab? | 4-trial grid, full batch (D-08) | M5 — **answered** |

## Decisions

### D-01 — Positive class is *unstable* (2026-12-14, setup)
`y = 1` iff `stabf == "unstable"`, as the brief requires (REQ-P2). Note that
unstable is the majority class (~64 %).

### D-02 — Excluded inputs: `stab`, `stabf`, `p1` (2026-12-14, setup)
`stab`'s sign defines the label (REQ-P4). `p1 = −(p2+p3+p4)` is
deterministic, and the brief lists only `p2–p4` (REQ-P3).

### D-03 — Derived consumer summaries go to both MLP and rules (2026-12-14, setup)
`tau_c_mean`, `tau_c_max`, `g_c_mean` and `g_c_max` are appended to the MLP
inputs (15 features total) and used for facts. Reason: the brief says to
"derive … for both systems" and to "keep the same physical inputs available to
both". The cost is negligible, and the MLP could learn them anyway.

### D-04 — Mean aggregate; instability rises with τ and with γ (2026-12-15, M1)
Training rows only (n = 6,000, base unstable rate 63.8 %). Terciles use
LOW ≤ q₁/₃, HIGH ≥ q₂/₃ (D-07). Source: `outputs/tables/eda_direction_train.csv`,
`outputs/figures/eda_tercile_rates.png`.

| Feature | q₁/₃ | q₂/₃ | Unstable rate low / mid / high | High − low | Direction |
|---|---|---|---|---|---|
| `tau_c_mean` | 4.520 s | 5.985 s | 40.2 % / 65.7 % / 85.5 % | **+45.3 pp** | increasing |
| `tau_c_max` | 7.033 s | 8.797 s | 52.7 % / 68.8 % / 70.0 % | +17.3 pp | increasing (flat at top) |
| `g_c_mean` | 0.4525 s⁻¹ | 0.5969 s⁻¹ | 41.0 % / 67.8 % / 82.7 % | **+41.8 pp** | increasing |
| `g_c_max` | 0.7109 s⁻¹ | 0.8806 s⁻¹ | 43.4 % / 70.0 % / 78.1 % | +34.8 pp | increasing |
| `tau1` | 3.680 s | 6.849 s | 45.9 % / 72.9 % / 72.7 % | +26.9 pp | non-monotone (mid ≈ high) |
| `g1` | 0.3617 s⁻¹ | 0.6774 s⁻¹ | 52.8 % / 64.1 % / 74.6 % | +21.8 pp | increasing |

- **Choice: mean** for both τ and γ. It has the larger, monotone gap for both
  (45.3 vs 17.3 pp for τ, 41.8 vs 34.8 pp for γ), so the same aggregate type is
  used for both, as `EXPERT_SYSTEM.md` asks. Facts use `tau_c_mean` and
  `g_c_mean`.
- **Directions:** instability rises with consumer reaction time τ *and* with
  consumer price elasticity γ. The hypothesis "slow + sensitive → unstable"
  holds on training data; no rule needs flipping.
- **Interaction** (`eda_heatmap_mean.png`, unstable rate, τ tercile × γ
  tercile): high τ ∧ high γ = 98.1 % (n = 678), low τ ∧ low γ = 20.6 %
  (n = 685), i.e. 79.4 % stable. This supports R1 (class 1) strongly. R2 (class
  0) lands just under the 0.80 precision bar on these bands, so M3 may need the
  documented 0.70 fallback. That is for M3 to decide on its own support table.
- **Producer:** `tau1` is non-monotone (mid ≈ high), so `PRODUCER_SLOW` adds
  nothing over the middle band; `PRODUCER_FAST` (low `tau1`) is the only
  producer fact with a clear signal (45.9 % unstable vs 63.8 % base).

### D-05 — Plain stratified split (2026-12-15, M1)
The file has 0 exact duplicate rows and 0 duplicates of the
permutation-invariant key (producer `tau1, g1` + sorted consumer
`(tau, p, g)` triples), so it is the original, non-augmented table (REQ-P5).
The split is a plain stratified 60/20/20 (two seeded `train_test_split` calls,
seed 42): train 6,000 (3,828 unstable), val 2,000 (1,276), test 2,000 (1,276),
63.8 % unstable in every split. `data/processed/split.csv` is frozen;
`save_split` refuses to overwrite it with a different split. The grouped-split
branch is not implemented: the pipeline raises an error if key duplicates ever
appear.

### D-06 — No class re-weighting (2026-12-14, setup)
The positive class is the majority, and selection uses macro-F1, so there is
no balancing. Revisit only if the baseline's stable-class recall is very poor
on validation, and log it if changed.

### D-07 — Fact bands from training terciles (2026-12-14, setup)
LOW ≤ q₁/₃ and HIGH ≥ q₂/₃, with no fact in the middle third. This makes the
"uncertain middle interval" of REQ-E1 explicit and data-driven. The numeric
thresholds are reported in original units.

### D-08 — MLP is exactly the lab5 set-up (2026-12-15, M0)
Answers Q1 and Q3. The human requires the lab MLP set-up unchanged
(`intro_to_ai/lab5/main.ipynb`): PyTorch, `Linear(in→16) → ReLU →
Linear(16→1) → sigmoid`, `nn.BCELoss`, Adam (lr 0.001, betas 0.9/0.999),
**full-batch** training for **200 fixed epochs**, **no early stopping**, seeded
via `random`/`numpy`/`torch` with 42. This replaces the earlier spec default
(mini-batch 32, early stopping with patience 20, `BCEWithLogitsLoss`).
`MLP_AND_TUNING.md`, `PLAN.md`, `AGENTS.md`, `REPORT_OUTLINE.md` and
`HYBRID_AND_EVALUATION.md` (loss-curve figure) were updated to match. Because
training is full batch, the tuning grid defaults to width × lr (4 trials); the
batch axis is open question Q6.

### D-09 — Python 3.12 and the shared course venv (2026-12-15, M0)
The docs said Python 3.11. The course repository's `uv`-managed
`intro-to-ai/.venv` runs Python 3.12.13 with torch 2.15.0, numpy 2.5.4,
pandas 3.1.0 and scikit-learn 1.9.1, so the project uses it and
`requirements.txt` pins those versions. `pytest` and `pyarrow` were missing and
were added with `uv pip install` (the parent `pyproject.toml` is unchanged).
The installed torch wheel is a CUDA build; everything runs on CPU.

### D-10 — Dataset file (2026-12-15, M0)
Downloaded from
`https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip`
(2,418,013 bytes; contains only `Data_for_UCI_named.csv`, 2,417,871 bytes,
10,000 data rows + header). SHA-256 of the CSV:
`7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83`. M1 records
it in `outputs/logs/data_manifest.json` and asserts the full validation list.

### D-11 — MLP input list frozen at 15 features (2026-12-15, M1)
The 11 raw inputs `tau1–tau4, p2–p4, g1–g4` plus `tau_c_mean, tau_c_max,
g_c_mean, g_c_max`, in that column order (`config.mlp_inputs`). No optional
features (`p_c_max_abs`, `max_i(tau_i·g_i)`) were added. The histograms show
`p2–p4` carry almost no marginal signal, but they stay because the brief lists
them as inputs (REQ-P3). The scaler (`data/processed/scaler.joblib`) is fitted
on the 6,000 training rows only.

### D-12 — Baseline MLP frozen (2026-12-15, M2)
Lab set-up (D-08) on the 15 scaled inputs: 15→16→1, 273 parameters, seed 42,
200 full-batch epochs, runtime < 1 s on CPU. A unit test checks that
`train_mlp` gives bit-identical weights to the lab5 loop copied verbatim.
- **Validation (only):** accuracy **0.8315**, macro-F1 **0.8134**; final BCE
  train 0.3846, val 0.3912. Test predictions are written but not scored.
- **Loss logging:** both losses are evaluated at the end of each epoch, after
  the optimizer step, under `no_grad`. The lab only printed the pre-step
  training loss; logging does not change training.
- **Observation for the report and M5:** validation loss is still falling at
  epoch 200 (its minimum is the last epoch) and train ≈ val, so the baseline
  is under-trained rather than overfitted. 200 full-batch steps at lr 0.001
  are few. This is the lab set-up, kept on purpose. The lr = 0.01 trials in M5
  are expected to gain from it, which is a concrete REQ-R5 "benefit" to discuss.
- `outputs/models/baseline_mlp.pt` is frozen: `save_frozen_model` refuses to
  overwrite it with different weights. A rerun reproduced the weights, the
  loss log and all prediction files byte for byte.

### D-13 — Expert system frozen: facts, thresholds and rules R1, R2, R4 (2026-12-15, M3)
**Base features (3):** `tau_c_mean`, `g_c_mean` (mean aggregate, D-04) and
`tau1`. Thresholds are training terciles (n = 6,000), frozen in
`data/processed/fact_thresholds.json`:

| Feature | LOW ≤ | HIGH ≥ |
|---|---|---|
| `tau_c_mean` | 4.5202 s | 5.9851 s |
| `g_c_mean` | 0.4525 s⁻¹ | 0.5969 s⁻¹ |
| `tau1` | 3.6804 s | 6.8488 s |

Facts and candidate rules live in `configs/default.yaml` (`expert.facts`,
`expert.candidate_rules`). **Training support table**
(`outputs/tables/rule_support_train.csv`; base rates: unstable 0.638, stable 0.362):

| Rule | IF | THEN | Support | Precision | Lift | Decision |
|---|---|---|---|---|---|---|
| R1 | SLOW ∧ SENSITIVE | 1 | 678 (11.3 %) | 0.981 | 1.54 | accepted |
| R2 | FAST ∧ INSENSITIVE | 0 | 685 (11.4 %) | 0.794 | 2.19 | **accepted: class-0 fallback** |
| R3 | FAST ∧ PRODUCER_FAST | 0 | 679 (11.3 %) | 0.738 | 2.04 | rejected: precision |
| R4 | SLOW ∧ PRODUCER_SLOW | 1 | 688 (11.5 %) | 0.940 | 1.47 | accepted |

- **Fallback used.** No class-0 rule reaches precision 0.80. R2 is the best
  class-0 rule above 0.70 (0.794), so it is accepted under the documented
  fallback (REQ-E2 needs one rule per class). Its lift of 2.19 is the highest of
  all rules, because stable is the minority class.
- The class-1 rules clear 0.80 easily, but their lift is only ~1.5, because
  unstable is already 63.8 % of the data. The report must say this.
- **R4 despite the non-monotone `tau1`** (D-04): the criteria are the frozen
  gate, and R4 passes them. It is not redundant with R1: R4 alone (without R1)
  fires on 448 training rows at precision 0.911. R1 and R4 fire together on 240.
- **Validation** (transparency only, no changes made): R1 0.981, R2 0.828,
  R3 0.673, R4 0.954. The selection would be the same on val.
- **Expert behaviour:** train coverage 0.302 (1,811 / 6,000), accuracy on
  decided 0.893; **val coverage 0.275 (550 / 2,000), accuracy on decided
  0.911**; 0 `both_classes` on both splits.
- **`both_classes` cannot occur with this rule base:** the only class-0 rule
  needs `CONSUMERS_FAST` and both class-1 rules need `CONSUMERS_SLOW`, which
  are opposite bands of `tau_c_mean`. A unit test checks this on the frozen
  rules. In the hybrid, the expert is therefore either a firm class or
  `no_rule`.
- `rules.json` and `fact_thresholds.json` are frozen: the save functions refuse
  different contents. A rerun reproduced all expert files byte for byte.

### D-14 — Baseline hybrid built; validation sanity check (2026-12-15, M4)
`hybrid.decide(expert_pred, p, cfg.hybrid)` is a pure function of the course
policy with thresholds 0.50 / 0.80 / 0.20 read from config. Comparisons are
inclusive as specified and use raw floats. It is applied row by row to the
frozen `{split}_expert.csv` and `{split}_baseline_mlp.csv` files. Nothing is
retrained, and the same function will be reused unchanged for the tuned hybrid
in M5. `metrics.system_metrics` implements §2 (coverage, accuracy on decided
or "undefined", recall* with reviewed positives in the denominator, the
positive breakdown with a reconciliation assert, false alarms).

**Validation sanity table** (`outputs/tables/sanity_val_baseline_hybrid.csv`;
validation only, N = 2,000, 1,276 unstable):

| System | Decided | Coverage | Acc. decided | Recall* | Reviews | Unstable reviewed | Unstable missed | False alarms |
|---|---|---|---|---|---|---|---|---|
| Baseline MLP | 2000 | 1.000 | 0.832 | 0.896 | 0 | 0 | 133 | 204 |
| Expert | 550 | 0.275 | 0.911 | 0.253 | 1450 | 916 | 37 | 12 |
| Baseline hybrid | 1031 | 0.516 | 0.933 | 0.555 | 969 | 539 | 29 | 40 |

Reasons (val): agree 527, disagree 23, expert-uncertain + MLP-confident 504,
expert-uncertain + MLP-unsure 946. Decided + reviews = 2,000 for every system.

**Observation for M5 and the report:** almost all reviews (946 / 969) come from
expert-uncertain cases where the MLP is unsure. 52.6 % of validation
probabilities lie strictly inside (0.20, 0.80) (median p = 0.69). This matches
the under-trained baseline (D-12). A better-trained MLP should push more p
outside the band and cut reviews. That is the REQ-T5 question for M5.

### D-15 — Tuning: trial 3 (width 32, lr 0.01) selected and frozen (2026-12-15, M5)
4-trial lab-style grid (Q6). Every trial is re-seeded with 42 and trained full
batch for 200 epochs. Trial 0 reproduces the frozen baseline exactly: same val
macro-F1 and bit-identical weights, both asserted in the stage.
(`outputs/logs/tuning_trials.csv`, per-trial curves in `outputs/logs/tuning/`)

| Trial | Width | lr | Final train BCE | Final val BCE | Val macro-F1 | Val accuracy | Selected |
|---|---|---|---|---|---|---|---|
| 0 | 16 | 0.001 | 0.3846 | 0.3912 | 0.8134 | 0.8315 | |
| 1 | 16 | 0.01 | 0.1267 | 0.1532 | 0.9336 | 0.9390 | |
| 2 | 32 | 0.001 | 0.3556 | 0.3627 | 0.8131 | 0.8335 | |
| 3 | 32 | 0.01 | 0.0906 | 0.1250 | **0.9451** | 0.9495 | ✔ |

- **Selection:** trial 3 wins outright (0.9451 vs 0.9336 after rounding to 4
  d.p.), so no tie-break was needed. It is frozen as
  `outputs/models/tuned_mlp.pt` / `.json`, with loss curve `loss_tuned.csv`.
- **What helped (REQ-R5 benefit):** the learning rate. lr 0.01 gains about
  +0.12 macro-F1 at either width. Width alone does nothing at lr 0.001 (0.8131
  vs 0.8134). This confirms D-12: within a fixed 200 full-batch steps, the
  baseline was under-trained, not under-sized.
- **Still a limitation (REQ-R5 failure/caveat):** validation loss is at its
  minimum at epoch 200 in *every* trial, so even the winner has not converged
  under the lab's fixed-epoch protocol. The ranking reflects how far each
  configuration gets in 200 steps, not its best achievable fit.
- **Same hybrid, tuned probabilities** (validation only; test analysis is in M6):

| Validation | Baseline hybrid | Tuned hybrid |
|---|---|---|
| Decided / reviews | 1031 / 969 | 1733 / 267 |
| Accuracy on decided | 0.933 | 0.984 |
| Recall* | 0.555 | 0.878 |
| Unstable missed | 29 | 14 |
| False alarms | 40 | 13 |
| `agree` / `disagree` | 527 / 23 | 496 / 54 |
| expert-uncertain: confident / unsure | 504 / 946 | 1237 / 213 |

  The share of validation p inside (0.20, 0.80) falls from 52.6 % to 11.9 %,
  so the expert-uncertain cases are mostly accepted now. **Mixed part
  (REQ-T5):** disagreements with the rules *more than double* (23 → 54),
  because the more confident MLP now contradicts R1/R2/R4 more often. Tuning
  reduces reviews overall but creates new rule-vs-MLP conflicts.
- Determinism: a full rerun (`--stage all`) reproduced every tuned and
  baseline artefact byte for byte. The only varying field is `runtime_s` in the
  JSON and trial logs.

### D-16 — Final test evaluation; no deviations (2026-12-15, M6)
First and only scoring of the test split. Everything was frozen before this
(split, baseline MLP, rules and thresholds, hybrid policy, tuned MLP). Nothing
was changed after seeing these numbers: **no deviations**. The evaluation stage
reads prediction files only and asserts that all five systems hold the same
2,000 test `row_id`s with the same labels.

**Table 1 — test** (`outputs/tables/results_test.{csv,md}`; N = 2,000, 1,276 unstable):

| System | Decided / total | Coverage | Acc. decided | Recall* | Reviews | Unstable reviewed | Unstable missed | False alarms |
|---|---|---|---|---|---|---|---|---|
| Baseline MLP | 2000/2000 | 100.0% | 0.829 | 0.884 | 0 | 0 | 148 | 195 |
| Expert system | 598/2000 | 29.9% | 0.885 | 0.263 | 1402 | 886 | 55 | 14 |
| Baseline hybrid | 1111/2000 | 55.5% | 0.915 | 0.577 | 889 | 488 | 52 | 42 |
| Tuned MLP | 2000/2000 | 100.0% | 0.948 | 0.952 | 0 | 0 | 61 | 44 |
| Tuned hybrid | 1746/2000 | 87.3% | 0.977 | 0.871 | 254 | 138 | 26 | 14 |

Test numbers track validation closely (`results_val.md`). Every hybrid
accuracy-on-decided is within 0.02 of its validation value, so there is no sign
of selection overfitting.

**Baseline → tuned hybrid (REQ-T5)** (`hybrid_delta_test.csv`,
`hybrid_transitions_test.csv`, `hybrid_transition_counts_test.json`):
- Reviews 889 → 254 (−635). Of 889 baseline reviews, 700 become correct
  accepts and 22 become wrong accepts. 87 baseline accepts become reviews
  (26 correct, 61 incorrect).
- Correct → incorrect: **0**. Incorrect → correct: 15. Unstable missed
  52 → 26, false alarms 42 → 14.
- **Mixed part:** disagreements rise 12 → 58. The confident tuned MLP
  contradicts the rules more often. Expert-uncertain + MLP-unsure reviews fall
  877 → 196. Net, tuning cuts reviews and errors, but more of the remaining
  reviews are rule-vs-MLP conflicts. These conflicts are partly the rules' own
  errors, e.g. R2 at precision ~0.8.

**Figures:** `outputs/figures/loss_curves.png` (Figure 1, no best-epoch
marker, D-08) and `outputs/figures/outcomes_stacked.png` (Figure 2, counts,
every bar = 2,000).

**Worked cases** (`outputs/tables/worked_cases.md`, selected deterministically
from the baseline hybrid on test):
- **A, agreement:** row 16 (unstable). `CONSUMERS_SLOW` ∧
  `CONSUMERS_SENSITIVE` → R1 → 1. Baseline p = 0.954 → accept, correct. The
  tuned hybrid also accepts it.
- **B, disagreement:** row 8896 (unstable), the largest |p − 0.5| among 12
  disagreements. `CONSUMERS_FAST` ∧ `CONSUMERS_INSENSITIVE` → R2 → 0, while the
  baseline MLP says p = 0.760 → 1. Review in both hybrids (tuned p ≈ 1.000).
  Here the *rule* is wrong: the producer is slow (`tau1` = 9.7 s), consumer 4
  is slow (`tau4` = 7.5 s) and consumer 2 is sensitive (`g2` = 0.74), but the
  consumer means look fast and insensitive. This is exactly the "hidden by the
  mean" limitation of EXPERT_SYSTEM.md §6.

**Post-hoc |stab|** (`posthoc_stab_test.csv`, after freezing; `stab` is never
an input): errors sit near the stability boundary. The median |stab| of
incorrect cases is 0.012 (baseline hybrid) and 0.004 (tuned hybrid), vs
0.043 / 0.035 for correct ones. Reviewed cases fall in between
(0.021 / 0.009).

### D-17 — Notebook, generated report and submission format (2026-12-15, M7)
- **Notebook** `notebooks/grid_stability_hybrid.ipynb` is thin: it calls the
  stage functions of `gridhybrid.run` in M1→M6 order and explains each result
  in markdown. Markdown cells hold no result numbers; all numbers are printed by
  code. Each stage re-verifies its frozen artefacts (split, weights, thresholds,
  rules), so a rerun cannot silently change them. It executes in about 10 s.
- **Report** `report/report.md` is generated by `gridhybrid.report` from
  `outputs/` and `data/processed/`. Every number is interpolated from a file.
  Qualitative claims ("the hybrid is the most accurate on decided cases", "loss
  still falling at epoch 200", …) are guarded by asserts, so a changed result
  breaks generation instead of leaving stale text. The Case B explanation is
  built from the row's own values. The appendix maps every REQ-ID to a report
  section, and a test checks that the map covers every REQ in `PROJECT_BRIEF.md`.
- **Byte-identical reruns:** wall-clock `runtime_s` was the only value that
  changed between runs. A rerun that differs *only* in runtime now keeps the
  existing settings JSON and `tuning_trials.csv`.
- **Fresh-clone check:** a copy of exactly the files to be committed, plus the
  downloaded CSV, passed `pytest` (88 tests) and executed the notebook. Every
  file under `outputs/` (figures included), `data/processed/` and the report
  was byte-identical to the working copy.
- **Submission (Q4):** a zip of the repository with the markdown report and the
  executed notebook, instead of the PDF export and git tag in the original
  plan. The raw CSV is not included (git-ignored, CC BY 4.0, download link in
  the README). Created after the final commit; no tag unless asked.
- The M6 *Done when* ("regenerates from a single notebook run") is now
  satisfied.

### D-18 — Report wording corrected after an independent review (2026-12-15, M7)
Prose changes in `gridhybrid/report.py` only. No frozen artefact, prediction
file or test-set number changed, so this is **not a deviation**.
- **§1 physics:** the frequency-averaging window (a constant) and the
  reaction delay τ (a varying input) were run together as cause and effect.
  They are now two separate parameters. "The producer's swing dynamics" now
  reads "the swing dynamics of the four nodes".
- **§3.4 tuning:** the report now says why the grid has 4 configurations
  instead of the brief's suggested 8: no batch axis, because training is full
  batch (Q6).
- **Case B (corrects D-16):** the old text compared individual consumers with
  the thresholds of the consumer *means*, and presented row 8896 as the
  "hidden by the mean" limitation. Against the upper training tercile of
  individual consumer values (τ ≥ 6.790 s, γ ≥ 0.683 s⁻¹), no consumer is
  both slow and sensitive: consumer 4 is slow but insensitive, and consumer 2
  is sensitive but fast. The slow, sensitive node is the producer
  (τ1 = 9.71 s, γ1 = 0.915 s⁻¹), and no fact looks at γ1. The paragraph and
  the §6 limitation sentence are now derived from the row's values, so they
  cannot claim a pattern the row does not show.
- **Benefit and Conclusion:** the claim that the hybrid "accepts fewer
  cases … than either part alone" was false against the expert (1,111 and
  1,746 decided vs 598). Fewer missed unstable grids is now reported together
  with the unstable grids sent to review, because part of the gain is
  abstention. A new assert in `_check_claims` guards the ordering
  expert < hybrid < MLP of decided cases.

### D-19 — Weight freeze guard tolerates cross-machine float noise (2026-12-15, M7)
**Problem.** On a second machine (same Python, torch 2.15.0, numpy, pandas,
scikit-learn; same split, scaler and data SHA-256) the notebook stopped at
M2: `baseline_mlp.pt is frozen and differs from the retrained weights`.
`save_frozen_model` demanded bit-identical weights (`torch.equal`), and a
different CPU's float32 kernels round differently. Measured on that machine:
max |Δweight| = 8.9e-8 (baseline) and 1.3e-6 (tuned), max |Δp| = 1.2e-7 and
8.9e-7. Final losses were identical to every logged digit. The thread count
(1, 2, 4, 8) did not change this. A different seed moves weights by ~1e-1.
A grader re-running the notebook would almost certainly hit the same error.

**Change.** The guard now accepts a retrain if every weight is within
`mlp.freeze_atol` = 1e-4 (absolute, `rtol` = 0; in `configs/default.yaml`).
That is about 100× the noise seen and about 1000× smaller than a real change.
On a match, the frozen weights are loaded back into the model, so every
prediction is computed from exactly the frozen weights. The REQ-T2 trial-0
weight check uses the same tolerance. Trial 0 must still reproduce the
baseline's val macro-F1 exactly. Anything beyond tolerance still raises.
Tests: noise is accepted and the frozen weights win, a 2×atol shift is
refused, and a different seed is refused.

**Verified on the second machine.** The full notebook ran. In all 15
prediction files no `y_pred`, `action`, `final_label`, `reason` or fired-rule
value changed. Only `p_unstable` moved, by at most 7.7e-7, because inference
with the same weights also rounds differently on another CPU. The closest
`p` to any hybrid threshold (0.20 / 0.50 / 0.80) is 7.7e-6, about 10× that
noise, so no decision can flip. Every results table, the stacked-outcome
figure and every report number came out unchanged. Loss logs, the loss-curve
PNG, runtimes and the recorded Python patch version (3.12.15 vs 3.12.13)
differed only by noise; the committed originals were kept.

**Scope.** No frozen artefact, rule, threshold or test-set number changed,
so this is **not a deviation**. On a machine that is not the original, the
regenerated `p_unstable` values and per-epoch loss logs can differ in the
last float digits. They are not frozen results.

### D-20 — One shared figure palette: petrol / terracotta (2026-12-15, M7)
Presentation only, so this is **not a deviation**: no data, model or number
changed. The stock blue/orange gave way to one palette defined once at the top
of `plots.py` and used by all seven figures:
- **Petrol `#00809e`** = slot 1 (stable / train / correct) and **terracotta
  `#c4562f`** = slot 2 (unstable / validation / incorrect). The roles are the
  same in every figure.
- **Stone `#cfc8bd`** = review (no decision), a neutral rather than a third hue.
- **Single-hue terracotta ramp** for the unstable-rate heat maps.
- Warm charcoal inks for text, white labels inside the two fills.

Checked with the dataviz palette validator: OKLCH lightness 0.43–0.78 and
chroma ≥ 0.10 for both hues (darker teals fall below the chroma floor and read
grey), red-green CVD ΔE 15.7 (target ≥ 8), normal-vision ΔE 25.5, ≥ 3:1 against
white, and white in-fill labels ≥ 4.4:1. The ramp is monotone in lightness with
one hue; its lightest step is pale against white, acceptable for a labelled heat
map with a colour bar. Histogram fill opacity was lowered from 0.25 to 0.14, so
the class overlap reads as a light neutral instead of a muddy mix; the outlines
carry the classes. The notebook was re-executed with `CUDA_VISIBLE_DEVICES=`
so an unrelated PyTorch GPU warning (with a local path) is not saved in it.

### D-21 — Slim submission zip without README.md and DECISIONS.md (2026-12-15, M7)
The submitted zip holds `report.pdf`, the executed notebook, `src/`, `configs/`,
`requirements.txt`, `data/processed/`, `outputs/models/` and `outputs/figures/`.
`README.md`, `docs/` (this file included), `tests/` and the agent files stay in
the repository only. So that nothing in the zip points to a missing file:
- the report's §3.4 and appendix and the notebook's intro cell no longer cite
  `README.md` or this log, and the run steps and dataset URL are given in place;
- code, config and `requirements.txt` comments no longer cite decision IDs or
  spec files, and state the reason directly instead.

Report §3.4 now also says trial 0's weights match the frozen baseline "up to
float32 rounding", in line with D-19. Prose only: no number changed.

The `REQ-xx` IDs are defined in `PROJECT_BRIEF.md`, which is not in the zip, so
the report's requirement map now has a middle column that paraphrases each
requirement of the course brief. A test checks that every entry has a
description and contains no character that would break the table.

### D-22 — Notebook extended for the presentation; no-rules check added to the code (2026-12-17, after M7)
Requested by the human, who presents from the notebook. No frozen artefact, prediction file or
existing result changed, so this is **not a deviation**.
- **§0** states the problem and draws the grid and the feedback loop (`plots.plot_grid_model`).
- **§5** shows the hybrid policy as a table generated from the config (`hybrid.policy_markdown`).
- **§7** adds the post-hoc check from the paper: each hybrid next to the same MLP with the same review
  band but no rules (`run.run_rules_check` → `outputs/tables/posthoc_no_rules.csv`,
  `outputs/figures/coverage_accuracy.png`). It reads saved predictions only, was made after the final
  evaluation, and is not a sixth system. On test, accuracy on decided is 0.984 without rules vs 0.977
  for the tuned hybrid (validation: level at 0.984), so the gain comes from abstaining.
- Built on a copy that lacked D-19 to D-21, then merged with them. The two new figures use the D-20
  palette. Only the new cells were executed for the saved notebook; the older outputs are those of the
  earlier run, and cells were renumbered. The merged notebook was also run in full on another machine:
  the freeze guard (D-19) accepted the retrained weights and all results tables came out unchanged.

## Answers to open questions

### Q1
The lab implementation lies inside the src/intro-to-ai/lab5/ directory. Explore it and copy this MLP architechture inside our own project

### Q2
There are no constraints set by the instructor, so to keep it clean we can invoke files from the notebook, no problem

### Q3
Everything is inside the MLP implementation directory same as in Q1

### Q4
The deadline is till tomorrow, so i suggest we develop everything today. Submission format is not stated, but i think a zip containing source code and some markdown description will do

### Q5
Yes

### Q6
Use the 4-trial grid, lab-style: widths {16, 32} × learning rates {0.001, 0.01}, full batch, 200 fixed epochs, no early stopping. No batch-size axis (answered 2026-12-15, before M5).
