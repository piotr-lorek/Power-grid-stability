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
| Q6 | The lab MLP trains full batch, so the brief's batch-size axis {32, 64} has no meaning. Keep a 4-trial grid (width × lr), or add a mini-batch axis as a documented departure from the lab? | 4-trial grid, full batch (D-08) | M5 |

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

### D-04 — Mean vs max aggregate and effect directions (pending, M1)
_To be filled from EDA:_ the unstable rate by tercile for `tau_c_mean`,
`tau_c_max`, `g_c_mean` and `g_c_max`, the chosen aggregate, and whether γ
increases or decreases instability.

### D-05 — Split type (pending, M1)
_To be filled:_ the result of the permutation-key uniqueness check. Plain
stratified split if unique, grouped split otherwise.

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
_Open._ Default until answered: 4-trial grid (width × lr), full batch.
