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
