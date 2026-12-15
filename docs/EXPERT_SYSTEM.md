# Expert system spec (milestone M3)

Covers REQ-E1…E5 and REQ-P6. Code: `src/gridhybrid/expert/facts.py`,
`rules.py`, `engine.py`.

## Design principles

- Rules are **data, not if/else spaghetti**. A `Rule` is a dataclass with
  `id`, `conditions` (fact names, all ANDed), `conclusion ∈ {0, 1}` and a
  human-readable `description`. The engine is generic. This lets the report's
  rule list be *generated* from code (`rules_to_markdown()`).
- Facts and thresholds use **original units** (s, s⁻¹), never scaled values.
- All design choices are made on the **training split only**. Validation
  statistics are reported for transparency but do not drive changes. If a
  change is made after looking at validation, log it in `DECISIONS.md`. Test
  is never used.
- Keep it small: **2–3 base features** (REQ-E1), **2–5 rules**, and at
  least one rule per class (REQ-E2).

## 1. Facts (`facts.py`)

Thresholds are **training-set terciles**, i.e. the q₁/₃ and q₂/₃ quantiles,
fitted once and saved to `data/processed/fact_thresholds.json` in original
units. Each feature gets three bands. The middle band deliberately produces
**no fact**, so that a firm decision is not forced where the data are mixed
(REQ-E1).

| Fact | Definition (original units) | Physical reading |
|---|---|---|
| `CONSUMERS_SLOW` | `tau_c_mean ≥ q₂/₃(tau_c_mean)` | consumers react late |
| `CONSUMERS_FAST` | `tau_c_mean ≤ q₁/₃(tau_c_mean)` | consumers react quickly |
| `CONSUMERS_SENSITIVE` | `g_c_mean ≥ q₂/₃(g_c_mean)` | strong price response |
| `CONSUMERS_INSENSITIVE` | `g_c_mean ≤ q₁/₃(g_c_mean)` | weak price response |
| `PRODUCER_SLOW` / `PRODUCER_FAST` | the same rule on `tau1` | optional, only if EDA supports it |

**Mean vs max:** the brief allows the mean *or* the maximum consumer reaction
time. In EDA, compare the unstable rate across terciles of `tau_c_mean` and
`tau_c_max` (likewise for `g`). Pick the one with the larger, monotone
difference between the bottom and top terciles. Log the choice (D-04). Use
the same aggregate type for τ and γ unless the evidence clearly says
otherwise.

**Direction test (REQ-P6):** the hypothesis is that slow + sensitive leads to
unstable. Before writing rules, show on training data that the unstable rate
rises with `tau_c_*`, and check whether it rises or falls with `g_c_*`. If a
direction comes out opposite to the hypothesis, **follow the data**, flip
the rule and say so in the report. That is a finding, not a failure.

Write the actual threshold numbers (in s and s⁻¹) into the report.

## 2. Candidate rules (`rules.py`)

Starting set, to be confirmed or edited using the training support table:

| ID | IF | THEN | Rationale |
|---|---|---|---|
| R1 | `CONSUMERS_SLOW` ∧ `CONSUMERS_SENSITIVE` | 1 (unstable) | delayed, strong feedback (the brief's suggested rule) |
| R2 | `CONSUMERS_FAST` ∧ `CONSUMERS_INSENSITIVE` | 0 (stable) | quick, gentle feedback |
| R3 | `CONSUMERS_FAST` ∧ `PRODUCER_FAST` | 0 (stable) | candidate, keep only if it passes the criteria |
| R4 | `CONSUMERS_SLOW` ∧ `PRODUCER_SLOW` | 1 (unstable) | candidate, keep only if it passes the criteria |

### Acceptance criteria (computed on train, then frozen)
For each candidate, compute:
- `support` = number of training rows where it fires (and % of train),
- `precision` = share of those rows whose true class equals the conclusion,
- `lift` = precision / base rate of that class in train.

Keep a rule if **precision ≥ 0.80** and **support ≥ 2 % of train
(≥ 120 rows)**. Because unstable is the ~64 % majority, also report the lift.
A class-1 rule at 0.80 precision is only a modest lift, so say so. If no
class-0 rule passes, relax to the best class-0 rule with precision ≥ 0.70, and
log the decision. REQ-E2 requires at least one rule per class.

Save the table to `outputs/tables/rule_support_train.csv` (and a validation
version for transparency). It goes into the report.

## 3. Working memory and inference (`engine.py`)

For each row:

1. **Insert** the observed values (the 15 features in original units) into a
   working-memory dict.
2. **Derive** facts using the frozen thresholds, adding `fact_name: True/False`.
3. **Match** every rule. A rule fires if all its conditions are true. Collect
   `(rule_id, conclusion)` for every fired rule. Do not stop at the first match.
4. **Resolve conflicts** (REQ-E4):

| Fired rules | Output | `conflict` |
|---|---|---|
| none | `uncertain` | `no_rule` |
| all conclude the same class c | `c` | `none` |
| both classes concluded | `uncertain` | `both_classes` |

5. **Record** (REQ-E5) the output, `fired_rules` (sorted, `;`-joined), the
   conflict status and every fact value. See the output contract in
   `AGENTS.md`.

The engine also exposes `explain(row_id) -> str`. It returns a readable trace
(values → facts → fired rules → conclusion) used for the worked cases.

## 4. Freeze

After M3, `fact_thresholds.json` and the rule list (`outputs/models/rules.json`)
are frozen. The baseline and tuned hybrids must read the **same** expert
predictions file.

## 5. Tests (tests/test_expert.py)

- A hand-built row that satisfies only R1 → `1`, `none`.
- A row that satisfies nothing → `uncertain`, `no_rule`.
- A row that fires one class-0 and one class-1 rule → `uncertain`,
  `both_classes`. Build this with a temporary test rule base if the real rules
  can't overlap. Note that facts like SLOW and FAST are mutually exclusive, so
  check in the report whether `both_classes` can occur with the real rules at
  all.
- Thresholds are fitted on train only. Changing a test row's value does not
  change the thresholds.
- `rules_to_markdown()` output contains every rule ID.

## 6. Things worth discussing in the report

- **Coverage vs precision trade-off:** tercile bands make the rules decide on
  only a fraction of cases. Most rows will be `uncertain` (`no_rule`), and the
  hybrid then relies on MLP confidence.
- What the rules cannot express: interactions between individual consumers
  (e.g. one very slow, very sensitive consumer hidden by the mean). This is
  why max vs mean matters, and why the MLP outperforms.
- A training case that is a "false alarm" (rule says 1, truth 0): what do its
  other features look like?
