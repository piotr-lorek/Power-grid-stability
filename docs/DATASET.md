# Dataset card — Electrical Grid Stability Simulated Data

## Source and citation

- **Name:** Electrical Grid Stability Simulated Data (UCI ML Repository, id 471,
  donated 15 Nov 2018)
- **Creator:** Vadim Arzamasov (KIT)
- **DOI:** 10.24432/C5PG66 — https://archive.ics.uci.edu/dataset/471
- **File:** `Data_for_UCI_named.csv` (~2.3 MB, inside the UCI zip)
- **License:** CC BY 4.0 (attribution required)
- **Download:** `python -m gridhybrid.download` fetches the zip, checks its
  size and the SHA-256 of the CSV, and writes `data/raw/Data_for_UCI_named.csv`.
  The project uses this CSV rather than `ucimlrepo`, so the exact file and its
  SHA-256 are recorded.

Citation:

> Arzamasov, V. (2018). *Electrical Grid Stability Simulated Data* [Dataset].
> UCI Machine Learning Repository. https://doi.org/10.24432/C5PG66

Background papers (the physics and the motivation for the rules):

- Arzamasov, V., Böhm, K., Jochem, P. (2018). *Towards Concise Models of Grid
  Stability.* IEEE SmartGridComm 2018, pp. 1–6.
  https://doi.org/10.1109/SmartGridComm.2018.8587498 (the paper behind the
  dataset)
- Schäfer, B., Grabow, C., Auer, S., Kurths, J., Witthaut, D., Timme, M.
  (2016). *Taming instabilities in power grid networks by decentralized
  control.* Eur. Phys. J. Special Topics 225(3), 569–582.
  https://doi.org/10.1140/epjst/e2015-50136-y (arXiv:1508.02217): the
  methodology the simulation follows

## What one row is

One row is **one simulated configuration of a 4-node star grid**: one producer
(node 1) at the centre and three consumers (nodes 2–4), all running Decentral
Smart Grid Control (DSGC). A linear (local) stability analysis was run for each
configuration. There is no time axis, so the rows are independent simulation
draws.

Constants fixed across all rows: averaging time **2 s**, coupling strength
**8 s⁻²** and damping **0.1 s⁻¹**.

## Columns

| Column | Meaning | Units | Range / note | Use |
|---|---|---|---|---|
| `tau1` | Reaction time of the producer | s | [0.5, 10] | input |
| `tau2–tau4` | Reaction time of consumers 2–4 | s | [0.5, 10] | input |
| `p1` | Nominal power of the producer (positive) | s⁻² | `p1 = abs(p2+p3+p4)` | **excluded** (deterministic function of p2–p4) |
| `p2–p4` | Nominal power of consumers (negative = consumed) | s⁻² | consumers in [−2, −0.5] | input |
| `g1` | Price-elasticity coefficient γ of the producer | s⁻¹ | [0.05, 1] | input |
| `g2–g4` | Price-elasticity coefficient γ of consumers | s⁻¹ | [0.05, 1] | input |
| `stab` | Maximal real part of the characteristic equation root | — | > 0 ⇒ linearly unstable | **excluded** (label leak) |
| `stabf` | `stable` / `unstable` | — | categorical | **label source** |

Powers are in s⁻² because the swing-equation model is normalised by inertia.
The project reports units in this form, not in MW.

## Size and balance

- 10,000 rows, no missing values.
- The class balance is commonly reported as about **63.8 % unstable /
  36.2 % stable** (≈ 6,380 / 3,620). The loader checks the row count, and the
  class balance of the file can be compared with these figures. The *positive*
  class (unstable) is the majority, which affects how recall* and the "missed
  unstable" count read.

## Physics in one paragraph

In DSGC, each participant measures the local grid frequency. A frequency drop
signals scarcity, so the electricity price is coupled to the frequency
deviation, averaged over a time window. Each participant then adapts its power
in response. γ (`g`) sets how strongly it responds to price (elasticity), and τ
(`tau`) is the delay before it reacts. Together with the swing-equation
generator model, this creates a **delayed feedback loop**. Delayed feedback with
a strong gain is the classic recipe for oscillatory instability. That gives the
project's starting hypothesis: **slow reaction (large τ) combined with high
sensitivity (large γ) pushes a configuration towards instability.** The
project tests the direction of each effect on training data and does not
assume it.

## Leakage and data traps

1. **`stab` encodes the label.** `stabf == "unstable"` ⇔ `stab > 0`, so `stab`
   is dropped before anything else. It is used only after everything is frozen,
   to analyse failures, for example whether the hybrid's errors lie near
   `stab ≈ 0`. It is never a feature.
2. **`p1` is redundant.** It is exactly minus the sum of the consumer powers,
   so only `p2–p4` are inputs.
3. **Symmetry-augmented copies.** The three consumers are interchangeable, so
   permuting (τ, p, γ) across nodes 2–4 gives a physically identical grid. Some
   redistributed versions (e.g. a 60,000-row copy on Kaggle) contain all 3! = 6
   permutations of every row. If the same grid appears in train and test, the
   test score is inflated. The project uses the original 10,000-row UCI file.
   As a defensive check, the loader builds a permutation-invariant key
   (producer values plus the sorted list of consumer (τ, p, γ) triples) and
   fails if it is not unique.
4. **Exact duplicates.** The loader counts them as well. None are present.

## Exploratory analysis

Everything below is computed on the training split only:

- Class counts per split.
- Histograms of every input by class.
- Training class rate in bins of `tau_c_mean`, `tau_c_max`, `g_c_mean`,
  `g_c_max`, `tau1` and `g1`. These derived features are defined in
  [`DESIGN.md`](DESIGN.md). The rates give the direction of each effect.
- A 2-D heat map of the unstable rate over (`tau_c_*` tercile × `g_c_*`
  tercile), the main evidence for the rules.
