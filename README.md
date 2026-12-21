# Grid stability: symmetry, rules and a hybrid classifier

[![CI](https://github.com/piotr-lorek/Power-grid-stability/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-lorek/Power-grid-stability/actions/workflows/ci.yml)

A small smart grid with one producer and three consumers is simulated under Decentral Smart Grid Control: every
participant adjusts its power to the grid frequency after its own reaction delay. If the reactions come late and strong,
the grid starts to oscillate and becomes unstable. The task is to classify 10,000 simulated configurations as unstable
or stable from their delays, powers and price elasticities. This repository compares MLPs, a symmetric network, plain
baselines and IF-THEN expert rules, alone and in a hybrid that may send a case to review.

## Finding

**Compared with an equally trained plain MLP, using the consumer symmetry cuts errors by 43 % on average** (95.5 % to
97.4 % test accuracy, better on all 10 splits). The three consumers are interchangeable, so the answer must not change
when they are reordered, and the symmetric network has this built in. Over the tuned course-protocol MLP (94.3 %) the
full gain is 3.1 points: about 1.2 come from better training, size and inputs (this step also changes the 15 features to
the 11 raw columns), and 1.9 from the symmetry. Training the plain MLP on reordered copies of the data gets close
(97.0 %; the symmetric net is ahead on 8 of 10 splits), so the credit goes to using the symmetry, not to one
architecture.
**The rules add readability, not accuracy:** at equal coverage no hybrid beats its own model on average, and a rule
gives a reason only where it fires (about 30 % of the cases for the original rules).

![Test accuracy per model](outputs/figures/bench_model_comparison.png)

![Accuracy on the most confident cases](outputs/figures/bench_risk_coverage.png)

### Benchmark

Ten new stratified 60/20/20 splits (seeds 43 to 52); every model is refitted on each split's training rows and scored
on its test rows (2,000 grids). Mean ± sd over splits. Full tables:
[`outputs/benchmark/summary.md`](outputs/benchmark/summary.md).

| model | accuracy | macro-F1 | ROC AUC | unstable missed | false alarms |
|---|---|---|---|---|---|
| Logistic regression | 0.8099 ± 0.0083 | 0.7907 ± 0.0096 | 0.8847 ± 0.0066 | 163.1 ± 7.9 | 217.0 ± 12.9 |
| Gradient boosting | 0.9404 ± 0.0053 | 0.9350 ± 0.0058 | 0.9878 ± 0.0017 | 48.2 ± 7.1 | 71.0 ± 7.2 |
| Course MLP | 0.8153 ± 0.0113 | 0.7974 ± 0.0133 | 0.8899 ± 0.0077 | 164.8 ± 16.8 | 204.7 ± 23.2 |
| Tuned MLP | 0.9434 ± 0.0080 | 0.9386 ± 0.0087 | 0.9881 ± 0.0026 | 53.3 ± 9.1 | 59.9 ± 10.6 |
| Plain MLP, same training | 0.9551 ± 0.0061 | 0.9514 ± 0.0066 | 0.9922 ± 0.0020 | 44.4 ± 11.4 | 45.4 ± 7.8 |
| MLP on reordered copies | 0.9700 ± 0.0050 | 0.9676 ± 0.0053 | 0.9966 ± 0.0009 | 31.9 ± 8.7 | 28.0 ± 7.3 |
| Symmetric net | 0.9743 ± 0.0043 | 0.9722 ± 0.0046 | 0.9974 ± 0.0008 | 26.6 ± 11.1 | 24.8 ± 8.5 |

### Original five systems

The course study on one split (seed 42, 2,000 test grids, 1,276 unstable). Recall\* counts unstable grids accepted as
unstable, with reviewed ones kept in the denominator.

| System | Decided / total | Coverage | Acc. decided | Recall* | Reviews | Unstable reviewed | Unstable missed | False alarms |
|---|---|---|---|---|---|---|---|---|
| Baseline MLP | 2000/2000 | 100.0% | 0.829 | 0.884 | 0 | 0 | 148 | 195 |
| Expert system | 598/2000 | 29.9% | 0.885 | 0.263 | 1402 | 886 | 55 | 14 |
| Baseline hybrid | 1111/2000 | 55.5% | 0.915 | 0.577 | 889 | 488 | 52 | 42 |
| Tuned MLP | 2000/2000 | 100.0% | 0.948 | 0.952 | 0 | 0 | 61 | 44 |
| Tuned hybrid | 1746/2000 | 87.3% | 0.977 | 0.871 | 254 | 138 | 26 | 14 |

Tuning matters most here: raising the learning rate from 0.001 to 0.01 cuts the hybrid's reviews from 889 to 254. The
hybrid's gain on decided cases comes from abstaining: the same MLP with the same review band and no rules is more
accurate on the cases it decides (0.984 vs 0.977 for the tuned model). Details in
[`report/report.md`](report/report.md).

## How it works

![The four-node star grid](outputs/figures/grid_model.png)

- **Models:** the course MLP (`Linear-ReLU-Linear-sigmoid`, full batch, 200 epochs), the tuned MLP, a plain MLP with the
  symmetric net's training (the control), the symmetric net, the plain MLP trained on reordered copies, logistic
  regression and gradient boosting.
- **Rules:** facts from training terciles (slow or fast consumers, sensitive or insensitive consumers, slow or fast
  producer) feed IF-THEN rules that answer `0`, `1` or `uncertain` and name the rule that fired (where none fires, the
  hybrid accepts a confident MLP label without a rule-based reason). A second rule cuts the delay-gain sum of tau times
  gamma.
- **Hybrid:** a fixed policy accepts a label when rules and MLP agree or when the rules are silent and the MLP is
  confident (probability at least 0.80 or at most 0.20), and sends everything else to review.
- **Discipline:** `stab`, `stabf` and `p1` are never inputs; scalers, thresholds and rules are fitted on training rows
  only; every run is seeded.

Design and reasons: [`docs/DESIGN.md`](docs/DESIGN.md).

## Quickstart

Python 3.12 or newer. Only editable installs are supported, because `configs/` and `data/` live in the repository.

```bash
git clone https://github.com/piotr-lorek/Power-grid-stability.git && cd Power-grid-stability
pip install -r requirements.txt        # pinned versions, see the note below
pip install -e ".[dev,notebook]"       # drop the extras if you only want to run the pipeline
python -m gridhybrid.download          # writes data/raw/Data_for_UCI_named.csv
pytest -q
gridhybrid --stage all                 # original pipeline; also writes report/report.md
gridhybrid --stage benchmark           # 10-split benchmark, writes outputs/benchmark/ (not part of "all")
gridhybrid --stage benchmark-figures   # redraw the benchmark figures from the saved CSVs, no retraining
```

`--output-dir DIR` writes processed data, outputs, figures and report to `DIR` and leaves the repository untouched. Use
it with other library versions: the pins in `requirements.txt` reproduce the published weights, and other versions
stop at the frozen-weights check. If a claim of the generated report no longer holds for your results, `--stage all`
still writes every table and figure, skips `report.md` and says which claim failed (a warning with `--output-dir`, an
error without it). The full original run takes about 10 s on a CPU. On a CPU-only machine install the CPU build of
torch first, as described at the top of `requirements.txt`.

Two notebooks run top to bottom: `notebooks/grid_stability_hybrid.ipynb` (the original study) and
`notebooks/symmetry_and_rules.ipynb` (symmetry, rules and the benchmark analysis).

```bash
jupyter nbconvert --to notebook --execute notebooks/grid_stability_hybrid.ipynb --output grid_stability_hybrid.executed.ipynb
```

## Layout

```
├── configs/default.yaml      # every seed, fraction, threshold and grid value
├── data/                     # raw (git-ignored), processed: split, scaler, fact thresholds
├── src/gridhybrid/
│   ├── data.py  features.py  eda.py  run.py  download.py
│   ├── mlp.py  train.py  tuning.py  symmetric.py  delay_gain.py
│   ├── expert/               # facts, rules, engine
│   ├── hybrid.py  metrics.py  benchmark.py  plots.py  benchmark_plots.py  trace.py
│   └── report/               # generates report/report.md from outputs/
├── notebooks/                # the original study and the symmetry/benchmark analysis
├── outputs/                  # predictions, logs, frozen models, tables, figures, benchmark/
├── report/report.md          # generated report
├── tests/
└── docs/                     # DESIGN.md, DATASET.md
```

## Limitations

- The symmetric design and the tuned settings were chosen on the published seed-42 split, and its test scores were
  seen while the symmetric design was explored; that is why the benchmark leaves seed 42 out. "No change after the
  test set was scored" holds only for the original five systems. The 10 benchmark splits redraw the same 10,000 rows,
  so they are not independent of each other and not a fully independent confirmation. The sd understates the
  uncertainty about new data.
- The plain control has 4,993 parameters against 8,897 for the symmetric net, and its settings were chosen for the
  symmetric net, not tuned for it. The MLP on reordered copies has the same 4,993 parameters and reaches 97.0 %, which
  supports reading the gain as an effect of the symmetry.
- The data are simulated with fixed constants, for a four-node star only.
- The original five systems use one seed, and even the tuned MLP has not converged after the fixed 200 epochs.

## Data and references

- Arzamasov, V. (2018). *Electrical Grid Stability Simulated Data* [Dataset]. UCI Machine Learning Repository.
  [doi:10.24432/C5PG66](https://doi.org/10.24432/C5PG66). CC BY 4.0. Dataset card: [`docs/DATASET.md`](docs/DATASET.md).
- Arzamasov, V., Böhm, K., Jochem, P. (2018). *Towards Concise Models of Grid Stability.* IEEE SmartGridComm,
  pp. 1-6. [doi:10.1109/SmartGridComm.2018.8587498](https://doi.org/10.1109/SmartGridComm.2018.8587498)
- Schäfer, B., Grabow, C., Auer, S., Kurths, J., Witthaut, D., Timme, M. (2016). *Taming instabilities in power grid
  networks by decentralized control.* Eur. Phys. J. Special Topics 225(3), 569-582.
  [doi:10.1140/epjst/e2015-50136-y](https://doi.org/10.1140/epjst/e2015-50136-y)

## Licence and credit

Code: MIT, see [`LICENSE`](LICENSE). The dataset is by Vadim Arzamasov, CC BY 4.0. The project began as coursework for
*Introduction to Artificial Intelligence* at AGH Kraków. AI coding agents (Claude) were used in development.
