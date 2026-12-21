# Grid stability: MLP + expert-rule hybrid

[![CI](https://github.com/piotr-lorek/Power-grid-stability/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-lorek/Power-grid-stability/actions/workflows/ci.yml)

Classify a simulated four-node smart grid running Decentral Smart Grid Control (DSGC) as **unstable** (class 1) or
stable (class 0), and compare four ways of doing it on the same held-out cases:

1. **Baseline MLP:** a one-hidden-layer perceptron returning P(unstable).
2. **Expert system:** IF-THEN rules over named physical facts, returning `0`, `1` or `uncertain` and the IDs of the
   rules that fired.
3. **Hybrid:** MLP and rules combined with a fixed policy that either accepts a label or sends the case to review.
4. **Tuned MLP and its hybrid:** a grid search on validation data, then the tuned MLP alone and inside the same
   hybrid.

The question: what changes in coverage, accuracy on decided cases, recall of unstable grids and number of reviews
when a learned model is combined with physically motivated rules? Built for the course *Introduction to Artificial
Intelligence* at AGH Kraków.

## Results

Test set, 2,000 grids (1,276 unstable). Recall\* counts unstable grids accepted as unstable, with reviewed ones kept
in the denominator.

| System | Decided / total | Coverage | Acc. decided | Recall* | Reviews | Unstable missed | False alarms |
|---|---|---|---|---|---|---|---|
| Baseline MLP | 2000/2000 | 100.0% | 0.829 | 0.884 | 0 | 148 | 195 |
| Expert system | 598/2000 | 29.9% | 0.885 | 0.263 | 1402 | 55 | 14 |
| Baseline hybrid | 1111/2000 | 55.5% | 0.915 | 0.577 | 889 | 52 | 42 |
| Tuned MLP | 2000/2000 | 100.0% | 0.948 | 0.952 | 0 | 61 | 44 |
| Tuned hybrid | 1746/2000 | 87.3% | 0.977 | 0.871 | 254 | 26 | 14 |

Two findings:

- **Tuning matters most.** Raising the learning rate from 0.001 to 0.01 cuts the hybrid's reviews from 889 to 254
  and its errors with them.
- **The accuracy gain of the hybrid comes from abstaining, not from the rules.** The same MLP with the same review
  band and no rules is more accurate on the cases it decides (0.984 vs 0.977 for the tuned model, 0.959 vs 0.915 for
  the baseline). On validation the tuned systems are level. The rules add a readable reason for each decision and a
  flag when they contradict the MLP. See the post-hoc table in [`report/report.md`](report/report.md).

## Dataset

UCI *Electrical Grid Stability Simulated Data* (Arzamasov, 2018), DOI
[10.24432/C5PG66](https://doi.org/10.24432/C5PG66), licence CC BY 4.0. It has 10,000 simulated grids, each with
reaction times `tau1–tau4`, nominal powers `p1–p4` and price-elasticity coefficients `g1–g4`. See
[`docs/DATASET.md`](docs/DATASET.md). The data are not committed; the download command below fetches them.

## Setup and run

Python 3.12 or newer. Only editable installs are supported, because `configs/` and `data/` live in the repository.

```bash
git clone <repository-url> && cd <repository>
pip install -r requirements.txt        # pinned versions; see the note below
pip install -e ".[dev,notebook]"       # drop the extras if you only want to run the pipeline
python -m gridhybrid.download          # writes data/raw/Data_for_UCI_named.csv
pytest -q
gridhybrid --stage all                 # whole pipeline; also writes report/report.md
jupyter nbconvert --to notebook --execute notebooks/grid_stability_hybrid.ipynb \
  --output grid_stability_hybrid.executed.ipynb
```

The pins in `requirements.txt` are needed to reproduce the published weights: other library versions retrain slightly
different weights, and the pipeline then stops at the frozen-weights check. With other versions, use
`gridhybrid --stage all --output-dir <dir>` to rerun into a fresh folder.

The split, fact thresholds, rules and MLP weights are frozen: the pipeline checks them and never overwrites them.
The scaler, feature table, tables, figures, logs and report are regenerated in place. On another machine some of these
(the settings JSON, the torch version line in the report, PNG bytes) can differ slightly in `git status`, so
`gridhybrid --stage all --output-dir <dir>` leaves the tree untouched. A PyTorch CPU build is enough; the full run takes
about 10 s. On a CPU-only machine, install the CPU build of torch first, as described at the top of `requirements.txt`.

## Layout

```
├── configs/default.yaml      # every seed, fraction, threshold and grid value
├── data/
│   ├── raw/                  # Data_for_UCI_named.csv (git-ignored)
│   └── processed/            # split indices, fitted scaler, feature table, fact thresholds
├── src/gridhybrid/
│   ├── config.py  data.py  features.py  eda.py  run.py  download.py
│   ├── mlp.py  train.py  tuning.py
│   ├── expert/               # facts.py  rules.py  engine.py
│   ├── hybrid.py  metrics.py  plots.py  trace.py
│   └── report/               # generates report/report.md from outputs/
├── notebooks/grid_stability_hybrid.ipynb
├── outputs/                  # predictions, logs, frozen models, tables, figures
├── report/report.md          # generated report
├── tests/
└── docs/                     # DESIGN.md, DATASET.md
```

## Documentation

| File | Content |
|---|---|
| [`docs/DESIGN.md`](docs/DESIGN.md) | Data and split, leakage guards, models, rules, hybrid policy, metrics, output formats |
| [`docs/DATASET.md`](docs/DATASET.md) | Dataset card, physics background and leakage traps |
| [`report/report.md`](report/report.md) | Generated report with all results |
| [`AGENTS.md`](AGENTS.md) | Contributor guide |

## Licence and credit

Code: MIT, see [`LICENSE`](LICENSE). The dataset is by Vadim Arzamasov, CC BY 4.0, from the UCI Machine Learning
Repository.
