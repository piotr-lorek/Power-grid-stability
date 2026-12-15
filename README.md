# Grid stability: MLP + expert system hybrid

Individual project **11 of 15** for *Introduction to Artificial Intelligence*
(AGH Kraków, Faculty of Physics & Applied Computer Science, Rohit Salgotra).

We predict whether a simulated four-node smart grid running Decentral Smart
Grid Control (DSGC) is **linearly unstable** (class 1) or stable (class 0). Then
we compare four AI approaches on the same held-out cases:

1. **Baseline MLP**: the lab multilayer perceptron, returning P(unstable).
2. **Expert system**: IF-THEN production rules over named physical facts,
   returning `0`, `1` or `uncertain`, with the IDs of the rules that fired.
3. **Hybrid**: MLP + rules combined with the fixed lab decision policy
   (accept / send to review).
4. **Tuning**: grid search over the MLP on validation data, then the tuned MLP
   alone and inside the *same* hybrid.

**Research question:** What changes in coverage, accuracy on decided cases,
recall of unstable grids and number of reviews when we combine a learned model
with physically motivated rules? Does tuning the MLP change how often the
hybrid needs a human?

## Dataset

UCI *Electrical Grid Stability Simulated Data* (Arzamasov, 2018),
DOI [10.24432/C5PG66](https://doi.org/10.24432/C5PG66), CC BY 4.0.
It has 10,000 simulated grids, each with reaction times `tau1–tau4`, nominal
powers `p1–p4` and price-elasticity coefficients `g1–g4`. See
[`docs/DATASET.md`](docs/DATASET.md).

## Repository layout

The project lives in the folder `Power grid stability/` (note the spaces: quote
the path in shell commands), inside the course repository
`intro-to-ai/src/intro_to_ai/`. It is self-contained: the library is the
`gridhybrid` package under its own `src/`, not part of `intro_to_ai`.

```
Power grid stability/
├── AGENTS.md                 # rules for the coding agent (read first)
├── CLAUDE.md                 # imports AGENTS.md for Claude Code
├── README.md
├── requirements.txt          # pinned to the shared intro-to-ai .venv
├── pytest.ini                # puts src/ on the path for tests
├── configs/default.yaml      # every seed, fraction, threshold and grid lives here
├── data/
│   ├── raw/                  # Data_for_UCI_named.csv (git-ignored)
│   └── processed/            # split indices, fitted scaler, feature table
├── src/gridhybrid/
│   ├── config.py   data.py   features.py   eda.py   run.py
│   ├── mlp.py      train.py  tuning.py
│   ├── expert/     facts.py  rules.py  engine.py
│   ├── hybrid.py   metrics.py  plots.py  trace.py   report.py
├── notebooks/grid_stability_hybrid.ipynb   # the graded, runnable notebook
├── outputs/
│   ├── predictions/          # per-system, per-split CSVs
│   ├── logs/                 # loss-by-epoch, tuning trials
│   ├── models/               # frozen MLP weights, rules
│   ├── tables/               # the five-row results table
│   └── figures/              # loss curves, stacked bar
├── report/report.md          # short report
├── tests/
└── docs/                     # specs: read these before coding
```

The MLP is the lab5 model (`intro_to_ai/lab5/main.ipynb`) reused unchanged.

## Quickstart

Python 3.12. The project uses the course repository's shared virtual
environment (`intro-to-ai/.venv`, managed by `uv`).

```bash
cd "intro-to-ai/src/intro_to_ai/Power grid stability"
source ../../../.venv/bin/activate
uv pip install -r requirements.txt     # or: pip install -r requirements.txt
# download the zip from UCI (dataset 471) and put the CSV here:
#   https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip
#   -> data/raw/Data_for_UCI_named.csv
pytest -q
jupyter nbconvert --to notebook --execute notebooks/grid_stability_hybrid.ipynb \
  --output grid_stability_hybrid.executed.ipynb
```

## Results and report

- **Notebook:** `notebooks/grid_stability_hybrid.ipynb` runs every stage top to
  bottom (about 10 s on CPU) and explains each result.
- **Report:** `report/report.md` is generated from `outputs/` (no hand-typed
  numbers). Table 1 is in `outputs/tables/results_test.md`, the figures are in
  `outputs/figures/`.
- **CLI mirror:** `python -m gridhybrid.run --stage all` (run with
  `PYTHONPATH=src`).

## Documentation map

| File | What it fixes |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Working rules, invariants and commands for the coding agent |
| [`docs/PROJECT_BRIEF.md`](docs/PROJECT_BRIEF.md) | The assignment as numbered requirements (`REQ-xx`) |
| [`docs/PLAN.md`](docs/PLAN.md) | Milestones, tasks and definition of done, with progress checkboxes |
| [`docs/DATASET.md`](docs/DATASET.md) | Dataset card, physics background and leakage traps |
| [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md) | Row definition, label, split, preprocessing and derived features |
| [`docs/MLP_AND_TUNING.md`](docs/MLP_AND_TUNING.md) | Baseline MLP spec, training protocol and grid search |
| [`docs/EXPERT_SYSTEM.md`](docs/EXPERT_SYSTEM.md) | Facts, rules, working memory and conflict resolution |
| [`docs/HYBRID_AND_EVALUATION.md`](docs/HYBRID_AND_EVALUATION.md) | Hybrid policy, metrics, results table, figures and worked cases |
| [`docs/REPORT_OUTLINE.md`](docs/REPORT_OUTLINE.md) | Report skeleton mapped to the requirements |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Decision log and open questions |

## Status

See the checkboxes in [`docs/PLAN.md`](docs/PLAN.md).
