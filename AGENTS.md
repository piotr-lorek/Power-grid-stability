# Contributor guide

Short guide for people and coding agents working on this repository. The design and its reasons are in
[`docs/DESIGN.md`](docs/DESIGN.md).

## Setup

Python 3.12 or newer. Only editable installs are supported, because `configs/` and `data/` live in the repository.

```bash
pip install -r requirements.txt        # pinned versions, needed to reproduce the published weights
pip install -e ".[dev,notebook]"
python -m gridhybrid.download       # writes data/raw/Data_for_UCI_named.csv (git-ignored)
```

## Commands

```bash
pytest -q                           # must pass before every commit
ruff check src tests                # must pass before every commit
gridhybrid --stage all              # whole pipeline, also writes report/report.md
gridhybrid --stage all --output-dir /tmp/rerun   # same, without touching the frozen folders
gridhybrid --stage benchmark          # 10-split benchmark into outputs/benchmark/ (not part of "all")
gridhybrid --stage benchmark-figures  # redraw the benchmark figures from the saved CSVs
jupyter nbconvert --to notebook --execute notebooks/grid_stability_hybrid.ipynb
jupyter nbconvert --to notebook --execute notebooks/symmetry_and_rules.ipynb
```

## Invariants

- **Label:** `y = 1` iff `stabf == "unstable"`. The positive class is *unstable*.
- **No leakage:** `stab`, `stabf` and `p1` are never model or rule inputs. A test asserts this.
- **One split:** stratified 60/20/20, seeded, saved once to `data/processed/split.csv` and reused by every stage.
- **Fit on train only:** the scaler, the fact thresholds and the rule acceptance use the training rows only.
- **Test set discipline:** design and tuning use train and validation. The test set fills the final tables, figures
  and worked cases. Do not change a rule, threshold or hyperparameter after looking at test results.
- **Frozen artefacts:** the split, thresholds, rules and MLP weights are written once and re-verified on
  every run. Do not overwrite them to make a rerun pass. Use `--output-dir` for experiments.
- **Fixed hybrid policy:** thresholds 0.50, 0.80 and 0.20, with inclusive comparisons. Not tuned.
- **Determinism:** every random source uses the seed from `configs/default.yaml`. A rerun gives identical tables.
- **No dropped rows:** every system is scored on the same N cases, and tables reconcile to N.

## Conventions

- Library code lives in `src/gridhybrid/`. Every seed, fraction, quantile, threshold and grid value lives in
  `configs/default.yaml`, with no magic numbers in `src/`.
- The notebooks stay thin: it calls library functions, shows tables and figures, and explains them in markdown.
- One figure per function in `plots.py`, saved to `outputs/figures/` as PNG (dpi 200).
- Output file formats are listed in [`docs/DESIGN.md`](docs/DESIGN.md). Published results under `outputs/` stay
  byte-identical unless a change is meant to alter them.
- Every number in the generated report comes from a file in `outputs/`. A qualitative sentence in the report needs
  a claim check in `src/gridhybrid/report/claims.py`.
- New behaviour comes with a unit test using hand-checked numbers. Test output stays free of warnings.
- Style: type hints, short docstrings, 120 columns.
- Commits use conventional prefixes (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `ci:`, `style:`, `chore:`)
  and a short lowercase subject.
