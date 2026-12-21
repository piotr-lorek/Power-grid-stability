"""The extended study of the report: the multi-seed benchmark in ``outputs/benchmark/``.

Everything is read from ``summary.csv``. If that file is missing the section is left out and the
report says which command creates it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from gridhybrid.config import Config
from gridhybrid.report.fmt import md_table

BENCH_COMMAND = "gridhybrid --stage benchmark"
SYM, TUNED, AUG = "symmetric_net", "tuned_mlp", "augmented_mlp"
HYBRID_SUBJECTS = tuple(f"{m}/{r}: hybrid vs model alone at the same coverage"
                        for m in (TUNED, SYM) for r in ("original", "delay_gain"))
MODEL_LABELS = {"logistic_regression": "Logistic regression", "hist_gradient_boosting": "Gradient boosting",
                "course_mlp": "Course MLP", TUNED: "Tuned MLP", AUG: "MLP on reordered copies",
                SYM: "Symmetric net"}
CLOSE = 0.01  # "almost as far" means within one accuracy point


@dataclass
class Benchmark:
    summary: pd.DataFrame
    figures: list[str]  # benchmark figures that exist, as file names

    def row(self, section: str, subject: str, metric: str) -> pd.Series:
        s = self.summary
        hit = s[(s["section"] == section) & (s["subject"] == subject) & (s["metric"] == metric)]
        if hit.empty:
            raise AssertionError(f"outputs/benchmark/summary.csv has no row {section}/{subject}/{metric}")
        return hit.iloc[0]

    def acc(self, model: str) -> float:
        return float(self.row("models", model, "accuracy")["mean"])

    @property
    def n_splits(self) -> int:
        return int(self.row("models", SYM, "accuracy")["n"])

    @property
    def error_reduction(self) -> float:
        """Share of the tuned MLP's test errors that the symmetric net removes (from mean accuracies)."""
        return 1 - (1 - self.acc(SYM)) / (1 - self.acc(TUNED))


def load_benchmark(cfg: Config) -> Benchmark | None:
    path = cfg.paths.outputs_dir / "benchmark" / "summary.csv"
    if not path.exists():
        return None
    figs = sorted(p.name for p in (cfg.paths.outputs_dir / "figures").glob("bench_*.png"))
    return Benchmark(pd.read_csv(path), figs)


def check_extended_claims(b: Benchmark) -> None:
    sym, tuned, aug = b.acc(SYM), b.acc(TUNED), b.acc(AUG)
    paired = b.row("paired", f"{SYM} vs {TUNED}", "accuracy")
    assert sym > tuned and paired["wins"] == paired["n"], "the symmetric net does not beat the tuned MLP on every split"
    assert b.error_reduction > 0.5, "the symmetric net does not cut the tuned MLP's errors by more than half"
    assert 0 <= sym - aug < CLOSE, "the symmetric net is not slightly ahead of the MLP on reordered copies"
    for subject in HYBRID_SUBJECTS:
        assert b.row("paired", subject, "accuracy_decided")["mean"] < 0, f"a hybrid beats its model: {subject}"


def _ms(mean: float, sd: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def headline_table(b: Benchmark) -> pd.DataFrame:
    """Benchmark table used by the report and checked against the README (mean ± sd over splits)."""
    rows = []
    for model, label in MODEL_LABELS.items():
        g = b.summary[(b.summary["section"] == "models") & (b.summary["subject"] == model)].set_index("metric")
        cell = {m: _ms(g.loc[m, "mean"], g.loc[m, "sd"], 1 if m in ("n_missed", "false_alarms") else 4)
                for m in ("accuracy", "macro_f1", "roc_auc", "n_missed", "false_alarms")}
        rows.append({"model": label, "accuracy": cell["accuracy"], "macro-F1": cell["macro_f1"],
                     "ROC AUC": cell["roc_auc"], "unstable missed": cell["n_missed"],
                     "false alarms": cell["false_alarms"]})
    return pd.DataFrame(rows)


def summary_paragraph(b: Benchmark) -> str:
    return (f"**Extended study.** After the course work the project was extended with a multi-seed benchmark "
            f"(section 7). Building the consumers' symmetry into the network cuts the test errors of the tuned MLP "
            f"by {100 * b.error_reduction:.0f} % (accuracy {100 * b.acc(SYM):.1f} % against "
            f"{100 * b.acc(TUNED):.1f} %), on all {b.n_splits} splits.")


def _abstention_table(b: Benchmark) -> pd.DataFrame:
    rows = []
    for subject in b.summary[b.summary["section"] == "abstention"]["subject"].drop_duplicates():
        r = {m: b.row("abstention", subject, m) for m in ("coverage", "accuracy_decided")}
        same = b.summary[(b.summary["section"] == "abstention") & (b.summary["subject"] == subject)
                         & (b.summary["metric"] == "mlp_same_coverage_accuracy")]
        rows.append({"model/rule set": subject, "coverage": _ms(r["coverage"]["mean"], r["coverage"]["sd"]),
                     "accuracy decided": _ms(r["accuracy_decided"]["mean"], r["accuracy_decided"]["sd"]),
                     "model alone, same coverage": "n/a" if same.empty else _ms(same.iloc[0]["mean"],
                                                                                same.iloc[0]["sd"])})
    return pd.DataFrame(rows)


def _fig(b: Benchmark, name: str, n: int, caption: str) -> str:
    if name not in b.figures:
        return ""
    return f"\n![Figure {n}](../outputs/figures/{name})\n\n*Figure {n}. {caption}*\n"


def section(b: Benchmark, cfg: Config) -> str:
    seeds = cfg.benchmark.seeds
    pa = b.row("paired", f"{SYM} vs {TUNED}", "accuracy")
    pg = b.row("paired", f"{SYM} vs {AUG}", "accuracy")
    hyb = {s: b.row("paired", s, "accuracy_decided") for s in HYBRID_SUBJECTS}
    hyb_range = (min(float(r["mean"]) for r in hyb.values()), max(float(r["mean"]) for r in hyb.values()))
    return f"""## 7. Extended study: symmetry, a physics-based rule and a multi-seed benchmark

The course work compares five systems on one split. The extension asks two further questions. Does a network that
treats the three consumers as interchangeable classify better? And do the rules help once the models are stronger?
Every model below is refitted on {b.n_splits} new stratified 60/20/20 splits (seeds {seeds[0]} to {seeds[-1]}) and
scored on each split's test rows; the published split (seed {cfg.seed}) is not used. Mean ± sd over splits.

**Models.** The *symmetric net* passes each consumer (with the producer's values) through one shared sub-network
and sums the results before a second network decides, so reordering the consumers cannot change its answer. The
*MLP on reordered copies* is a plain network trained on all orderings of each training case. Logistic regression
and gradient boosting are plain references. The *course MLP* and the *tuned MLP* use the settings of the original
study. A second rule, the *delay-gain rule*, cuts the sum of τ·γ over the four nodes at training quantiles.

{md_table(headline_table(b))}

The symmetric net beats the tuned MLP in accuracy by {_ms(pa['mean'], pa['sd'])} on {int(pa['wins'])} of
{int(pa['n'])} splits. The tuned MLP's errors fall by {100 * b.error_reduction:.0f} %. The MLP trained on reordered
copies gets almost as far ({100 * b.acc(AUG):.1f} %), and the symmetric net is ahead on {int(pg['wins'])} of
{int(pg['n'])} splits. The credit goes to using the symmetry, not to one architecture.
{_fig(b, 'bench_model_comparison.png', 4, 'Test accuracy per model, mean ± sd over splits (the axis starts at 78 %).')}
**Rules and abstention.** The hybrid policy is applied to the tuned MLP and to the symmetric net, each with the
original rules and with the delay-gain rule. The last column is the model alone, keeping the same number of cases by
largest |p − 0.5|.

{md_table(_abstention_table(b))}

At equal coverage no hybrid beats its own model on average: the accuracy difference on decided cases is between
{hyb_range[0]:.4f} and {hyb_range[1]:.4f}. The rules add readability, not accuracy, as in the original study.
{_fig(b, 'bench_risk_coverage.png', 5, 'Accuracy on the most confident share of cases, with the four hybrids marked.')}
**Limits.** The symmetric design and the tuned settings were chosen on the published split (seed {cfg.seed}). The
{b.n_splits} benchmark splits redraw the same 10,000 rows, so they are not independent of each other and not a fully
independent confirmation, and the sd understates the uncertainty about new data. The data are simulated with fixed
constants, for a four-node star only. The post-hoc analysis by distance to the stability boundary, the reliability
diagram and the permutation importance are in `outputs/benchmark/summary.md` and
`notebooks/symmetry_and_rules.ipynb`."""


def limitation_sentence(b: Benchmark | None) -> str:
    if b is None:
        return ""
    return (" The extended study shares these limits: its symmetric design was chosen on the published split, and "
            "its splits redraw the same rows (section 7).")


def conclusion_paragraph(b: Benchmark) -> str:
    return (f"\n\n**Extended study.** Across {b.n_splits} new splits the symmetric net reaches "
            f"{100 * b.acc(SYM):.1f} % accuracy against {100 * b.acc(TUNED):.1f} % for the tuned MLP, "
            f"a {100 * b.error_reduction:.0f} % cut in errors. Training on reordered copies gets almost "
            f"as far ({100 * b.acc(AUG):.1f} %). The rules still add readability, not accuracy.")


def missing_note() -> str:
    return (f"*The extended study is left out: `outputs/benchmark/` is missing. Create it with "
            f"`{BENCH_COMMAND}` and rebuild the report.*")
