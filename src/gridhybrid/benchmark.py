"""Multi-seed benchmark: does the consumer-symmetric net and the rule add anything over a plain model?

For every seed a new stratified 60/20/20 split is drawn (``data.make_split`` with that seed;
``split.csv`` is never touched), every model is refitted on that split's training rows, and the
scores come from its test rows. Nothing is selected here: all settings are fixed in the config.

How the test rows are kept out of every fit: ``fit_split`` receives the training and the
validation tables only, so scalers, quantile thresholds, rule selection, cut-offs, class
weights and early stopping cannot see a test row. The validation rows are used for early stopping
of the extended models and for nothing else. The test table reaches ``score_split`` afterwards.
``stab`` is read only there, for the post-hoc boundary table.

Results are identical for any number of workers: each seed is a pure function of (config, seed),
and every seed run uses the same number of torch and OpenMP threads.
"""

from __future__ import annotations

import dataclasses
import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from gridhybrid import data, features, hybrid, train
from gridhybrid.config import Config
from gridhybrid.constants import UNCERTAIN
from gridhybrid.delay_gain import DelayGainRule, fit_delay_gain_rule
from gridhybrid.expert import facts as expert_facts
from gridhybrid.expert import rules as expert_rules
from gridhybrid.expert.engine import ExpertSystem
from gridhybrid.symmetric import consumer_permutations, fit_augmented_mlp, fit_plain_mlp, fit_symmetric

LOGREG, HGB = "logistic_regression", "hist_gradient_boosting"
COURSE, TUNED, AUGMENTED, SYMMETRIC = "course_mlp", "tuned_mlp", "augmented_mlp", "symmetric_net"
PLAIN = "plain_mlp"          # control: same MLP and training protocol as the symmetric net, no symmetry
MODELS = (LOGREG, HGB, COURSE, TUNED, PLAIN, AUGMENTED, SYMMETRIC)
HYBRID_MODELS = (TUNED, SYMMETRIC)
RISK_MODELS = (TUNED, SYMMETRIC, HGB)
RULE_SETS = ("none", "original", "delay_gain")
RULES_ONLY = "rules_only"
IMPORTANCE_GROUPS = {
    "producer_tau": ("tau1",), "producer_g": ("g1",),
    "consumer_tau": ("tau2", "tau3", "tau4"), "consumer_g": ("g2", "g3", "g4"),
    "consumer_p": ("p2", "p3", "p4"),
}
THRESHOLD = 0.5
ABSTENTION_COLUMNS = ["seed", "model", "rule_set", "coverage", "accuracy_decided", "n_missed",
                      "mlp_same_coverage_accuracy", "n_decided", "error"]
COUNT_METRICS = {"n_missed", "false_alarms"}
LOWER_IS_BETTER = {"brier", "ece", "n_missed", "false_alarms", "flip_rate"}


# --- Pure helpers -----------------------------------------------------------------------------

def ece(y_true, p, bins: int) -> float:
    """Expected calibration error: equal-width bins of P(unstable), weighted mean of
    |mean p - observed unstable rate|. p = 1 falls in the last bin."""
    y, p = np.asarray(y_true, dtype=float), np.asarray(p, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / len(y))


def confidence_order(p) -> np.ndarray:
    """Row positions from the most to the least confident, by |p - 0.5|. Ties keep the original order."""
    return np.argsort(-np.abs(np.asarray(p, dtype=float) - THRESHOLD), kind="stable")


def accuracy_at_k(y_true, p, k: int) -> float:
    """Accuracy (class 1 iff p >= 0.5) on the ``k`` most confident cases; NaN for k = 0."""
    if k <= 0:
        return float("nan")
    y, p = np.asarray(y_true), np.asarray(p, dtype=float)
    top = confidence_order(p)[:k]
    return float(((p[top] >= THRESHOLD).astype(int) == y[top]).mean())


def risk_coverage(y_true, p, coverages: Sequence[float]) -> list[tuple[float, float]]:
    """(coverage, accuracy on the round(coverage * n) most confident cases) per coverage."""
    n = len(np.asarray(y_true))
    return [(c, accuracy_at_k(y_true, p, int(round(c * n)))) for c in coverages]


def hybrid_labels(expert_pred: Sequence, p, cfg: Config) -> list[int | str]:
    """Final label (0, 1 or "review") of the fixed hybrid policy for every case."""
    return [hybrid.decide(e, float(q), cfg.hybrid)[1] for e, q in zip(expert_pred, p, strict=True)]


def abstention_row(y_true, labels: Sequence, p=None) -> dict:
    """coverage, accuracy on decided cases, missed unstable cases, and (if ``p``) the accuracy of
    the model alone on the same number of most confident cases."""
    y = np.asarray(y_true)
    decided = np.array([v != "review" and v != UNCERTAIN for v in labels])
    pred = np.array([int(v) if d else -1 for v, d in zip(labels, decided, strict=True)])
    k = int(decided.sum())
    return {
        "coverage": k / len(y), "n_decided": k,
        "accuracy_decided": float((pred[decided] == y[decided]).mean()) if k else float("nan"),
        "n_missed": int(((y == 1) & (pred == 0)).sum()),
        "mlp_same_coverage_accuracy": accuracy_at_k(y, p, k) if p is not None else float("nan"),
    }


# --- Fit (training and validation rows only) -----------------------------------------------------

Proba = Callable[[np.ndarray], np.ndarray]     # raw 11-column array (data.raw_inputs order) -> P(unstable)


@dataclass
class SplitFit:
    proba: dict[str, Proba]
    expert: ExpertSystem | None               # None when the original rule selection raised
    expert_error: str
    delay_gain_rule: DelayGainRule


def _mlp15(model, scaler, cfg: Config) -> Proba:
    """The 15-feature course MLPs: derived features are recomputed from the raw columns each call, so a
    reordered input array gets the inputs the model was trained on."""
    raw_cols, cols = list(cfg.data.raw_inputs), data.feature_columns(cfg)

    def proba(X: np.ndarray) -> np.ndarray:
        table = features.add_derived_features(pd.DataFrame(np.asarray(X, dtype=float), columns=raw_cols), cfg)
        return train.predict_proba(model, scaler.transform(table[cols].to_numpy()))
    return proba


def fit_split(cfg: Config, train_tbl: pd.DataFrame, val_tbl: pd.DataFrame, seed: int) -> SplitFit:
    """Refit every model and both rule sets on one split. ``train_tbl`` / ``val_tbl`` are feature tables
    (``row_id, split, y`` + the 15 inputs); there is no argument through which test rows could enter."""
    assert set(train_tbl["split"]) == {"train"} and set(val_tbl["split"]) == {"val"}
    b = cfg.benchmark
    raw_cols = list(cfg.data.raw_inputs)
    Xtr, Xva = train_tbl[raw_cols].to_numpy(), val_tbl[raw_cols].to_numpy()
    ytr, yva = train_tbl["y"].to_numpy(), val_tbl["y"].to_numpy()
    proba: dict[str, Proba] = {}

    logreg = make_pipeline(StandardScaler(), LogisticRegression(C=b.logreg_c, max_iter=b.logreg_max_iter))
    logreg.fit(Xtr, ytr)
    proba[LOGREG] = lambda X: logreg.predict_proba(np.asarray(X, dtype=float))[:, 1]
    hgb = HistGradientBoostingClassifier(max_iter=b.hgb_max_iter, learning_rate=b.hgb_learning_rate,
                                         max_leaf_nodes=b.hgb_max_leaf_nodes, early_stopping=False,
                                         random_state=seed).fit(Xtr, ytr)
    proba[HGB] = lambda X: hgb.predict_proba(np.asarray(X, dtype=float))[:, 1]

    scaler = features.fit_scaler(train_tbl, cfg)                  # training rows only
    cols = data.feature_columns(cfg)
    A, V = scaler.transform(train_tbl[cols].to_numpy()), scaler.transform(val_tbl[cols].to_numpy())
    course = train.train_from_config(A, ytr, V, yva, cfg.mlp_baseline, seed=seed)
    proba[COURSE] = _mlp15(course.model, scaler, cfg)
    tuned = train.train_from_config(A, ytr, V, yva, cfg.mlp_baseline, seed=seed,
                                    hidden=b.tuned_hidden_width, lr=b.tuned_learning_rate)
    proba[TUNED] = _mlp15(tuned.model, scaler, cfg)

    plain = fit_plain_mlp(Xtr, ytr, Xva, yva, raw_cols, cfg.extended.plain_mlp, seed)
    proba[PLAIN] = plain.predict_proba
    aug = fit_augmented_mlp(Xtr, ytr, Xva, yva, raw_cols, cfg.extended.augmented_mlp, seed)
    proba[AUGMENTED] = aug.predict_proba
    sym = fit_symmetric(Xtr, ytr, Xva, yva, raw_cols, cfg.extended.symmetric, seed)
    proba[SYMMETRIC] = sym.predict_proba

    expert, error = None, ""
    try:
        thresholds = expert_facts.fit_thresholds(train_tbl, cfg)
        candidates = expert_rules.candidate_rules(cfg)
        support = expert_rules.support_table(expert_facts.extract_facts(train_tbl, thresholds, cfg),
                                             train_tbl["y"], candidates)
        accepted, _ = expert_rules.select_rules(support, candidates, cfg)
        expert = ExpertSystem(thresholds, accepted, cfg)
    except (RuntimeError, ValueError) as exc:                     # recorded, never silently dropped
        error = f"{type(exc).__name__}: {exc}"
    rule = fit_delay_gain_rule(train_tbl, ytr, cfg.extended.delay_gain)
    return SplitFit(proba=proba, expert=expert, expert_error=error, delay_gain_rule=rule)


# --- Score (test rows) ---------------------------------------------------------------------------

def _model_row(cfg: Config, name: str, proba: Proba, X: np.ndarray, y: np.ndarray) -> dict:
    p = proba(X)
    pred = (p >= THRESHOLD).astype(int)
    flipped = np.zeros(len(X), dtype=bool)
    for P in consumer_permutations(X, cfg.data.raw_inputs)[1:]:
        flipped |= (proba(P) >= THRESHOLD).astype(int) != pred
    return {
        "model": name, "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p, cfg.benchmark.ece_bins),
        "n_missed": int(((y == 1) & (pred == 0)).sum()), "false_alarms": int(((y == 0) & (pred == 1)).sum()),
        "flip_rate": float(flipped.mean()),
    }


def _importance_rows(cfg: Config, proba: Proba, X: np.ndarray, y: np.ndarray, seed: int) -> list[dict]:
    """Accuracy drop when a group of columns is shuffled together (one row permutation per group)."""
    pos = {n: i for i, n in enumerate(cfg.data.raw_inputs)}
    base = float(((proba(X) >= THRESHOLD).astype(int) == y).mean())
    rows = []
    for repeat in range(cfg.benchmark.importance_repeats):
        rng = np.random.default_rng([seed, repeat])
        for group, names in IMPORTANCE_GROUPS.items():
            cols = [pos[n] for n in names]
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            acc = float(((proba(Xp) >= THRESHOLD).astype(int) == y).mean())
            rows.append({"group": group, "repeat": repeat, "accuracy_drop": base - acc})
    return rows


def score_split(cfg: Config, fit: SplitFit, test_tbl: pd.DataFrame, abs_stab: np.ndarray, seed: int) -> dict:
    """All result rows of one seed. ``abs_stab`` (per test row) is used only for the boundary table."""
    raw_cols = list(cfg.data.raw_inputs)
    X, y = test_tbl[raw_cols].to_numpy(), test_tbl["y"].to_numpy()
    out: dict[str, list[dict]] = {k: [] for k in ("models", "abstention", "risk_coverage", "boundary", "importance")}
    probs = {name: fit.proba[name](X) for name in MODELS}
    for name in MODELS:
        out["models"].append(_model_row(cfg, name, fit.proba[name], X, y))

    expert_preds = {"none": [UNCERTAIN] * len(y), "original": None,
                    "delay_gain": fit.delay_gain_rule.predict(test_tbl)}
    if fit.expert is not None:
        expert_preds["original"] = list(fit.expert.predict(test_tbl)["y_pred"])
    for rule_set in RULE_SETS[1:]:
        e = expert_preds[rule_set]
        row = {"model": RULES_ONLY, "rule_set": rule_set, "error": fit.expert_error if rule_set == "original" else ""}
        row.update(abstention_row(y, e) if e is not None else {})
        out["abstention"].append(row)
    for name in HYBRID_MODELS:
        for rule_set in RULE_SETS:
            e = expert_preds[rule_set]
            row = {"model": name, "rule_set": rule_set, "error": fit.expert_error if rule_set == "original" else ""}
            row.update(abstention_row(y, hybrid_labels(e, probs[name], cfg), probs[name]) if e is not None else {})
            out["abstention"].append(row)

    for name in RISK_MODELS:
        for c, acc in risk_coverage(y, probs[name], cfg.benchmark.coverages):
            out["risk_coverage"].append({"model": name, "coverage": c, "accuracy": acc})

    bins = pd.qcut(abs_stab, cfg.benchmark.boundary_bins, labels=False)
    for name in (TUNED, SYMMETRIC):
        correct = (probs[name] >= THRESHOLD).astype(int) == y
        for q in range(cfg.benchmark.boundary_bins):
            m = bins == q
            out["boundary"].append({"model": name, "quintile": q + 1, "n": int(m.sum()),
                                    "abs_stab_min": float(abs_stab[m].min()), "abs_stab_max": float(abs_stab[m].max()),
                                    "accuracy": float(correct[m].mean())})
    out["importance"] = _importance_rows(cfg, fit.proba[SYMMETRIC], X, y, seed)
    return out


# --- One seed, many seeds -------------------------------------------------------------------------

def make_tables(cfg: Config, raw: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    """The new stratified split of ``seed`` (never written to disk) as train / val / test feature tables."""
    split_df = data.make_split(raw["row_id"], data.make_label(raw, cfg), dataclasses.replace(cfg, seed=seed))
    table = features.build_feature_table(raw, split_df, cfg)
    return {s: table[table["split"] == s].reset_index(drop=True) for s in data.SPLITS}


def run_seed(cfg: Config, raw: pd.DataFrame, seed: int) -> dict[str, list[dict]]:
    """New split for ``seed``, refit on its training rows, score on its test rows."""
    part = make_tables(cfg, raw, seed)
    fit = fit_split(cfg, part["train"], part["val"], seed)
    abs_stab = raw["stab"].abs().to_numpy()[part["test"]["row_id"].to_numpy()]
    result = score_split(cfg, fit, part["test"], abs_stab, seed)
    return {k: [{"seed": seed, **row} for row in rows] for k, rows in result.items()}


def _worker(args: tuple[Config, pd.DataFrame, int]) -> dict[str, list[dict]]:
    cfg, raw, seed = args
    torch.set_num_threads(cfg.benchmark.torch_threads)
    with threadpool_limits(limits=cfg.benchmark.torch_threads):
        return run_seed(cfg, raw, seed)


def collect(cfg: Config, raw: pd.DataFrame, workers: int | None = None) -> dict[str, pd.DataFrame]:
    """Run every configured seed (in a process pool if ``workers`` > 1) and stack the result tables."""
    workers = cfg.benchmark.workers if workers is None else workers
    tasks = [(cfg, raw, s) for s in cfg.benchmark.seeds]
    if workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=ctx) as pool:
            parts = list(pool.map(_worker, tasks))               # ordered like ``tasks``
    else:
        before = torch.get_num_threads()
        try:
            parts = [_worker(t) for t in tasks]
        finally:
            torch.set_num_threads(before)
    frames = {k: pd.DataFrame([row for part in parts for row in part[k]]) for k in parts[0]}
    frames["abstention"] = frames["abstention"].reindex(columns=ABSTENTION_COLUMNS)
    return frames


# --- Summary -----------------------------------------------------------------------------------------

def _mean_sd(values: pd.Series) -> tuple[float, float, int]:
    v = values.dropna()
    return (float(v.mean()) if len(v) else float("nan"),
            float(v.std(ddof=1)) if len(v) > 1 else float("nan"), int(len(v)))


def _paired(section: str, subject: str, metric: str, a: pd.Series, b: pd.Series, lower_better: bool) -> dict:
    d = (a - b).dropna()
    if lower_better:
        d_win = -d
    else:
        d_win = d
    mean, sd, n = _mean_sd(d)
    return {"section": section, "subject": subject, "metric": metric, "mean": mean, "sd": sd, "n": n,
            "wins": int((d_win > 0).sum()), "ties": int((d_win == 0).sum()), "losses": int((d_win < 0).sum())}


def summarise(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and sd over seeds per table, plus paired wins. Long format, unrounded."""
    rows: list[dict] = []

    def add(section, subject, metric, values):
        mean, sd, n = _mean_sd(values)
        rows.append({"section": section, "subject": subject, "metric": metric, "mean": mean, "sd": sd, "n": n})

    models = tables["models"]
    for (name,), g in models.groupby(["model"], sort=False):
        for metric in models.columns[2:]:
            add("models", name, metric, g[metric])
    ab = tables["abstention"]
    for (name, rule_set), g in ab.groupby(["model", "rule_set"], sort=False):
        for metric in ("coverage", "accuracy_decided", "n_missed", "mlp_same_coverage_accuracy"):
            if metric in g and not (metric == "mlp_same_coverage_accuracy" and name == RULES_ONLY):
                add("abstention", f"{name}/{rule_set}", metric, g[metric])
    for (name, c), g in tables["risk_coverage"].groupby(["model", "coverage"], sort=False):
        add("risk_coverage", name, f"accuracy@{c:.2f}", g["accuracy"])
    for (name, q), g in tables["boundary"].groupby(["model", "quintile"], sort=False):
        add("boundary", name, f"accuracy_quintile_{q}", g["accuracy"])
    imp = tables["importance"].groupby(["seed", "group"], sort=False)["accuracy_drop"].mean().reset_index()
    for group, g in imp.groupby("group", sort=False):
        add("importance", "symmetric_net", group, g["accuracy_drop"])

    by_seed = models.set_index(["model", "seed"])
    # symmetric vs the others; augmented vs plain (the copies); plain vs tuned (training and size, no symmetry)
    for first, other in ((SYMMETRIC, TUNED), (SYMMETRIC, AUGMENTED), (SYMMETRIC, PLAIN), (AUGMENTED, PLAIN),
                         (PLAIN, TUNED)):
        for metric in models.columns[2:]:
            if metric == "flip_rate":
                continue
            rows.append(_paired("paired", f"{first} vs {other}", metric, by_seed.loc[first][metric],
                                by_seed.loc[other][metric], metric in LOWER_IS_BETTER))
    # rule set "none" is the same cases as the model alone by construction, so it is not compared
    with_rules = ab[ab["model"].isin(HYBRID_MODELS) & (ab["rule_set"] != "none")]
    for (name, rule_set), g in with_rules.groupby(["model", "rule_set"], sort=False):
        g = g.set_index("seed")
        rows.append(_paired("paired", f"{name}/{rule_set}: hybrid vs model alone at the same coverage",
                            "accuracy_decided", g["accuracy_decided"], g["mlp_same_coverage_accuracy"], False))
    table = pd.DataFrame(rows, columns=["section", "subject", "metric", "mean", "sd", "n", "wins", "ties", "losses"])
    return table.astype({c: "Int64" for c in ("n", "wins", "ties", "losses")})


def _md(df: pd.DataFrame) -> str:
    cells = [[str(c) for c in df.columns]] + [[str(v) for v in r] for r in df.itertuples(index=False)]
    lines = ["| " + " | ".join(r) + " |" for r in cells]
    lines.insert(1, "|" + "|".join("---" for _ in df.columns) + "|")
    return "\n".join(lines)


def _digits(metric: str) -> int:
    """Counts are shown with 1 decimal, rates with 4."""
    return 1 if metric in COUNT_METRICS else 4


def _ms(mean: float, sd: float, digits: int = 4) -> str:
    if np.isnan(mean):
        return "n/a"
    return f"{mean:.{digits}f}" if np.isnan(sd) else f"{mean:.{digits}f} ± {sd:.{digits}f}"


def _wide(section: pd.DataFrame, label: str, column: Callable[[str], str] = str,
          sd: bool = True) -> pd.DataFrame:
    """One row per ``subject``, one column per metric, cells "mean ± sd" (rounded here only)."""
    rows = []
    for subject, g in section.groupby("subject", sort=False):
        cells = {column(m): _ms(r["mean"], r["sd"] if sd else float("nan"), _digits(m))
                 for m, r in g.set_index("metric").iterrows()}
        rows.append({label: subject, **cells})
    return pd.DataFrame(rows)


def summary_markdown(cfg: Config, tables: dict[str, pd.DataFrame], summary: pd.DataFrame) -> str:
    """The report page. Rounding happens here only."""
    sec = {k: g for k, g in summary.groupby("section", sort=False)}
    seeds = cfg.benchmark.seeds
    out = [f"# Multi-seed benchmark ({len(seeds)} seeds)", "",
           f"Seeds {seeds[0]} to {seeds[-1]}. Each seed has its own stratified 60/20/20 split, every model is "
           "refitted on that split's training rows and scored on its test rows. Mean ± sd over seeds. "
           "The splits redraw the same 10,000 rows, so the seeds are not independent and the sd understates "
           "the uncertainty about new data.", "",
           "## Models (test rows)", "", _md(_wide(sec["models"], "model"))]

    p = sec["paired"]
    paired = pd.DataFrame({
        "comparison": p["subject"], "metric": p["metric"],
        "mean difference": [_ms(m, s, _digits(k)) for m, s, k in zip(p["mean"], p["sd"], p["metric"], strict=True)],
        "wins": [f"{w} of {n}" for w, n in zip(p["wins"], p["n"], strict=True)],
        "ties": p["ties"], "losses": p["losses"]})
    out += ["", "## Paired comparisons", "",
            "Wins are seeds where the first system is strictly better (lower for brier, ece and error counts). "
            "Mean is the mean difference, first minus second.", "", _md(paired)]

    a = _wide(sec["abstention"], "model/rule set").fillna("n/a")
    a["seeds"] = sec["abstention"].groupby("subject", sort=False)["n"].max().to_numpy()
    errs = tables["abstention"].query("error != ''")[["seed", "error"]].drop_duplicates()
    failed = ", ".join(f"{r.seed} ({r.error})" for r in errs.itertuples()) if len(errs) else "none"
    out += ["", "## Abstention (test rows)", "",
            "`mlp_same_coverage_accuracy` is the accuracy of the model alone on the same number of cases, "
            "taken by largest |p - 0.5|. `seeds` counts the seeds with a value.", "", _md(a), "",
            f"Seeds where the original rule selection raised: {failed}.",
            "", "## Risk-coverage: accuracy on the most confident cases", "",
            _md(_wide(sec["risk_coverage"], "model", lambda m: m.split("@")[1], sd=False)),
            "", "## Accuracy by |stab| quintile (post hoc; 1 = closest to the stability boundary)", "",
            _md(_wide(sec["boundary"], "model", lambda m: m.split("_")[-1])),
            "", "## Permutation importance of the symmetric net (accuracy drop)", ""]
    im = sec["importance"]
    out.append(_md(pd.DataFrame({"group": im["metric"],
                                 "accuracy drop": [_ms(m, s) for m, s in zip(im["mean"], im["sd"], strict=True)]})))
    return "\n".join(out) + "\n"


# --- Stage ---------------------------------------------------------------------------------------

def run_benchmark(cfg: Config, workers: int | None = None) -> dict[str, pd.DataFrame]:
    """Run the benchmark and write ``outputs/benchmark/*.csv`` and ``summary.md``."""
    raw = data.load_raw(cfg.paths.raw_csv, cfg)
    tables = collect(cfg, raw, workers)
    out_dir = Path(cfg.paths.outputs_dir) / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    summary = summarise(tables)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(summary_markdown(cfg, tables, summary), encoding="utf-8")
    return {**tables, "summary": summary}
