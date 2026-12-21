"""Figures for the multi-seed benchmark and the delay-gain rule, saved as PNG to ``outputs/figures/``.

One function per figure, same palette and helpers as ``plots.py``. Each function takes plain tables (the
files in ``outputs/benchmark/`` or the frozen predictions), so it can be tested with small frames;
``draw_all`` reads the files and draws everything. Error bars and bands are +-1 sd over the benchmark
splits (the splits redraw the same 10,000 rows, so they understate the uncertainty about new data).
Series are told apart by line style and direct labels, not by extra colours: petrol is the model
family under study, ink grey is the reference, terracotta is the hybrid.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridhybrid import benchmark as bm
from gridhybrid import delay_gain
from gridhybrid.config import Config
from gridhybrid.plots import (
    AXIS,
    CLASS_COLORS,
    CLASS_NAMES,
    INK,
    INK_2,
    PETROL,
    TERRACOTTA,
    _save,
    _style,
)

MODEL_LABELS = {
    bm.LOGREG: "logistic regression", bm.HGB: "gradient boosting", bm.COURSE: "course MLP",
    bm.TUNED: "tuned MLP", bm.PLAIN: "plain MLP, same training", bm.AUGMENTED: "augmented MLP",
    bm.SYMMETRIC: "symmetric net",
}
RULE_LABELS = {"original": "original rules", "delay_gain": "delay-gain rule"}
GROUP_LABELS = {
    "consumer_tau": "consumer delays τ (3 nodes)", "consumer_g": "consumer strengths γ (3 nodes)",
    "producer_tau": "producer delay τ (1 node)", "producer_g": "producer strength γ (1 node)",
    "consumer_p": "consumer power p (3 nodes)",
}
SD_NOTE = "error bars: ±1 sd over {n} splits"


def _title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, color=INK, fontsize=11, loc="left")


def _per_seed_mean_sd(df: pd.DataFrame, by: str, value: str) -> pd.DataFrame:
    """Mean and sd (ddof 1, as in the benchmark summary) of ``value`` over seeds, per ``by``."""
    g = df.groupby(by, sort=False)[value]
    return pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1).fillna(0.0), "n": g.count()})


def plot_model_comparison(models: pd.DataFrame, cfg: Config) -> plt.Figure:
    """Test accuracy per model: dot = mean over splits, bar = ±1 sd, best model on top."""
    stats = _per_seed_mean_sd(models, "model", "accuracy").sort_values("mean")
    labels = [MODEL_LABELS.get(m, m) for m in stats.index]
    y = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.errorbar(stats["mean"], y, xerr=stats["sd"], fmt="o", color=PETROL, ecolor=INK_2, elinewidth=1.4,
                capsize=3, markersize=7, markeredgecolor="white")
    for yi, (m, sd) in enumerate(zip(stats["mean"], stats["sd"], strict=True)):
        ax.annotate(f"{100 * m:.1f}%", (m + sd, yi), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0.78, 1.0)
    ax.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_xlabel("test accuracy (zoomed axis, starts at 78%)", color=INK_2)
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.xaxis.grid(True, color="#ece8e2", linewidth=0.6)
    ax.yaxis.grid(False)
    _title(ax, "Better training lifts the MLP; symmetry adds a further gain on top")
    fig.text(0.01, 0.005, "dot: mean over splits; " + SD_NOTE.format(n=int(stats["n"].max())),
             fontsize=8, color=INK_2)
    _style(ax)
    ax.yaxis.grid(False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, "bench_model_comparison.png", cfg)
    return fig


RC_STYLE = {bm.SYMMETRIC: ("-", PETROL), bm.TUNED: ("--", PETROL), bm.HGB: (":", INK_2)}


def plot_risk_coverage(risk: pd.DataFrame, abstention: pd.DataFrame, cfg: Config) -> plt.Figure:
    """Accuracy when only the most confident share of cases is decided, plus where the hybrids sit.

    Lines: the model alone, band ±1 sd over splits. Diamonds: model + rules + review band (hybrid
    policy), mean coverage and accuracy on decided cases.
    """
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for model, (style, color) in RC_STYLE.items():
        stats = _per_seed_mean_sd(risk[risk["model"] == model], "coverage", "accuracy")
        x = 100 * stats.index.to_numpy(dtype=float)
        ax.fill_between(x, 100 * (stats["mean"] - stats["sd"]), 100 * (stats["mean"] + stats["sd"]),
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(x, 100 * stats["mean"], linestyle=style, color=color, linewidth=2,
                label=f"{MODEL_LABELS[model]} alone")
    hybrids = abstention[abstention["model"].isin(bm.HYBRID_MODELS) & abstention["rule_set"].isin(RULE_LABELS)]
    marker = {"original": "D", "delay_gain": "^"}
    centre: dict[str, list[tuple[float, float]]] = {}
    for (model, rule_set), g in hybrids.groupby(["model", "rule_set"], sort=False):
        cx, cy = 100 * g["coverage"].mean(), 100 * g["accuracy_decided"].mean()
        centre.setdefault(model, []).append((cx, cy))
        ax.scatter(cx, cy, marker=marker[rule_set], s=64, color=TERRACOTTA, edgecolor="white", linewidth=1,
                   zorder=4)
    note = {bm.SYMMETRIC: (56, 98.5), bm.TUNED: (56, 97.2)}
    for model, points in centre.items():
        target = np.mean(points, axis=0)
        ax.annotate(f"hybrids of the {MODEL_LABELS[model]}", target, xytext=note[model], fontsize=8, color=INK,
                    va="center", arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8,
                                             "shrinkA": 2, "shrinkB": 6})
    for rule_set, m in marker.items():
        ax.scatter([], [], marker=m, s=64, color=TERRACOTTA, label=f"hybrid, {RULE_LABELS[rule_set]}")
    ax.set_xlim(50, 101)
    ax.set_ylim(94, 100.2)
    ax.set_xlabel("coverage: share of test cases decided (%), most confident first", color=INK_2)
    ax.set_ylabel("accuracy on decided cases (%), zoomed from 94%", color=INK_2)
    _title(ax, "No hybrid beats its own model at the same coverage")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.text(0.01, 0.005, "bands: ±1 sd over splits; markers: mean over splits; hybrid = model + rules + review band",
             fontsize=8, color=INK_2)
    _style(ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "bench_risk_coverage.png", cfg)
    return fig


def plot_delay_gain_histogram(train: pd.DataFrame, rule: delay_gain.DelayGainRule, cfg: Config) -> plt.Figure:
    """Delay-gain value of the training rows by class, with the two cut-offs of the rule."""
    values = delay_gain.delay_gain(train)
    y = train["y"].to_numpy()
    bins = np.histogram_bin_edges(values, bins=cfg.eda.histogram_bins)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for cls in (0, 1):
        ax.hist(values[y == cls], bins=bins, histtype="stepfilled", alpha=0.22, color=CLASS_COLORS[cls])
        ax.hist(values[y == cls], bins=bins, histtype="step", linewidth=1.6, color=CLASS_COLORS[cls],
                label=f"{CLASS_NAMES[cls]} (n={int((y == cls).sum())})")
    top = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, top)
    ax.axvline(rule.unstable_cutoff, color=INK, linestyle="--", linewidth=1.2)
    ax.annotate(f"≥ {rule.unstable_cutoff:.2f}: unstable", (rule.unstable_cutoff, top * 0.97), xytext=(5, 0),
                textcoords="offset points", va="top", fontsize=8, color=INK)
    if rule.stable_cutoff is not None:
        ax.axvline(rule.stable_cutoff, color=INK, linestyle="--", linewidth=1.2)
        ax.annotate(f"≤ {rule.stable_cutoff:.2f}: stable", (rule.stable_cutoff, top * 0.97), xytext=(5, 0),
                    textcoords="offset points", va="top", fontsize=8, color=INK)
    ax.set_xlabel("delay-gain value: sum over the four nodes of τ × γ (s × s⁻¹, no unit)", color=INK_2)
    ax.set_ylabel("training rows per bin", color=INK_2)
    _title(ax, "Unstable grids have larger delay-gain values, but the middle range is mixed")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.text(0.01, 0.005, "training rows only; dashed lines: cut-offs of the rule, between them it abstains",
             fontsize=8, color=INK_2)
    _style(ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "bench_delay_gain_hist.png", cfg)
    return fig


def reliability_bins(y_true, p, bins: int) -> pd.DataFrame:
    """Equal-width bins of P(unstable): mean p, observed unstable rate and count per non-empty bin.

    Same binning as ``benchmark.ece`` (p = 1 falls in the last bin).
    """
    y, p = np.asarray(y_true, dtype=float), np.asarray(p, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows = [{"mean_p": p[idx == b].mean(), "rate": y[idx == b].mean(), "n": int((idx == b).sum())}
            for b in range(bins) if (idx == b).any()]
    return pd.DataFrame(rows, columns=["mean_p", "rate", "n"])


def plot_reliability(preds: dict[str, pd.DataFrame], cfg: Config) -> plt.Figure:
    """Reliability diagram per model on frozen validation predictions; marker area = cases in the bin."""
    bins = cfg.benchmark.ece_bins
    fig, axes = plt.subplots(1, len(preds), figsize=(4.6 * len(preds), 4.4), sharex=True, sharey=True)
    for ax, (name, df) in zip(np.atleast_1d(axes), preds.items(), strict=True):
        rel = reliability_bins(df["y_true"], df["p_unstable"], bins)
        err = bm.ece(df["y_true"], df["p_unstable"], bins)
        ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1.2, zorder=1)
        ax.plot(rel["mean_p"], rel["rate"], color=PETROL, linewidth=1.5, zorder=2)
        ax.scatter(rel["mean_p"], rel["rate"], s=20 + 380 * rel["n"] / rel["n"].max(), color=PETROL,
                   edgecolor="white", linewidth=1, zorder=3, clip_on=False)
        ax.text(0.03, 0.96, f"ECE {err:.3f}", transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.set_xlim(-0.06, 1.06)
        ax.set_ylim(-0.06, 1.06)
        ax.set_aspect("equal")
        ax.set_xlabel("predicted probability of unstable", color=INK_2)
        _title(ax, name)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("observed share unstable", color=INK_2)
    fig.suptitle("Predicted probabilities against what happened (validation rows)", x=0.01, ha="left", color=INK,
                 fontsize=11)
    fig.text(0.01, 0.005, "dashed diagonal: perfectly calibrated; marker area: number of cases in the bin",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "bench_reliability.png", cfg)
    return fig


BOUNDARY_STYLE = {bm.SYMMETRIC: ("-", "o", PETROL), bm.TUNED: ("--", "s", INK_2)}


def plot_boundary_accuracy(boundary: pd.DataFrame, cfg: Config) -> plt.Figure:
    """Accuracy by quintile of |stab| (post hoc): 1 = closest to the stability boundary."""
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    n_splits = int(boundary["seed"].nunique())
    for model, (style, marker, color) in BOUNDARY_STYLE.items():
        stats = _per_seed_mean_sd(boundary[boundary["model"] == model], "quintile", "accuracy")
        x = stats.index.to_numpy(dtype=float)
        ax.errorbar(x, 100 * stats["mean"], yerr=100 * stats["sd"], linestyle=style, marker=marker, color=color,
                    elinewidth=1.2, capsize=3, linewidth=2, markersize=6, markeredgecolor="white")
        first = stats["mean"].iloc[0]
        ax.annotate(MODEL_LABELS[model], (x[0], 100 * first), xytext=(-9, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(1, int(boundary["quintile"].max()) + 1))
    ax.set_xlim(0.2, boundary["quintile"].max() + 0.3)
    ax.set_xlabel("|stab| quintile: 1 = closest to the stability boundary, 5 = farthest", color=INK_2)
    ax.set_ylabel("test accuracy (%), zoomed from 70%", color=INK_2)
    ax.set_ylim(70, 101)
    _title(ax, "Most errors fall in the fifth of grids closest to the stability boundary")
    fig.text(0.01, 0.005, "post hoc, test rows only (|stab| is never a model input); "
             + SD_NOTE.format(n=n_splits), fontsize=8, color=INK_2)
    _style(ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "bench_boundary_accuracy.png", cfg)
    return fig


def plot_importance(importance: pd.DataFrame, cfg: Config) -> plt.Figure:
    """Permutation importance of the symmetric net: accuracy lost when one input group is shuffled."""
    per_seed = importance.groupby(["seed", "group"], sort=False)["accuracy_drop"].mean().reset_index()
    stats = _per_seed_mean_sd(per_seed, "group", "accuracy_drop").sort_values("mean")
    y = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.barh(y, 100 * stats["mean"], xerr=100 * stats["sd"], height=0.55, color=PETROL, ecolor=INK_2,
            error_kw={"capsize": 3, "elinewidth": 1.2})
    for yi, (m, sd) in enumerate(zip(stats["mean"], stats["sd"], strict=True)):
        ax.annotate(f"{100 * m:.1f}", (100 * (max(m, 0) + sd), yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [GROUP_LABELS.get(g, g) for g in stats.index], fontsize=9)
    ax.set_xlabel("drop in test accuracy when the group is shuffled (percentage points)", color=INK_2)
    ax.set_xlim(0, 100 * (stats["mean"] + stats["sd"]).max() * 1.15)
    ax.xaxis.grid(True, color="#ece8e2", linewidth=0.6)
    _title(ax, "Delays and strengths drive the prediction, consumer power hardly matters")
    fig.text(0.01, 0.005, "symmetric net; " + SD_NOTE.format(n=int(per_seed["seed"].nunique()))
             + "; shuffling is repeated within each split", fontsize=8, color=INK_2)
    _style(ax)
    ax.yaxis.grid(False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "bench_importance.png", cfg)
    return fig


def draw_all(cfg: Config, train: pd.DataFrame) -> list[Path]:
    """Read ``outputs/benchmark/*.csv`` and the frozen validation predictions; draw every figure.

    ``train`` is the frozen training table (``y`` and original-unit features). Returns the PNG paths.
    """
    folder = cfg.paths.outputs_dir / "benchmark"
    read = {name: pd.read_csv(folder / f"{name}.csv")
            for name in ("models", "risk_coverage", "abstention", "boundary", "importance")}
    rule = delay_gain.fit_delay_gain_rule(train, train["y"], cfg.extended.delay_gain)
    preds = {label: pd.read_csv(cfg.paths.outputs_dir / "predictions" / f"val_{name}.csv")
             for label, name in (("course MLP (baseline)", "baseline_mlp"), ("tuned MLP", "tuned_mlp"))}
    plot_model_comparison(read["models"], cfg)
    plot_risk_coverage(read["risk_coverage"], read["abstention"], cfg)
    plot_delay_gain_histogram(train, rule, cfg)
    plot_reliability(preds, cfg)
    plot_boundary_accuracy(read["boundary"], cfg)
    plot_importance(read["importance"], cfg)
    plt.close("all")
    return sorted(cfg.plots.figures_dir.glob("bench_*.png"))
