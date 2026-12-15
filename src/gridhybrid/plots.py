"""Matplotlib figures, one per function, saved as PNG to outputs/figures/.

Colours: categorical slots 1-2 of the validated reference palette (blue for
stable, orange for unstable, fixed per class, never by rank) and a single-hue
blue ramp for rates. Text uses neutral inks, never series colours.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from gridhybrid.config import Config

CLASS_COLORS = {0: "#257de0", 1: "#f47230"}  # stable, unstable
CLASS_NAMES = {0: "stable", 1: "unstable"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, name: str, cfg: Config) -> Path:
    path = cfg.plots.figures_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg.plots.dpi, bbox_inches="tight", facecolor="white")
    return path


def plot_class_balance(counts: pd.DataFrame, cfg: Config) -> plt.Figure:
    """Grouped bars of stable / unstable counts per split, from the split-count table."""
    parts = counts[counts["split"] != "all"]
    x = np.arange(len(parts))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for offset, (cls, col) in zip((-width / 2, width / 2), ((0, "n_stable"), (1, "n_unstable"))):
        bars = ax.bar(x + offset, parts[col], width - 0.02, color=CLASS_COLORS[cls],
                      label=CLASS_NAMES[cls])
        ax.bar_label(bars, fontsize=8, color=INK, padding=2)
    ax.set_xticks(x, parts["split"])
    ax.set_ylabel("rows", color=INK_2)
    ax.set_title("Class counts per split", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    _save(fig, "eda_class_balance.png", cfg)
    return fig


def plot_feature_histograms(train: pd.DataFrame, features: list[str], cfg: Config) -> plt.Figure:
    """Per-class histograms of every input on the training rows (small multiples)."""
    ncols = 5
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.4 * nrows))
    for ax, col in zip(axes.flat, features):
        bins = np.histogram_bin_edges(train[col], bins=cfg.eda.histogram_bins)
        for cls in (0, 1):
            vals = train.loc[train["y"] == cls, col]
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.25,
                    color=CLASS_COLORS[cls])
            ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.5,
                    color=CLASS_COLORS[cls], label=CLASS_NAMES[cls])
        ax.set_title(col, color=INK, fontsize=9, loc="left")
        ax.set_yticks([])
        _style(ax)
    for ax in list(axes.flat)[len(features):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("Training inputs by class (density)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    _save(fig, "eda_histograms.png", cfg)
    return fig


def plot_tercile_rates(directions: pd.DataFrame, base_rate: float, cfg: Config) -> plt.Figure:
    """Unstable rate in the low / mid / high tercile of each EDA feature (train)."""
    n = len(directions)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n, 3.2), sharey=True)
    for ax, (_, row) in zip(np.atleast_1d(axes), directions.iterrows()):
        rates = [row["rate_low"], row["rate_mid"], row["rate_high"]]
        bars = ax.bar(["low", "mid", "high"], rates, width=0.6, color=CLASS_COLORS[1])
        ax.bar_label(bars, labels=[f"{r:.0%}" for r in rates], fontsize=8, color=INK, padding=2)
        ax.axhline(base_rate, color=INK_2, linestyle="--", linewidth=1)
        ax.set_title(f"{row['feature']}\n{row['direction']}", color=INK, fontsize=9, loc="left")
        ax.set_ylim(0, 1)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("unstable rate (train)", color=INK_2)
    fig.suptitle(f"Unstable rate by training tercile (dashed: train base rate {base_rate:.1%})",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    _save(fig, "eda_tercile_rates.png", cfg)
    return fig


def plot_tercile_heatmap(rate: pd.DataFrame, count: pd.DataFrame, name: str, cfg: Config) -> plt.Figure:
    """3x3 heat map of the unstable rate over (tau tercile x g tercile), annotated with n."""
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(rate.to_numpy(dtype=float), cmap=SEQ_BLUE, vmin=0, vmax=1, origin="lower")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            value = rate.iat[i, j]
            ax.text(j, i, f"{value:.0%}\nn={count.iat[i, j]}", ha="center", va="center", fontsize=8,
                    color="white" if value > 0.55 else INK)
    ax.set_xticks(range(rate.shape[1]), rate.columns.astype(str))
    ax.set_yticks(range(rate.shape[0]), rate.index.astype(str))
    ax.set_xlabel(f"{rate.columns.name} tercile", color=INK_2)
    ax.set_ylabel(f"{rate.index.name} tercile", color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.set_title("Unstable rate (train)", color=INK, fontsize=10, loc="left")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7, colors=INK_2)
    fig.tight_layout()
    _save(fig, name, cfg)
    return fig


# --- Report figures (M6) -------------------------------------------------------

LOSS_COLORS = {"train_loss": "#257de0", "val_loss": "#f47230"}   # categorical slots 1-2
OUTCOME_COLORS = {"correct": "#257de0", "incorrect": "#f47230", "review": "#c2c2c2"}


def plot_loss_curves(histories: dict[str, pd.DataFrame], cfg: Config) -> plt.Figure:
    """Figure 1: train and validation BCE by epoch, one panel per model (shared y-axis).

    No best-epoch marker: the lab set-up has no early stopping (D-08).
    """
    fig, axes = plt.subplots(1, len(histories), figsize=(5.2 * len(histories), 3.6), sharey=True)
    for ax, (title, h) in zip(np.atleast_1d(axes), histories.items()):
        for col, label in (("train_loss", "train"), ("val_loss", "validation")):
            ax.plot(h["epoch"], h[col], color=LOSS_COLORS[col], linewidth=2, label=label)
            ax.annotate(f"{h[col].iloc[-1]:.3f}", (h["epoch"].iloc[-1], h[col].iloc[-1]),
                        xytext=(4, 6 if col == "val_loss" else -10), textcoords="offset points",
                        fontsize=8, color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("epoch (full batch)", color=INK_2)
        ax.set_xlim(0, h["epoch"].max() * 1.08)
        _style(ax)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("BCE loss", color=INK_2)
    first.legend(frameon=False, fontsize=8)
    fig.suptitle("Training and validation loss", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    _save(fig, "loss_curves.png", cfg)
    return fig


def plot_outcomes_stacked(results: pd.DataFrame, cfg: Config, name: str = "outcomes_stacked.png",
                          title: str = "Test outcomes per system") -> plt.Figure:
    """Figure 2: one bar per system (table order), stacked correct / incorrect / review counts."""
    labels = results["label"].tolist()
    stacks = {"correct": results["correct"].to_numpy(), "incorrect": results["incorrect"].to_numpy(),
              "review": results["reviews"].to_numpy()}
    n = int(results["n"].iloc[0])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bottom = np.zeros(len(labels))
    for key, values in stacks.items():
        bars = ax.bar(x, values, bottom=bottom, width=0.6, color=OUTCOME_COLORS[key], label=key,
                      edgecolor="white", linewidth=2)
        for bar, v, b in zip(bars, values, bottom):
            if v >= 0.03 * n:
                ax.text(bar.get_x() + bar.get_width() / 2, b + v / 2, str(int(v)), ha="center", va="center",
                        fontsize=8, color="white" if key == "correct" else INK)
        bottom += values
    for xi in x:
        ax.text(xi, n * 1.01, f"N={n}", ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("test cases", color=INK_2)
    ax.set_ylim(0, n * 1.1)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _style(ax)
    fig.tight_layout()
    _save(fig, name, cfg)
    return fig
