"""Matplotlib figures, one per function, saved as PNG to outputs/figures/.

Colours: one shared palette for every figure (the block below). Two
categorical hues do all identity work, always in the same roles: petrol for
slot 1 (stable / train / correct) and terracotta for slot 2 (unstable /
validation / incorrect). "Review" is a warm stone neutral, not a third hue.
Rates use a single-hue terracotta ramp, so "more unstable" reads as "more of
the unstable colour". Text uses neutral inks, never series colours.

Validated with the dataviz palette checks (OKLCH lightness band, chroma >= 0.10,
CVD separation): petrol vs terracotta dE 15.7 under protanopia, 25.5 normal
vision; white labels inside both fills reach >= 4.4:1. The ramp is monotone in
lightness with a single hue.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from gridhybrid.config import Config

# --- Shared palette (every figure) ----------------------------------------------
PETROL = "#00809e"        # categorical slot 1
TERRACOTTA = "#c4562f"    # categorical slot 2
PETROL_TINT = "#e0f0f3"   # light node fills in the grid diagram
TERRACOTTA_TINT = "#f8e8e1"
STONE = "#cfc8bd"         # neutral for "review" (no decision), not a series hue
INK = "#1f2326"           # titles, values, in-fill labels on light fills
INK_2 = "#5f646a"         # axis labels and ticks (5.97:1 on white)
GRID = "#ece8e2"
AXIS = "#c9c2b7"
ON_FILL = "#ffffff"       # labels inside petrol / terracotta fills
SEQ_TERRACOTTA = LinearSegmentedColormap.from_list(
    "seq_terracotta", ["#f0cdb9", "#e6ad8e", "#d98c66", "#c96b42", "#a54e2c", "#76351f"])

CLASS_COLORS = {0: PETROL, 1: TERRACOTTA}  # stable, unstable
CLASS_NAMES = {0: "stable", 1: "unstable"}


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
    for offset, (cls, col) in zip((-width / 2, width / 2), ((0, "n_stable"), (1, "n_unstable")), strict=True):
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
    for ax, col in zip(axes.flat, features, strict=False):   # grid may have spare cells
        bins = np.histogram_bin_edges(train[col], bins=cfg.eda.histogram_bins)
        for cls in (0, 1):
            vals = train.loc[train["y"] == cls, col]
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.14,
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
    for ax, (_, row) in zip(np.atleast_1d(axes), directions.iterrows(), strict=True):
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
    im = ax.imshow(rate.to_numpy(dtype=float), cmap=SEQ_TERRACOTTA, vmin=0, vmax=1, origin="lower")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            value = rate.iat[i, j]
            ax.text(j, i, f"{value:.0%}\nn={count.iat[i, j]}", ha="center", va="center", fontsize=8,
                    color=ON_FILL if value > 0.55 else INK)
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

LOSS_COLORS = {"train_loss": PETROL, "val_loss": TERRACOTTA}   # categorical slots 1-2
OUTCOME_COLORS = {"correct": PETROL, "incorrect": TERRACOTTA, "review": STONE}


def plot_loss_curves(histories: dict[str, pd.DataFrame], cfg: Config) -> plt.Figure:
    """Figure 1: train and validation BCE by epoch, one panel per model (shared y-axis).

    No best-epoch marker: the lab set-up has no early stopping.
    """
    fig, axes = plt.subplots(1, len(histories), figsize=(5.2 * len(histories), 3.6), sharey=True)
    for ax, (title, h) in zip(np.atleast_1d(axes), histories.items(), strict=True):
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
        for bar, v, b in zip(bars, values, bottom, strict=True):
            if v >= 0.03 * n:
                ax.text(bar.get_x() + bar.get_width() / 2, b + v / 2, str(int(v)), ha="center", va="center",
                        fontsize=8, color=INK if key == "review" else ON_FILL)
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


# --- Presentation figures (notebook) -------------------------------------------

def plot_grid_model(cfg: Config) -> plt.Figure:
    """The simulated system: the 4-node star grid (left) and the delayed feedback loop (right)."""
    fig, (star, loop) = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1, 1.5])
    nodes = {2: (0, 1), 3: (-0.87, -0.5), 4: (0.87, -0.5)}
    for x, y in nodes.values():
        star.plot([0, x], [0, y], color=INK_2, linewidth=1.5, zorder=1)
    for k, (x, y) in {1: (0, 0), **nodes}.items():
        star.scatter(x, y, s=1300, zorder=2, linewidth=2, facecolor=TERRACOTTA_TINT if k == 1 else PETROL_TINT,
                     edgecolor=CLASS_COLORS[1] if k == 1 else CLASS_COLORS[0])
        star.text(x, y, str(k), ha="center", va="center", fontsize=13, color=INK, zorder=3)
        beside = k == 2                                  # below node 2 runs its line
        star.text(x + 0.27 * beside, y - 0.33 * (not beside), "producer" if k == 1 else "consumer",
                  ha="left" if beside else "center", va="center", fontsize=9, color=INK_2, zorder=3)
    star.set(xlim=(-1.5, 1.5), ylim=(-1.1, 1.35), aspect="equal")
    star.set_title("The grid: one producer, three consumers", color=INK, fontsize=11, loc="left")

    boxes = {"imbalance": (0, 1, "power imbalance"), "frequency": (2, 1, "grid frequency\nchanges"),
             "price": (2, 0, "read as a\nprice signal"), "power": (0, 0, "node changes its power\n(strength γ)")}
    for x, y, text in boxes.values():
        loop.text(x, y, text, ha="center", va="center", fontsize=10, color=INK,
                  bbox={"boxstyle": "round,pad=0.6", "facecolor": "white", "edgecolor": AXIS})
    arrow = {"arrowstyle": "-|>", "color": INK_2, "linewidth": 1.5, "shrinkA": 0, "shrinkB": 0}
    for start, end in (((0.62, 1), (1.45, 1)), ((2, 0.72), (2, 0.28)), ((1.5, 0), (0.78, 0)), ((0, 0.28), (0, 0.78))):
        loop.annotate("", xy=end, xytext=start, arrowprops=arrow)
    loop.text(1.14, 0.08, "delay τ", ha="center", fontsize=10, color=INK)
    loop.set(xlim=(-0.95, 2.6), ylim=(-0.45, 1.4))
    loop.set_title("The feedback loop: a late, strong reaction feeds the swing", color=INK, fontsize=11, loc="left")
    for ax in (star, loop):
        ax.axis("off")
    fig.tight_layout()
    _save(fig, "grid_model.png", cfg)
    return fig


def plot_coverage_accuracy(results: pd.DataFrame, no_rules: pd.DataFrame, cfg: Config) -> plt.Figure:
    """Coverage vs accuracy on decided test cases: five systems (filled) and the no-rules variants (open)."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sys_rows = results.set_index("system")
    open_rows = no_rules[no_rules["label"].str.contains("no rules")].reset_index(drop=True)
    blue, orange = CLASS_COLORS[0], CLASS_COLORS[1]
    marker = {"baseline_mlp": ("o", blue), "tuned_mlp": ("o", blue), "expert": ("s", INK_2),
              "baseline_hybrid": ("D", orange), "tuned_hybrid": ("D", orange)}
    offset = {"baseline_mlp": (-10, 0, "right"), "tuned_mlp": (0, -16, "center"), "expert": (10, 0, "left"),
              "baseline_hybrid": (10, 0, "left"), "tuned_hybrid": (-2, -18, "center")}

    def point(row):
        return 100 * row["coverage"], 100 * row["accuracy_decided"]

    def label(xy, text, dx, dy, ha):
        ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=9, color=INK)

    for (_, o), hyb in zip(open_rows.iterrows(), ("baseline_hybrid", "tuned_hybrid"), strict=True):
        a, b = point(o), point(sys_rows.loc[hyb])
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK_2, linestyle=":", linewidth=1.2, zorder=1)
        ax.scatter(*a, s=70, facecolor="white", edgecolor=blue, linewidth=2, zorder=3)
        label(a, o["label"].replace(" + review band, no rules", " with review band, no rules"), 0, 15, "center")
    for name, (shape, color) in marker.items():
        row = sys_rows.loc[name]
        ax.scatter(*point(row), s=70, marker=shape, color=color, edgecolor="white", linewidth=1, zorder=2)
        dx, dy, ha = offset[name]
        label(point(row), row["label"], dx, dy, ha)
    ax.set(xlim=(20, 112), ylim=(80, 101.5))
    ax.set_xticks(range(20, 101, 20))
    ax.set_yticks(range(80, 101, 5))
    ax.set_xlabel("coverage: share of cases decided (%)", color=INK_2)
    ax.set_ylabel("accuracy on decided cases (%)", color=INK_2)
    ax.set_title("Test set: up and to the right is better", color=INK, fontsize=11, loc="left")
    _style(ax)
    fig.tight_layout()
    _save(fig, "coverage_accuracy.png", cfg)
    return fig
