"""Training-only EDA statistics used to test effect directions (REQ-P6, D-04).

Bands follow D-07: LOW <= q(1/3), HIGH >= q(2/3), MID strictly in between,
with quantiles computed on the rows passed in (always the training rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridhybrid.config import Config

BANDS = ("low", "mid", "high")


def tercile_thresholds(values: pd.Series, cfg: Config) -> tuple[float, float]:
    """(q_low, q_high) of ``values`` at the configured quantiles."""
    q_low, q_high = np.quantile(values.to_numpy(), [cfg.expert.quantile_low, cfg.expert.quantile_high])
    return float(q_low), float(q_high)


def tercile_bands(values: pd.Series, q_low: float, q_high: float) -> pd.Series:
    """Map each value to low / mid / high (inclusive at both thresholds)."""
    band = np.where(values <= q_low, "low", np.where(values >= q_high, "high", "mid"))
    return pd.Series(pd.Categorical(band, categories=BANDS, ordered=True), index=values.index)


def unstable_rate_by_tercile(train: pd.DataFrame, col: str, cfg: Config) -> pd.DataFrame:
    """``band, n, n_unstable, unstable_rate`` for one feature on training rows."""
    q_low, q_high = tercile_thresholds(train[col], cfg)
    bands = tercile_bands(train[col], q_low, q_high)
    out = (train.groupby(bands, observed=False)["y"]
           .agg(n="size", n_unstable="sum").reset_index(names="band"))
    out["unstable_rate"] = out["n_unstable"] / out["n"]
    return out


def _direction(rates: list[float]) -> str:
    diffs = np.diff(rates)
    if (diffs > 0).all():
        return "increasing"
    if (diffs < 0).all():
        return "decreasing"
    return "non-monotone"


def direction_table(train: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per EDA feature: thresholds, rate per band, high-low gap, direction."""
    rows = []
    for col in cfg.eda.direction_features:
        q_low, q_high = tercile_thresholds(train[col], cfg)
        rates = unstable_rate_by_tercile(train, col, cfg)["unstable_rate"].tolist()
        rows.append({"feature": col, "q_low": q_low, "q_high": q_high,
                     "rate_low": rates[0], "rate_mid": rates[1], "rate_high": rates[2],
                     "gap_high_minus_low": rates[2] - rates[0],
                     "direction": _direction(rates)})
    return pd.DataFrame(rows)


def tercile_heatmap(train: pd.DataFrame, tau_col: str, g_col: str, cfg: Config
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unstable rate and count over (tau band x g band). Rows = tau, columns = g."""
    tau_b = tercile_bands(train[tau_col], *tercile_thresholds(train[tau_col], cfg))
    g_b = tercile_bands(train[g_col], *tercile_thresholds(train[g_col], cfg))
    grouped = train.groupby([tau_b.rename(tau_col), g_b.rename(g_col)], observed=False)["y"]
    rate = grouped.mean().unstack(g_col)
    count = grouped.size().unstack(g_col)
    return rate, count
