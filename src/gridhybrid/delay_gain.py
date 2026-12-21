"""A physics-based rule on the delay-gain product.

Each node reacts to the price after a delay ``tau`` with strength ``gamma``; the sum over the
four nodes of ``tau_i * gamma_i`` measures how strong and how late the feedback is. The rule
cuts that one number at training quantiles: a high value is unstable, a low value is stable
if the training data show the stable side is precise enough, anything between is uncertain.
Fit on training rows only; nothing here reads or writes files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gridhybrid.config import DelayGainConfig
from gridhybrid.constants import UNCERTAIN

_NODES = (1, 2, 3, 4)


def delay_gain(df: pd.DataFrame) -> np.ndarray:
    """``sum_i tau_i * g_i`` over the four nodes, in original units (s * s^-1)."""
    return sum(df[f"tau{i}"].to_numpy(dtype=float) * df[f"g{i}"].to_numpy(dtype=float) for i in _NODES)


@dataclass(frozen=True)
class DelayGainRule:
    unstable_cutoff: float                   # value >= this -> 1
    stable_cutoff: float | None              # value <= this -> 0; None = the stable side is empty
    stable_quantile: float | None            # grid quantile that gave ``stable_cutoff``

    def predict(self, df: pd.DataFrame) -> list[int | str]:
        """0, 1 or ``"uncertain"`` per row, in the format ``hybrid.decide`` expects."""
        out: list[int | str] = []
        for v in delay_gain(df):
            if v >= self.unstable_cutoff:
                out.append(1)
            elif self.stable_cutoff is not None and v <= self.stable_cutoff:
                out.append(0)
            else:
                out.append(UNCERTAIN)
        return out


def fit_delay_gain_rule(train: pd.DataFrame, y: Sequence[int], cfg: DelayGainConfig) -> DelayGainRule:
    """Fit the cut-offs on training rows (``y = 1`` is unstable).

    Unstable side: the ``cfg.quantile_unstable`` quantile of the training values. Stable side: the
    largest grid quantile whose "value <= quantile" rows are at least ``cfg.min_stable_precision``
    stable; if none qualifies the stable side is empty.
    """
    values = delay_gain(train)
    y = np.asarray(y)
    if len(values) != len(y):
        raise ValueError("train and y must have the same length")
    chosen: tuple[float, float] | None = None
    for q in cfg.stable_quantiles:
        cutoff = float(np.quantile(values, q))
        selected = values <= cutoff
        if selected.any() and (y[selected] == 0).mean() >= cfg.min_stable_precision:
            chosen = (q, cutoff)                 # grid is ascending: the last hit is the largest
    return DelayGainRule(unstable_cutoff=float(np.quantile(values, cfg.quantile_unstable)),
                         stable_cutoff=None if chosen is None else chosen[1],
                         stable_quantile=None if chosen is None else chosen[0])
