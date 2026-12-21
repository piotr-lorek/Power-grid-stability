"""Number and table formatting shared by the report sections."""

from __future__ import annotations

import pandas as pd


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f} %"


def f(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)
