"""Forward-return labels aligned to next-day execution."""

from __future__ import annotations

import pandas as pd


def add_forward_return_label(daily: pd.DataFrame, horizon: int = 1, execution_lag: int = 1) -> pd.DataFrame:
    result = daily.sort_values(["ts_code", "trade_date"]).copy()
    grouped_close = result.groupby("ts_code")["close"]
    entry = grouped_close.shift(-execution_lag)
    exit_price = grouped_close.shift(-(execution_lag + horizon))
    result["label"] = exit_price / entry - 1
    return result
