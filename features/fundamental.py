"""Fundamental feature transforms and same-day cross-sectional ranks."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8


def add_fundamental_features(metric: pd.DataFrame) -> pd.DataFrame:
    result = metric.sort_values(["trade_date", "ts_code"]).copy()
    for column in ["pe_ttm", "pb", "ps_ttm", "total_mv", "circ_mv"]:
        if column in result.columns:
            result[f"log_{column}"] = np.log(result[column].clip(lower=0) + 1)
            result[f"rank_{column}"] = result.groupby("trade_date")[column].rank(pct=True)

    if "turnover_rate" in result.columns:
        result["turnover_rate_ma5"] = (
            result.sort_values(["ts_code", "trade_date"])
            .groupby("ts_code", group_keys=False)["turnover_rate"]
            .rolling(5, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return result.replace([np.inf, -np.inf], np.nan)
