"""Feature engineering pipeline for daily model matrix construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.fundamental import add_fundamental_features
from features.label import add_forward_return_label
from features.moneyflow import add_moneyflow_features
from features.technical import add_technical_features

KEYS = ["ts_code", "trade_date"]


def build_feature_matrix(
    daily: pd.DataFrame,
    metric: pd.DataFrame | None = None,
    moneyflow: pd.DataFrame | None = None,
    horizon: int = 1,
    execution_lag: int = 1,
) -> pd.DataFrame:
    result = add_technical_features(daily)

    if metric is not None and not metric.empty:
        metric_features = add_fundamental_features(metric)
        result = result.merge(metric_features, on=KEYS, how="left", suffixes=("", "_fundamental"))

    if moneyflow is not None and not moneyflow.empty:
        flow_features = add_moneyflow_features(moneyflow)
        duplicate_columns = [column for column in flow_features.columns if column not in KEYS and column in result.columns]
        flow_features = flow_features.drop(columns=duplicate_columns)
        result = result.merge(flow_features, on=KEYS, how="left")

    labels = add_forward_return_label(daily[["ts_code", "trade_date", "close"]], horizon=horizon, execution_lag=execution_lag)
    result = result.merge(labels[KEYS + ["label"]], on=KEYS, how="left")
    return result.sort_values(KEYS).replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
