"""Technical indicators computed from current and historical daily bars."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8


def _grouped(frame: pd.DataFrame) -> pd.core.groupby.DataFrameGroupBy:
    return frame.sort_values(["ts_code", "trade_date"]).groupby("ts_code", group_keys=False)


def add_technical_features(
    daily: pd.DataFrame,
    ma_windows: list[int] | None = None,
    roc_windows: list[int] | None = None,
    volatility_windows: list[int] | None = None,
) -> pd.DataFrame:
    result = daily.sort_values(["ts_code", "trade_date"]).copy()
    ma_windows = ma_windows or [5, 10, 20, 60]
    roc_windows = roc_windows or [5, 10, 20]
    volatility_windows = volatility_windows or [5, 10, 20]
    grouped = _grouped(result)

    previous_close = grouped["close"].shift(1)
    result["ret_1d"] = result["close"] / previous_close - 1
    result["log_ret_1d"] = np.log(result["close"] / previous_close)

    for window in ma_windows:
        ma = grouped["close"].rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
        result[f"ma{window}_bias"] = result["close"] / (ma + EPS) - 1

    for window in roc_windows:
        result[f"roc_{window}"] = result["close"] / grouped["close"].shift(window) - 1

    for window in volatility_windows:
        result[f"volatility_{window}"] = (
            result.groupby("ts_code", group_keys=False)["ret_1d"]
            .rolling(window, min_periods=2)
            .std()
            .reset_index(level=0, drop=True)
        )

    ema12 = grouped["close"].transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema26 = grouped["close"].transform(lambda x: x.ewm(span=26, adjust=False).mean())
    result["dif"] = ema12 - ema26
    result["dea"] = result.groupby("ts_code", group_keys=False)["dif"].transform(lambda x: x.ewm(span=9, adjust=False).mean())
    result["macd"] = 2 * (result["dif"] - result["dea"])

    delta = grouped["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    for window in [6, 14]:
        avg_gain = gain.groupby(result["ts_code"], group_keys=False).rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
        avg_loss = loss.groupby(result["ts_code"], group_keys=False).rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
        result[f"rsi_{window}"] = 100 - 100 / (1 + avg_gain / (avg_loss + EPS))

    low_min = grouped["low"].rolling(9, min_periods=1).min().reset_index(level=0, drop=True)
    high_max = grouped["high"].rolling(9, min_periods=1).max().reset_index(level=0, drop=True)
    result["kdj_k"] = 100 * (result["close"] - low_min) / (high_max - low_min + EPS)
    result["kdj_d"] = result.groupby("ts_code", group_keys=False)["kdj_k"].transform(lambda x: x.ewm(alpha=1 / 3, adjust=False).mean())
    result["kdj_j"] = 3 * result["kdj_k"] - 2 * result["kdj_d"]

    mid = grouped["close"].rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
    std = grouped["close"].rolling(20, min_periods=2).std().reset_index(level=0, drop=True)
    upper = mid + 2 * std
    lower = mid - 2 * std
    result["boll_upper_bias"] = result["close"] / (upper + EPS) - 1
    result["boll_lower_bias"] = result["close"] / (lower + EPS) - 1
    result["boll_width"] = (upper - lower) / (mid + EPS)

    prev_close = previous_close.fillna(result["close"])
    true_range = pd.concat(
        [(result["high"] - result["low"]), (result["high"] - prev_close).abs(), (result["low"] - prev_close).abs()], axis=1
    ).max(axis=1)
    result["atr_14"] = true_range.groupby(result["ts_code"], group_keys=False).rolling(14, min_periods=1).mean().reset_index(level=0, drop=True)

    vol_ma5 = grouped["vol"].rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    result["volume_ratio_5"] = result["vol"] / (vol_ma5 + EPS)
    result["amount_change_1d"] = result["amount"] / grouped["amount"].shift(1) - 1
    result["vwap_bias"] = result["close"] / (result["vwap"] + EPS) - 1
    return result
