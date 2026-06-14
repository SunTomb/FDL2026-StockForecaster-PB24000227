"""Stock-pool filtering utilities for no-leakage daily samples."""

from __future__ import annotations

import pandas as pd


def _to_date(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series.astype(str), format="%Y%m%d")


def filter_stock_pool(daily: pd.DataFrame, basic: pd.DataFrame, st: pd.DataFrame | None = None, min_list_days: int = 60) -> pd.DataFrame:
    result = daily.copy()
    result["trade_date"] = _to_date(result["trade_date"])

    basic_dates = basic.copy()
    basic_dates["list_date"] = _to_date(basic_dates["list_date"])
    result = result.merge(basic_dates[["ts_code", "market", "list_date"]], on="ts_code", how="left")

    result = result[result["market"] != "北交所"]
    result = result[result["vol"].fillna(0) > 0]
    result = result[(result["trade_date"] - result["list_date"]).dt.days >= min_list_days]

    if st is not None and not st.empty:
        st_dates = st.copy()
        st_dates["trade_date"] = _to_date(st_dates["trade_date"])
        st_keys = st_dates[["ts_code", "trade_date"]].drop_duplicates()
        result = result.merge(st_keys.assign(_is_st=True), on=["ts_code", "trade_date"], how="left")
        result = result[result["_is_st"].isna()].drop(columns="_is_st")

    return result.drop(columns=["market", "list_date"]).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
