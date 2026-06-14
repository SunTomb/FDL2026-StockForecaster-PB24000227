"""Money-flow feature transforms using same-day disclosed flow fields."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8


def add_moneyflow_features(moneyflow: pd.DataFrame) -> pd.DataFrame:
    result = moneyflow.sort_values(["ts_code", "trade_date"]).copy()
    amount = result["amount"].replace(0, np.nan) if "amount" in result.columns else pd.Series(np.nan, index=result.index)
    result["large_net_inflow_ratio"] = (result.get("buy_lg_amount", 0) - result.get("sell_lg_amount", 0)) / (amount + EPS)
    result["extra_large_net_inflow_ratio"] = (result.get("buy_elg_amount", 0) - result.get("sell_elg_amount", 0)) / (amount + EPS)
    result["main_net_inflow_ratio"] = result.get("net_mf_amount", 0) / (amount + EPS)
    result["small_order_ratio_change"] = (result.get("buy_sm_amount", 0) / (amount + EPS)).groupby(result["ts_code"]).diff()
    result["large_buy_sell_ratio"] = result.get("buy_lg_amount", 0) / (result.get("sell_lg_amount", 0) + EPS)
    result["main_net_inflow_momentum_3"] = (
        result.groupby("ts_code", group_keys=False)["main_net_inflow_ratio"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    return result.replace([np.inf, -np.inf], np.nan)
