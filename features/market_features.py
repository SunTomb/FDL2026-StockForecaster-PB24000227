"""Market index state features by trade date."""

from __future__ import annotations

import pandas as pd


def _safe_code(code: str) -> str:
    return code.replace(".", "_")


def build_market_features(market: pd.DataFrame) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for code, group in market.sort_values(["ts_code", "trade_date"]).groupby("ts_code"):
        suffix = _safe_code(str(code))
        frame = group[["trade_date", "close", "amount"]].copy()
        frame[f"market_ret_{suffix}"] = frame["close"].pct_change()
        for window in [5, 10, 20]:
            frame[f"market_mom_{window}_{suffix}"] = frame["close"] / frame["close"].shift(window) - 1
        frame[f"market_amount_chg_{suffix}"] = frame["amount"].pct_change()
        frame[f"market_volatility_5_{suffix}"] = frame[f"market_ret_{suffix}"].rolling(5, min_periods=2).std()
        pieces.append(frame.drop(columns=["close", "amount"]))

    if not pieces:
        return pd.DataFrame(columns=["trade_date"])

    result = pieces[0]
    for piece in pieces[1:]:
        result = result.merge(piece, on="trade_date", how="outer")
    return result.sort_values("trade_date").reset_index(drop=True)
