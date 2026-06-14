"""Backtest visualization placeholders for report generation."""

from __future__ import annotations

import pandas as pd


def equity_curve_frame(curve: pd.DataFrame) -> pd.DataFrame:
    return curve[["trade_date", "equity", "daily_return"]].copy()
