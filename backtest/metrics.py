"""Backtest performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_metrics(curve: pd.DataFrame, risk_free_rate: float = 0.03) -> dict[str, float]:
    if curve.empty:
        return {"total_return": 0.0, "annual_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}

    equity = curve["equity"].astype(float)
    daily_returns = curve["daily_return"].astype(float)
    total_return = equity.iloc[-1] / equity.iloc[0] - 1 if len(equity) > 1 else 0.0
    annual_return = (equity.iloc[-1] / equity.iloc[0]) ** (252 / max(len(equity) - 1, 1)) - 1 if len(equity) > 1 else 0.0
    annual_vol = daily_returns.std(ddof=0) * np.sqrt(252)
    sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0.0
    drawdown = equity / equity.cummax() - 1
    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(abs(drawdown.min())),
    }
