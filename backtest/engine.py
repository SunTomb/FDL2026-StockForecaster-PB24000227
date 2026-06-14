"""Simple close-to-close backtest engine with cash-aware portfolio weights."""

from __future__ import annotations

import pandas as pd

from backtest.strategy import make_strategy_portfolio


def run_backtest(
    predictions: pd.DataFrame,
    returns: pd.DataFrame,
    n_stocks: int = 15,
    k_turnover: int = 3,
    initial_capital: float = 1_000_000.0,
    min_exposure: float = 1.0,
    max_exposure: float = 1.0,
    max_weight: float | None = None,
) -> pd.DataFrame:
    pred = predictions.copy()
    ret = returns.copy()
    pred["trade_date"] = pd.to_datetime(pred["trade_date"])
    ret["trade_date"] = pd.to_datetime(ret["trade_date"])
    if "label" in pred.columns:
        pred = pred.drop(columns=["label"])
    data = pred.merge(ret[["trade_date", "ts_code", "label"]], on=["trade_date", "ts_code"], how="left")

    equity = initial_capital
    previous: list[str] = []
    rows: list[dict[str, object]] = []
    for date, day in data.sort_values("trade_date").groupby("trade_date"):
        portfolio = make_strategy_portfolio(
            day[["ts_code", "score"]],
            previous_holdings=previous,
            n_stocks=n_stocks,
            k_turnover=k_turnover,
            min_exposure=min_exposure,
            max_exposure=max_exposure,
            max_weight=max_weight,
        )
        holdings = portfolio["holdings"]
        weights = portfolio["weights"]
        day_returns = day.set_index("ts_code").reindex(holdings)["label"].fillna(0.0)
        daily_return = float(sum(float(weights[code]) * float(day_returns.loc[code]) for code in holdings))
        equity *= 1 + daily_return
        weight_text = ",".join(f"{code}:{float(weights[code]):.6f}" for code in holdings)
        rows.append(
            {
                "trade_date": date,
                "equity": equity,
                "daily_return": daily_return,
                "holdings": ",".join(holdings),
                "target_exposure": portfolio["target_exposure"],
                "invested_weight": portfolio["invested_weight"],
                "cash_weight": portfolio["cash_weight"],
                "weights": weight_text,
            }
        )
        previous = holdings
    return pd.DataFrame(rows)
