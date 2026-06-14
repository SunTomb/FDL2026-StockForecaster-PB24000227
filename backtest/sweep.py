"""Strategy parameter sweep utilities."""

from __future__ import annotations

import pandas as pd

from backtest.engine import run_backtest
from backtest.metrics import calculate_metrics


def run_strategy_sweep(
    predictions: pd.DataFrame,
    returns: pd.DataFrame,
    n_stocks_values: list[int],
    k_turnover_values: list[int],
    exposure_ranges: list[tuple[float, float]],
    max_weight_values: list[float | None],
    initial_capital: float = 1_000_000.0,
) -> pd.DataFrame:
    rows: list[dict[str, float | int | None]] = []
    for n_stocks in n_stocks_values:
        for k_turnover in k_turnover_values:
            for min_exposure, max_exposure in exposure_ranges:
                for max_weight in max_weight_values:
                    curve = run_backtest(
                        predictions,
                        returns,
                        n_stocks=n_stocks,
                        k_turnover=k_turnover,
                        initial_capital=initial_capital,
                        min_exposure=min_exposure,
                        max_exposure=max_exposure,
                        max_weight=max_weight,
                    )
                    metrics = calculate_metrics(curve)
                    rows.append(
                        {
                            "n_stocks": n_stocks,
                            "k_turnover": k_turnover,
                            "min_exposure": min_exposure,
                            "max_exposure": max_exposure,
                            "max_weight": max_weight,
                            **metrics,
                        }
                    )
    return pd.DataFrame(rows)
