"""Backtest CLI placeholder for generated prediction scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtest.engine import run_backtest
from backtest.metrics import calculate_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run equal-weight backtest from prediction and return CSV files")
    parser.add_argument("--predictions", required=True, help="CSV with trade_date, ts_code, score")
    parser.add_argument("--returns", required=True, help="CSV with trade_date, ts_code, label")
    parser.add_argument("--output", default="results/backtest_curve.csv")
    parser.add_argument("--n_stocks", type=int, default=15)
    parser.add_argument("--k_turnover", type=int, default=3)
    parser.add_argument("--initial_capital", type=float, default=1_000_000.0)
    parser.add_argument("--min_exposure", type=float, default=1.0)
    parser.add_argument("--max_exposure", type=float, default=1.0)
    parser.add_argument("--max_weight", type=float, default=None)
    args = parser.parse_args()

    curve = run_backtest(
        pd.read_csv(args.predictions),
        pd.read_csv(args.returns),
        n_stocks=args.n_stocks,
        k_turnover=args.k_turnover,
        initial_capital=args.initial_capital,
        min_exposure=args.min_exposure,
        max_exposure=args.max_exposure,
        max_weight=args.max_weight,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(output, index=False)
    print(calculate_metrics(curve))


if __name__ == "__main__":
    main()
