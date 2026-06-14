"""Daily prediction ranking and export helpers."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtest.strategy import make_strategy_portfolio


def make_recommendations(
    scores: pd.DataFrame,
    trade_date: str | pd.Timestamp,
    top_k: int = 15,
    capital: float | None = None,
    min_exposure: float = 1.0,
    max_exposure: float = 1.0,
    max_weight: float | None = None,
) -> pd.DataFrame:
    ranked = scores.sort_values("score", ascending=False).head(top_k).copy()
    ranked = ranked.drop(columns=[column for column in ("trade_date", "rank") if column in ranked.columns])
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    ranked.insert(0, "trade_date", pd.to_datetime(str(trade_date), format="%Y%m%d"))
    if capital is None:
        return ranked[["trade_date", "rank", "ts_code", "score"]].reset_index(drop=True)

    portfolio = make_strategy_portfolio(
        scores,
        n_stocks=top_k,
        k_turnover=top_k,
        min_exposure=min_exposure,
        max_exposure=max_exposure,
        max_weight=max_weight,
    )
    weights = portfolio["weights"]
    ranked["weight"] = ranked["ts_code"].astype(str).map(weights).fillna(0.0)
    ranked["target_amount"] = ranked["weight"] * float(capital)
    return ranked[["trade_date", "rank", "ts_code", "score", "weight", "target_amount"]].reset_index(drop=True)


def export_recommendations(recommendations: pd.DataFrame, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    recommendations.to_csv(output, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create daily stock recommendations from prediction scores")
    parser.add_argument("--scores", required=True, help="CSV with ts_code and score columns")
    parser.add_argument("--date", required=True, help="Signal date in YYYYMMDD format")
    parser.add_argument("--top_k", type=int, default=15)
    parser.add_argument("--capital", type=float, default=None)
    parser.add_argument("--min_exposure", type=float, default=1.0)
    parser.add_argument("--max_exposure", type=float, default=1.0)
    parser.add_argument("--max_weight", type=float, default=None)
    parser.add_argument("--output", default="results/daily_recommendations.csv")
    args = parser.parse_args()

    scores = pd.read_csv(args.scores)
    recommendations = make_recommendations(
        scores,
        trade_date=args.date,
        top_k=args.top_k,
        capital=args.capital,
        min_exposure=args.min_exposure,
        max_exposure=args.max_exposure,
        max_weight=args.max_weight,
    )
    export_recommendations(recommendations, args.output)


if __name__ == "__main__":
    main()
