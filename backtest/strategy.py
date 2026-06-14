"""Daily top-score portfolio selection strategy."""

from __future__ import annotations

import pandas as pd


def select_holdings(scores: pd.DataFrame, previous_holdings: list[str] | None = None, n_stocks: int = 15, k_turnover: int = 3) -> list[str]:
    previous_holdings = previous_holdings or []
    ranked = scores.sort_values("score", ascending=False)["ts_code"].astype(str).tolist()
    retained = [code for code in previous_holdings if code in ranked[:n_stocks]][: max(n_stocks - k_turnover, 0)]
    selected = retained.copy()
    for code in ranked:
        if code not in selected:
            selected.append(code)
        if len(selected) >= n_stocks:
            break
    return selected


def calculate_signal_exposure(
    scores: pd.DataFrame,
    n_stocks: int = 15,
    min_exposure: float = 0.8,
    max_exposure: float = 1.0,
) -> float:
    if scores.empty or n_stocks <= 0:
        return float(min_exposure)
    if max_exposure <= min_exposure:
        return float(min_exposure)

    top_scores = scores.sort_values("score", ascending=False).head(n_stocks)["score"].astype(float)
    if top_scores.empty:
        return float(min_exposure)

    positive_ratio = float((top_scores > 0).mean())
    mean_score = float(top_scores.mean())
    score_strength = max(0.0, min(mean_score / 0.05, 1.0))
    signal_strength = 0.5 * positive_ratio + 0.5 * score_strength
    return float(min_exposure + (max_exposure - min_exposure) * signal_strength)


def allocate_equal_weights(
    holdings: list[str],
    target_exposure: float,
    max_weight: float | None = None,
) -> dict[str, float]:
    if not holdings:
        return {}

    invested_weight = float(target_exposure)
    if max_weight is not None:
        invested_weight = min(invested_weight, float(max_weight) * len(holdings))

    per_stock_weight = invested_weight / len(holdings)
    return {code: per_stock_weight for code in holdings}


def make_strategy_portfolio(
    scores: pd.DataFrame,
    previous_holdings: list[str] | None = None,
    n_stocks: int = 15,
    k_turnover: int = 3,
    min_exposure: float = 1.0,
    max_exposure: float = 1.0,
    max_weight: float | None = None,
) -> dict[str, object]:
    holdings = select_holdings(scores, previous_holdings=previous_holdings, n_stocks=n_stocks, k_turnover=k_turnover)
    target_exposure = calculate_signal_exposure(scores, n_stocks=n_stocks, min_exposure=min_exposure, max_exposure=max_exposure)
    weights = allocate_equal_weights(holdings, target_exposure=target_exposure, max_weight=max_weight)
    invested_weight = float(sum(weights.values()))
    return {
        "holdings": holdings,
        "weights": weights,
        "target_exposure": target_exposure,
        "invested_weight": invested_weight,
        "cash_weight": max(0.0, 1.0 - invested_weight),
    }
