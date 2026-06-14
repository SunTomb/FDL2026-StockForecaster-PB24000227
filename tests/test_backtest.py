"""Tests for backtesting strategy, engine, and metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from backtest.engine import run_backtest
from backtest.metrics import calculate_metrics
from backtest.strategy import allocate_equal_weights, calculate_signal_exposure, select_holdings
from backtest.sweep import run_strategy_sweep
from scripts.strategy_sweep import _read_table


class BacktestTests(unittest.TestCase):
    def test_select_holdings_keeps_existing_winners_and_replaces_turnover_slots(self) -> None:
        scores = pd.DataFrame(
            {
                "ts_code": ["A", "B", "C", "D"],
                "score": [0.9, 0.8, 0.7, 0.6],
            }
        )

        holdings = select_holdings(scores, previous_holdings=["B", "D"], n_stocks=2, k_turnover=1)

        self.assertEqual(holdings, ["B", "A"])

    def test_run_backtest_compounds_equal_weight_daily_returns(self) -> None:
        predictions = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
                "ts_code": ["A", "B", "A", "B"],
                "score": [0.9, 0.1, 0.1, 0.9],
            }
        )
        returns = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
                "ts_code": ["A", "B", "A", "B"],
                "label": [0.10, -0.10, -0.05, 0.20],
            }
        )

        curve = run_backtest(predictions, returns, n_stocks=1, k_turnover=1, initial_capital=100.0)

        self.assertAlmostEqual(curve.iloc[-1]["equity"], 132.0)
        self.assertEqual(curve["holdings"].tolist(), ["A", "B"])

    def test_run_backtest_uses_returns_label_when_predictions_also_have_label(self) -> None:
        predictions = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01"]),
                "ts_code": ["A"],
                "score": [0.9],
                "label": [999.0],
            }
        )
        returns = pd.DataFrame(
            {"trade_date": pd.to_datetime(["2024-01-01"]), "ts_code": ["A"], "label": [0.10]}
        )

        curve = run_backtest(predictions, returns, n_stocks=1, k_turnover=1, initial_capital=100.0)

        self.assertAlmostEqual(curve.iloc[-1]["equity"], 110.0)

    def test_calculate_signal_exposure_maps_stronger_scores_to_higher_exposure(self) -> None:
        strong_scores = pd.DataFrame({"ts_code": ["A", "B", "C"], "score": [0.09, 0.07, 0.05]})
        weak_scores = pd.DataFrame({"ts_code": ["A", "B", "C"], "score": [-0.02, -0.03, -0.04]})

        strong_exposure = calculate_signal_exposure(strong_scores, n_stocks=3, min_exposure=0.8, max_exposure=1.0)
        weak_exposure = calculate_signal_exposure(weak_scores, n_stocks=3, min_exposure=0.8, max_exposure=1.0)

        self.assertGreater(strong_exposure, weak_exposure)
        self.assertGreaterEqual(strong_exposure, 0.8)
        self.assertLessEqual(strong_exposure, 1.0)
        self.assertGreaterEqual(weak_exposure, 0.8)
        self.assertLessEqual(weak_exposure, 1.0)

    def test_allocate_equal_weights_respects_single_stock_cap(self) -> None:
        weights = allocate_equal_weights(["A", "B", "C"], target_exposure=0.9, max_weight=0.25)

        self.assertEqual(set(weights), {"A", "B", "C"})
        self.assertTrue(all(weight <= 0.25 for weight in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 0.75)

    def test_run_backtest_keeps_cash_uninvested(self) -> None:
        predictions = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
                "ts_code": ["A", "B"],
                "score": [0.9, 0.8],
            }
        )
        returns = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
                "ts_code": ["A", "B"],
                "label": [0.10, 0.10],
            }
        )

        curve = run_backtest(
            predictions,
            returns,
            n_stocks=2,
            k_turnover=2,
            initial_capital=100.0,
            min_exposure=0.8,
            max_exposure=0.8,
        )

        self.assertAlmostEqual(curve.iloc[-1]["daily_return"], 0.08)
        self.assertAlmostEqual(curve.iloc[-1]["equity"], 108.0)
        self.assertAlmostEqual(curve.iloc[-1]["target_exposure"], 0.8)
        self.assertAlmostEqual(curve.iloc[-1]["invested_weight"], 0.8)
        self.assertAlmostEqual(curve.iloc[-1]["cash_weight"], 0.2)
        self.assertEqual(curve.iloc[-1]["weights"], "A:0.400000,B:0.400000")

    def test_run_strategy_sweep_returns_metric_rows_for_parameter_grid(self) -> None:
        predictions = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
                "ts_code": ["A", "B", "A", "B"],
                "score": [0.9, 0.1, 0.1, 0.9],
            }
        )
        returns = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
                "ts_code": ["A", "B", "A", "B"],
                "label": [0.10, -0.10, -0.05, 0.20],
            }
        )

        sweep = run_strategy_sweep(
            predictions,
            returns,
            n_stocks_values=[1, 2],
            k_turnover_values=[1],
            exposure_ranges=[(0.8, 1.0)],
            max_weight_values=[None, 0.4],
            initial_capital=100.0,
        )

        self.assertEqual(len(sweep), 4)
        self.assertIn("total_return", sweep.columns)
        self.assertEqual(sweep["n_stocks"].tolist(), [1, 1, 2, 2])

    def test_strategy_sweep_read_table_supports_parquet(self) -> None:
        frame = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2024-01-01"]),
                "ts_code": ["A"],
                "label": [0.1],
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "returns.parquet"
            frame.to_parquet(path, index=False)

            loaded = _read_table(path)

        self.assertEqual(loaded.loc[0, "ts_code"], "A")
        self.assertAlmostEqual(loaded.loc[0, "label"], 0.1)

    def test_calculate_metrics_reports_return_sharpe_and_drawdown(self) -> None:
        curve = pd.DataFrame(
            {
                "trade_date": pd.date_range("2024-01-01", periods=3),
                "equity": [100.0, 110.0, 99.0],
                "daily_return": [0.0, 0.1, -0.1],
            }
        )

        metrics = calculate_metrics(curve, risk_free_rate=0.0)

        self.assertAlmostEqual(metrics["total_return"], -0.01)
        self.assertAlmostEqual(metrics["max_drawdown"], 0.1)
        self.assertIn("sharpe", metrics)


if __name__ == "__main__":
    unittest.main()
