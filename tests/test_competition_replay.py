"""Tests for post-competition replay utilities."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.competition_replay import (
    build_signal_map,
    calculate_metrics_from_daily,
    simulate_top50_retention,
    simulate_topk_strategy,
)


class CompetitionReplayTests(unittest.TestCase):
    def test_build_signal_map_carries_forward_latest_available_signal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "latest_20260601").mkdir()
            (root / "latest_20260603").mkdir()

            mapping = build_signal_map(
                trading_days=["20260601", "20260602", "20260603", "20260604"],
                latest_root=root,
            )

        self.assertEqual(mapping.loc[0, "signal_date"], "20260601")
        self.assertFalse(bool(mapping.loc[0, "is_carried_forward"]))
        self.assertEqual(mapping.loc[1, "signal_date"], "20260601")
        self.assertTrue(bool(mapping.loc[1, "is_carried_forward"]))
        self.assertEqual(mapping.loc[2, "signal_date"], "20260603")
        self.assertEqual(mapping.loc[3, "signal_date"], "20260603")

    def test_simulate_topk_strategy_compounds_equal_weight_returns(self) -> None:
        signal_map = pd.DataFrame(
            {
                "trade_date": ["20260601", "20260602"],
                "signal_date": ["20260601", "20260601"],
                "signal_folder": ["latest_20260601", "latest_20260601"],
                "is_carried_forward": [False, True],
            }
        )
        predictions = {
            ("ensemble", "20260601"): pd.DataFrame(
                {
                    "ts_code": ["A", "B", "C"],
                    "score": [0.9, 0.8, 0.1],
                }
            )
        }
        returns = pd.DataFrame(
            {
                "trade_date": ["20260601", "20260601", "20260601", "20260602", "20260602", "20260602"],
                "ts_code": ["A", "B", "C", "A", "B", "C"],
                "daily_return": [0.10, 0.00, -0.10, -0.10, 0.20, 0.30],
            }
        )

        daily = simulate_topk_strategy(
            model_name="ensemble",
            top_k=2,
            signal_map=signal_map,
            predictions=predictions,
            daily_returns=returns,
        )

        self.assertEqual(daily["holding_count"].tolist(), [2, 2])
        self.assertAlmostEqual(daily.loc[0, "daily_return"], 0.05)
        self.assertAlmostEqual(daily.loc[1, "daily_return"], 0.05)
        self.assertAlmostEqual(daily.loc[1, "equity"], 1.1025)
        self.assertAlmostEqual(daily.loc[0, "turnover_rate"], 1.0)
        self.assertAlmostEqual(daily.loc[1, "turnover_rate"], 0.0)

    def test_calculate_metrics_from_daily_reports_expected_columns(self) -> None:
        daily = pd.DataFrame(
            {
                "daily_return": [0.10, -0.05, 0.02],
                "equity": [1.10, 1.045, 1.0659],
                "daily_ic": [0.1, 0.0, -0.1],
                "turnover_rate": [1.0, 0.5, 0.0],
            }
        )

        metrics = calculate_metrics_from_daily(daily)

        self.assertAlmostEqual(metrics["total_return"], 0.0659)
        self.assertAlmostEqual(metrics["win_rate"], 2 / 3)
        self.assertIn("max_drawdown", metrics)
        self.assertIn("mean_daily_ic", metrics)
        self.assertIn("mean_turnover_rate", metrics)

    def test_simulate_top50_retention_keeps_previous_holdings_in_current_top50_only(self) -> None:
        signal_map = pd.DataFrame(
            {
                "trade_date": ["20260601", "20260602"],
                "signal_date": ["20260601", "20260602"],
                "signal_folder": ["latest_20260601", "latest_20260602"],
                "is_carried_forward": [False, False],
            }
        )
        predictions = {
            ("ensemble", "20260601"): pd.DataFrame(
                {"ts_code": ["A", "B", "C"], "score": [0.9, 0.8, 0.1]}
            ),
            ("ensemble", "20260602"): pd.DataFrame(
                {"ts_code": ["D", "B", "E", "A"], "score": [0.95, 0.9, 0.8, 0.1]}
            ),
        }
        returns = pd.DataFrame(
            {
                "trade_date": ["20260601", "20260601", "20260602", "20260602"],
                "ts_code": ["A", "B", "D", "B"],
                "daily_return": [0.0, 0.0, 0.1, 0.1],
            }
        )

        daily = simulate_top50_retention(
            signal_map=signal_map,
            predictions=predictions,
            daily_returns=returns,
            target_k=2,
            retain_top_n=3,
        )

        self.assertEqual(daily.loc[0, "holdings"], "A,B")
        self.assertEqual(daily.loc[1, "holdings"], "B,D")
        self.assertAlmostEqual(daily.loc[1, "turnover_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
