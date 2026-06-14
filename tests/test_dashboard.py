"""Tests for dashboard data generation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.update_dashboard import build_dashboard_data, export_dashboard_data, make_stock_reference


class DashboardDataTest(unittest.TestCase):
    def test_builds_rebalance_actions_from_profiles_and_positions(self) -> None:
        recommendations = {
            "aggressive": pd.DataFrame(
                {
                    "profile": ["aggressive", "aggressive"],
                    "trade_date": ["2026-05-25", "2026-05-25"],
                    "rank": [1, 2],
                    "ts_code": ["000001.SZ", "000002.SZ"],
                    "score": [0.9, 0.8],
                    "weight": [0.6, 0.4],
                    "target_amount": [600_000.0, 400_000.0],
                }
            ),
            "robust": pd.DataFrame(
                {
                    "profile": ["robust"],
                    "trade_date": ["2026-05-25"],
                    "rank": [1],
                    "ts_code": ["000003.SZ"],
                    "score": [0.7],
                    "weight": [0.8],
                    "target_amount": [800_000.0],
                }
            ),
        }
        positions = pd.DataFrame(
            {
                "ts_code": ["000001.SZ", "000004.SZ"],
                "shares": [1000, 500],
                "market_value": [500_000.0, 120_000.0],
            }
        )

        data = build_dashboard_data(
            recommendations,
            positions=positions,
            signal_date="20260525",
            model_name="ensemble_plus_lstm",
            capital=1_000_000.0,
        )

        self.assertEqual(data["summary"]["signal_date"], "2026-05-25")
        self.assertEqual(data["summary"]["model_name"], "ensemble_plus_lstm")
        aggressive = data["profiles"]["aggressive"]
        self.assertEqual(aggressive["summary"]["holding_count"], 2)
        self.assertAlmostEqual(aggressive["summary"]["target_exposure"], 1.0)
        actions = {row["ts_code"]: row["action"] for row in aggressive["rows"]}
        self.assertEqual(actions["000001.SZ"], "增仓")
        self.assertEqual(actions["000002.SZ"], "买入")
        self.assertEqual(actions["000004.SZ"], "卖出")

    def test_adds_stock_name_price_and_rounded_lot_size(self) -> None:
        recommendations = {
            "aggressive": pd.DataFrame(
                {
                    "profile": ["aggressive"],
                    "trade_date": ["2026-05-25"],
                    "rank": [1],
                    "ts_code": ["000001.SZ"],
                    "score": [0.9],
                    "weight": [0.6],
                    "target_amount": [66_666.67],
                }
            )
        }
        basic = pd.DataFrame({"ts_code": ["000001.SZ"], "name": ["平安银行"]})
        daily = pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20260525"], "close": [10.68], "vwap": [10.70]})
        reference = make_stock_reference(basic=basic, daily=daily)

        data = build_dashboard_data(
            recommendations,
            positions=None,
            signal_date="20260525",
            model_name="model",
            capital=100_000.0,
            stock_reference=reference,
        )

        row = data["profiles"]["aggressive"]["rows"][0]
        self.assertEqual(row["name"], "平安银行")
        self.assertEqual(row["reference_price"], 10.70)
        self.assertEqual(row["target_shares"], 6200)
        self.assertAlmostEqual(row["rounded_amount"], 66_340.0)
        self.assertAlmostEqual(row["cash_buffer"], 326.67, places=2)

    def test_exports_dashboard_json(self) -> None:
        recommendations = {
            "aggressive": pd.DataFrame(
                {
                    "profile": ["aggressive"],
                    "trade_date": ["2026-05-25"],
                    "rank": [1],
                    "ts_code": ["000001.SZ"],
                    "score": [0.9],
                    "weight": [1.0],
                    "target_amount": [1_000_000.0],
                }
            )
        }
        data = build_dashboard_data(recommendations, positions=None, signal_date="20260525", model_name="model", capital=1_000_000.0)
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "dashboard_data.json"
            export_dashboard_data(data, output)
            loaded = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(loaded["summary"]["model_name"], "model")
        self.assertIn("aggressive", loaded["profiles"])


if __name__ == "__main__":
    unittest.main()
