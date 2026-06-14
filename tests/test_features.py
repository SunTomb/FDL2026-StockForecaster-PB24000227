"""Tests for no-leakage feature engineering and labels."""

from __future__ import annotations

import unittest

import pandas as pd

from features.fundamental import add_fundamental_features
from features.label import add_forward_return_label
from features.market_features import build_market_features
from features.moneyflow import add_moneyflow_features
from features.pipeline import build_feature_matrix
from features.technical import add_technical_features


class FeatureEngineeringTests(unittest.TestCase):
    def test_technical_features_use_historical_rolling_values(self) -> None:
        daily = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 5,
                "trade_date": pd.date_range("2024-01-01", periods=5),
                "open": [10, 11, 12, 13, 14],
                "high": [11, 12, 13, 14, 15],
                "low": [9, 10, 11, 12, 13],
                "close": [10, 11, 12, 13, 14],
                "pre_close": [9, 10, 11, 12, 13],
                "vol": [100, 120, 140, 160, 180],
                "amount": [1000, 1320, 1680, 2080, 2520],
                "vwap": [10, 11, 12, 13, 14],
            }
        )

        features = add_technical_features(daily, ma_windows=[3], roc_windows=[2], volatility_windows=[3])
        row = features.iloc[2]

        self.assertAlmostEqual(row["ret_1d"], 12 / 11 - 1)
        self.assertAlmostEqual(row["ma3_bias"], 12 / 11 - 1)
        self.assertAlmostEqual(row["roc_2"], 12 / 10 - 1)
        self.assertIn("macd", features.columns)
        self.assertIn("rsi_6", features.columns)
        self.assertIn("atr_14", features.columns)

    def test_fundamental_features_add_log_and_cross_section_rank(self) -> None:
        metric = pd.DataFrame(
            {
                "ts_code": ["000001.SZ", "000002.SZ"],
                "trade_date": [pd.Timestamp("2024-01-02")] * 2,
                "turnover_rate": [1.0, 2.0],
                "pe_ttm": [10.0, 20.0],
                "pb": [1.0, 4.0],
                "ps_ttm": [2.0, 8.0],
                "total_mv": [100.0, 200.0],
                "circ_mv": [80.0, 160.0],
            }
        )

        features = add_fundamental_features(metric)

        self.assertIn("log_pe_ttm", features.columns)
        self.assertEqual(features.loc[features["ts_code"] == "000002.SZ", "rank_total_mv"].iloc[0], 1.0)

    def test_moneyflow_features_compute_ratios_and_momentum(self) -> None:
        flow = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 3,
                "trade_date": pd.date_range("2024-01-01", periods=3),
                "amount": [100.0, 100.0, 100.0],
                "buy_lg_amount": [30.0, 40.0, 50.0],
                "sell_lg_amount": [10.0, 20.0, 30.0],
                "buy_elg_amount": [15.0, 20.0, 25.0],
                "sell_elg_amount": [5.0, 10.0, 15.0],
                "buy_sm_amount": [20.0, 30.0, 25.0],
                "net_mf_amount": [5.0, 10.0, 15.0],
            }
        )

        features = add_moneyflow_features(flow)

        self.assertAlmostEqual(features.iloc[0]["large_net_inflow_ratio"], 0.2)
        self.assertAlmostEqual(features.iloc[2]["main_net_inflow_momentum_3"], 0.1)

    def test_market_features_build_index_state_by_date(self) -> None:
        market = pd.DataFrame(
            {
                "ts_code": ["000001.SH"] * 3,
                "trade_date": pd.date_range("2024-01-01", periods=3),
                "close": [100.0, 101.0, 103.0],
                "amount": [1000.0, 1100.0, 1210.0],
            }
        )

        features = build_market_features(market)

        self.assertIn("market_ret_000001_SH", features.columns)
        self.assertAlmostEqual(features.iloc[1]["market_ret_000001_SH"], 0.01)

    def test_label_uses_next_tradable_return_after_signal_date(self) -> None:
        daily = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 4,
                "trade_date": pd.date_range("2024-01-01", periods=4),
                "close": [10.0, 11.0, 13.2, 12.0],
            }
        )

        labeled = add_forward_return_label(daily, horizon=1, execution_lag=1)

        self.assertAlmostEqual(labeled.iloc[0]["label"], 13.2 / 11.0 - 1)
        self.assertTrue(pd.isna(labeled.iloc[-2]["label"]))

    def test_pipeline_merges_feature_blocks_without_labels_leaking_into_features(self) -> None:
        dates = pd.date_range("2024-01-01", periods=4)
        daily = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 4,
                "trade_date": dates,
                "open": [10, 11, 12, 13],
                "high": [11, 12, 13, 14],
                "low": [9, 10, 11, 12],
                "close": [10, 11, 12, 13],
                "pre_close": [9, 10, 11, 12],
                "vol": [100, 120, 140, 160],
                "amount": [1000, 1320, 1680, 2080],
                "vwap": [10, 11, 12, 13],
            }
        )
        metric = pd.DataFrame({"ts_code": ["000001.SZ"] * 4, "trade_date": dates, "pe_ttm": [10, 11, 12, 13]})
        moneyflow = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 4,
                "trade_date": dates,
                "amount": [1000, 1320, 1680, 2080],
                "buy_lg_amount": [1, 2, 3, 4],
                "sell_lg_amount": [1, 1, 1, 1],
                "buy_elg_amount": [1, 2, 3, 4],
                "sell_elg_amount": [1, 1, 1, 1],
                "buy_sm_amount": [1, 2, 3, 4],
                "net_mf_amount": [1, 2, 3, 4],
            }
        )

        matrix = build_feature_matrix(daily=daily, metric=metric, moneyflow=moneyflow)

        self.assertIn("label", matrix.columns)
        self.assertNotIn("future_return", matrix.columns)
        self.assertEqual(matrix["ts_code"].tolist(), ["000001.SZ"] * 4)


if __name__ == "__main__":
    unittest.main()
