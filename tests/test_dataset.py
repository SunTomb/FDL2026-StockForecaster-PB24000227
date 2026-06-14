"""Tests for sliding-window stock datasets."""

from __future__ import annotations

import unittest

import pandas as pd
import torch

from data.dataset import StockWindowDataset, split_by_date


class DatasetTests(unittest.TestCase):
    def test_stock_window_dataset_returns_standardized_window_and_label(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 4,
                "trade_date": pd.date_range("2024-01-01", periods=4),
                "feature_a": [1.0, 2.0, 3.0, 4.0],
                "feature_b": [2.0, 4.0, 6.0, 8.0],
                "label": [0.1, 0.2, 0.3, 0.4],
            }
        )

        dataset = StockWindowDataset(frame, feature_columns=["feature_a", "feature_b"], window_size=3)
        x, y, meta = dataset[0]

        self.assertEqual(tuple(x.shape), (3, 2))
        self.assertTrue(torch.allclose(x.mean(dim=0), torch.zeros(2), atol=1e-6))
        self.assertAlmostEqual(float(y), 0.3, places=6)
        self.assertEqual(meta["ts_code"], "000001.SZ")
        self.assertEqual(meta["trade_date"].strftime("%Y%m%d"), "20240103")

    def test_stock_window_dataset_skips_cross_stock_windows_and_nan_labels(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 3 + ["000002.SZ"] * 3,
                "trade_date": list(pd.date_range("2024-01-01", periods=3)) * 2,
                "feature_a": [1, 2, 3, 10, 11, 12],
                "label": [0.1, float("nan"), 0.3, 1.0, 1.1, float("nan")],
            }
        )

        dataset = StockWindowDataset(frame, feature_columns=["feature_a"], window_size=2)

        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset[0][2]["ts_code"], "000001.SZ")
        self.assertEqual(dataset[1][2]["ts_code"], "000002.SZ")

    def test_stock_window_dataset_replaces_nonfinite_features_before_standardization(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 3,
                "trade_date": pd.date_range("2024-01-01", periods=3),
                "feature_a": [1.0, float("nan"), float("inf")],
                "feature_b": [2.0, 2.0, 2.0],
                "label": [0.1, 0.2, 0.3],
            }
        )

        dataset = StockWindowDataset(frame, feature_columns=["feature_a", "feature_b"], window_size=3)
        x, _, _ = dataset[0]

        self.assertTrue(torch.isfinite(x).all())

    def test_stock_window_dataset_does_not_amplify_near_constant_features(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 3,
                "trade_date": pd.date_range("2024-01-01", periods=3),
                "feature_a": [1.0, 1.0 + 1e-7, 1.0],
                "label": [0.1, 0.2, 0.3],
            }
        )

        dataset = StockWindowDataset(frame, feature_columns=["feature_a"], window_size=3)
        x, _, _ = dataset[0]

        self.assertLess(float(x.abs().max()), 1e-3)

    def test_stock_window_dataset_precomputes_arrays_for_fast_sampling(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 3,
                "trade_date": pd.date_range("2024-01-01", periods=3),
                "feature_a": [1.0, 2.0, 3.0],
                "label": [0.1, 0.2, 0.3],
            }
        )

        dataset = StockWindowDataset(frame, feature_columns=["feature_a"], window_size=2)
        dataset.frame.loc[:, "feature_a"] = 999.0
        dataset.frame.loc[:, "label"] = 999.0

        x, y, meta = dataset[0]

        self.assertTrue(hasattr(dataset, "features"))
        self.assertTrue(hasattr(dataset, "labels"))
        self.assertTrue(hasattr(dataset, "ts_codes"))
        self.assertTrue(hasattr(dataset, "trade_dates"))
        self.assertAlmostEqual(float(y), 0.2, places=6)
        self.assertEqual(meta["trade_date"].strftime("%Y%m%d"), "20240102")
        self.assertTrue(torch.allclose(x.squeeze(1), torch.tensor([-1.0, 1.0]), atol=1e-6))

    def test_split_by_date_uses_strict_chronological_boundaries(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"] * 4,
                "trade_date": pd.to_datetime(["2024-01-01", "2024-06-30", "2024-07-01", "2025-01-01"]),
                "feature_a": [1, 2, 3, 4],
                "label": [0.1, 0.2, 0.3, 0.4],
            }
        )

        train, valid, test = split_by_date(
            frame,
            train_start="20240101",
            train_end="20240630",
            valid_start="20240701",
            valid_end="20241231",
            test_start="20250101",
            test_end="20251231",
        )

        self.assertEqual(train["trade_date"].dt.strftime("%Y%m%d").tolist(), ["20240101", "20240630"])
        self.assertEqual(valid["trade_date"].dt.strftime("%Y%m%d").tolist(), ["20240701"])
        self.assertEqual(test["trade_date"].dt.strftime("%Y%m%d").tolist(), ["20250101"])


if __name__ == "__main__":
    unittest.main()
