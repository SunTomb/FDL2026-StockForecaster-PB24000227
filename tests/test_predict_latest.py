"""Tests for latest-day prediction export helpers."""

from __future__ import annotations

import unittest

import pandas as pd
import torch

from scripts.predict_latest import build_latest_windows


class LatestPredictionTest(unittest.TestCase):
    def test_builds_windows_for_missing_label_latest_date(self) -> None:
        frame = pd.DataFrame(
            {
                "ts_code": ["000001.SZ", "000001.SZ", "000001.SZ", "000002.SZ", "000002.SZ"],
                "trade_date": ["20260521", "20260522", "20260525", "20260522", "20260525"],
                "feature_a": [1.0, 2.0, 3.0, 10.0, 11.0],
                "feature_b": [2.0, 4.0, 6.0, 1.0, 1.0],
                "label": [0.1, 0.2, None, 0.3, None],
            }
        )

        windows, metadata = build_latest_windows(frame, ["feature_a", "feature_b"], target_date="20260525", window_size=3)

        self.assertEqual(windows.shape, torch.Size([1, 3, 2]))
        self.assertEqual(metadata, [{"trade_date": pd.Timestamp("2026-05-25"), "ts_code": "000001.SZ"}])
        self.assertTrue(torch.isfinite(windows).all())


if __name__ == "__main__":
    unittest.main()
