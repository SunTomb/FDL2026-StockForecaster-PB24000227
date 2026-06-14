"""Tests for build_features.py feature-matrix generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from scripts.build_features import run_build_features


class BuildFeaturesScriptTests(unittest.TestCase):
    def test_run_build_features_reads_cache_and_writes_feature_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            dates = pd.date_range("2024-01-01", periods=5)
            daily = pd.DataFrame(
                {
                    "ts_code": ["000001.SZ"] * 5,
                    "trade_date": dates,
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
            metric = pd.DataFrame({"ts_code": ["000001.SZ"] * 5, "trade_date": dates, "pe_ttm": [10, 11, 12, 13, 14]})
            moneyflow = pd.DataFrame(
                {
                    "ts_code": ["000001.SZ"] * 5,
                    "trade_date": dates,
                    "amount": [1000, 1320, 1680, 2080, 2520],
                    "buy_lg_amount": [1, 2, 3, 4, 5],
                    "sell_lg_amount": [1, 1, 1, 1, 1],
                    "buy_elg_amount": [1, 2, 3, 4, 5],
                    "sell_elg_amount": [1, 1, 1, 1, 1],
                    "buy_sm_amount": [1, 2, 3, 4, 5],
                    "net_mf_amount": [1, 2, 3, 4, 5],
                }
            )
            daily.to_parquet(cache / "daily.parquet", index=False)
            metric.to_parquet(cache / "metric.parquet", index=False)
            moneyflow.to_parquet(cache / "moneyflow.parquet", index=False)
            config_path = root / "config.yaml"
            output_path = cache / "features.parquet"
            config_path.write_text(
                yaml.safe_dump(
                    {"data": {"cache_dir": str(cache), "feature_file": str(output_path), "label_horizon": 1}},
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

            result = run_build_features(config_path)

            self.assertTrue(output_path.exists())
            self.assertEqual(result["output_path"], str(output_path))
            loaded = pd.read_parquet(output_path)
            self.assertIn("label", loaded.columns)
            self.assertIn("ma5_bias", loaded.columns)


if __name__ == "__main__":
    unittest.main()
