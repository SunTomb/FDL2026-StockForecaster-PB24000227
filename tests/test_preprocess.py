"""Tests for preprocessing entrypoint orchestration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from scripts.preprocess import run_preprocess


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


class PreprocessTests(unittest.TestCase):
    def test_run_preprocess_caches_configured_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            cache = root / "cache"
            (raw / "daily").mkdir(parents=True)
            (raw / "metric").mkdir()
            (raw / "moneyflow").mkdir()
            _write_csv(raw / "daily" / "20240102.csv", [{"ts_code": "000001.SZ", "trade_date": 20240102, "close": 1.0}])
            _write_csv(raw / "metric" / "20240102.csv", [{"ts_code": "000001.SZ", "trade_date": 20240102, "pe_ttm": 10.0}])
            _write_csv(raw / "moneyflow" / "20240102.csv", [{"ts_code": "000001.SZ", "trade_date": 20240102, "net_mf_amount": 5.0}])
            config_path = root / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "data": {
                            "raw_dir": str(raw),
                            "cache_dir": str(cache),
                            "tables": ["daily", "metric", "moneyflow"],
                        }
                    },
                    allow_unicode=True,
                ),
                encoding="utf-8",
            )

            outputs = run_preprocess(config_path)

            self.assertEqual(set(outputs), {"daily", "metric", "moneyflow"})
            self.assertTrue((cache / "daily.parquet").exists())
            self.assertTrue((cache / "metric.parquet").exists())
            self.assertTrue((cache / "moneyflow.parquet").exists())


if __name__ == "__main__":
    unittest.main()
