"""Tests for raw CSV loading, Parquet caching, and stock filtering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data.filter import filter_stock_pool
from data.loader import load_table, load_trade_calendar


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


class DataLayerTests(unittest.TestCase):
    def test_load_table_builds_sorted_parquet_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "daily"
            cache_dir = tmp_path / "cache"
            raw_dir.mkdir()

            _write_csv(
                raw_dir / "20240103.csv",
                [
                    {"ts_code": "000002.SZ", "trade_date": 20240103, "close": 2.0, "vol": 10},
                    {"ts_code": "000001.SZ", "trade_date": 20240103, "close": 1.0, "vol": 10},
                ],
            )
            _write_csv(
                raw_dir / "20240102.csv",
                [{"ts_code": "000001.SZ", "trade_date": 20240102, "close": 0.9, "vol": 8}],
            )

            result = load_table(raw_dir=raw_dir, cache_dir=cache_dir, table_name="daily")

            self.assertEqual(list(result["ts_code"]), ["000001.SZ", "000001.SZ", "000002.SZ"])
            self.assertEqual(list(result["trade_date"].dt.strftime("%Y%m%d")), ["20240102", "20240103", "20240103"])
            self.assertTrue((cache_dir / "daily.parquet").exists())

    def test_load_table_reuses_cache_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "daily"
            cache_dir = tmp_path / "cache"
            raw_dir.mkdir()
            cache_dir.mkdir()

            cached = pd.DataFrame(
                [{"ts_code": "000001.SZ", "trade_date": pd.Timestamp("2024-01-04"), "close": 3.0, "vol": 11}]
            )
            cached.to_parquet(cache_dir / "daily.parquet", index=False)
            _write_csv(
                raw_dir / "20240103.csv",
                [{"ts_code": "000002.SZ", "trade_date": 20240103, "close": 2.0, "vol": 10}],
            )

            result = load_table(raw_dir=raw_dir, cache_dir=cache_dir, table_name="daily")

            self.assertEqual(result.to_dict("records"), cached.to_dict("records"))

    def test_load_trade_calendar_returns_open_days_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "trade_cal.csv"
            _write_csv(
                cal_path,
                [
                    {"cal_date": 20240101, "is_open": 0},
                    {"cal_date": 20240102, "is_open": 1},
                ],
            )

            calendar = load_trade_calendar(cal_path)

            self.assertEqual(list(calendar.dt.strftime("%Y%m%d")), ["20240102"])

    def test_filter_stock_pool_excludes_bse_st_new_and_suspended(self) -> None:
        daily = pd.DataFrame(
            [
                {"ts_code": "000001.SZ", "trade_date": pd.Timestamp("2024-04-01"), "vol": 100},
                {"ts_code": "430001.BJ", "trade_date": pd.Timestamp("2024-04-01"), "vol": 100},
                {"ts_code": "000002.SZ", "trade_date": pd.Timestamp("2024-04-01"), "vol": 100},
                {"ts_code": "000003.SZ", "trade_date": pd.Timestamp("2024-04-01"), "vol": 100},
                {"ts_code": "000004.SZ", "trade_date": pd.Timestamp("2024-04-01"), "vol": 0},
            ]
        )
        basic = pd.DataFrame(
            [
                {"ts_code": "000001.SZ", "market": "主板", "list_date": 20200101},
                {"ts_code": "430001.BJ", "market": "北交所", "list_date": 20200101},
                {"ts_code": "000002.SZ", "market": "主板", "list_date": 20200101},
                {"ts_code": "000003.SZ", "market": "主板", "list_date": 20240301},
                {"ts_code": "000004.SZ", "market": "主板", "list_date": 20200101},
            ]
        )
        st = pd.DataFrame([{"ts_code": "000002.SZ", "trade_date": pd.Timestamp("2024-04-01")}])

        filtered = filter_stock_pool(daily=daily, basic=basic, st=st, min_list_days=60)

        self.assertEqual(filtered["ts_code"].tolist(), ["000001.SZ"])


if __name__ == "__main__":
    unittest.main()
