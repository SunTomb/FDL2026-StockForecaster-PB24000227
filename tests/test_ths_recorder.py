"""Tests for THS execution record persistence."""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import pandas as pd

from trading.ths import ExecutionRecord, record_to_dict, write_execution_records


class THSRecorderTest(unittest.TestCase):
    def test_record_to_dict_serializes_timestamp_and_public_fields_only(self) -> None:
        record = ExecutionRecord(
            timestamp=datetime(2026, 6, 5, 9, 31, 2),
            stage="submit",
            side="buy",
            stock_code="600000.SH",
            name="浦发银行",
            price=10.25,
            shares=1000,
            amount=10250.0,
            success=True,
            error_code="",
            message="已记录",
        )

        data = record_to_dict(record)

        self.assertEqual(
            data,
            {
                "timestamp": "2026-06-05T09:31:02",
                "stage": "submit",
                "side": "buy",
                "stock_code": "600000.SH",
                "name": "浦发银行",
                "price": 10.25,
                "shares": 1000,
                "amount": 10250.0,
                "success": True,
                "error_code": "",
                "message": "已记录",
            },
        )
        for forbidden in ("cookie", "ticket", "utk", "FAKE_SECRET_DO_NOT_WRITE"):
            self.assertNotIn(forbidden, json.dumps(data, ensure_ascii=False).lower())

    def test_write_execution_records_writes_csv_json_without_secrets(self) -> None:
        records = [
            ExecutionRecord(
                timestamp=datetime(2026, 6, 5, 9, 30, 0),
                stage="prepare",
                side="buy",
                stock_code="000001.SZ",
                name="平安银行",
                price=11.23,
                shares=100,
                amount=1123.0,
                success=True,
                error_code="",
                message="计划已记录",
            ),
            ExecutionRecord(
                timestamp=datetime(2026, 6, 5, 9, 31, 0),
                stage="submit",
                side="sell",
                stock_code="600000.SH",
                name="浦发银行",
                price=10.5,
                shares=200,
                amount=2100.0,
                success=False,
                error_code="E001",
                message="委托失败 FAKE_SECRET_DO_NOT_WRITE cookie ticket utk",
            ),
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "nested" / "executions.csv"
            json_path = Path(temp_dir) / "json" / "executions.json"

            write_execution_records(records, csv_path, json_path)

            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())

            csv_data = pd.read_csv(csv_path)
            expected_fields = [
                "timestamp",
                "stage",
                "side",
                "stock_code",
                "name",
                "price",
                "shares",
                "amount",
                "success",
                "error_code",
                "message",
            ]
            self.assertEqual(list(csv_data.columns), expected_fields)
            self.assertEqual(len(csv_data), 2)
            self.assertEqual(csv_data.loc[0, "timestamp"], "2026-06-05T09:30:00")
            self.assertEqual(csv_data.loc[0, "stock_code"], "000001.SZ")
            self.assertEqual(csv_data.loc[1, "error_code"], "E001")

            json_data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(json_data), 2)
            self.assertEqual(list(json_data[0].keys()), expected_fields)
            self.assertEqual(json_data[1]["name"], "浦发银行")
            self.assertEqual(json_data[1]["message"], "委托失败")

            for path in (csv_path, json_path):
                content = path.read_text(encoding="utf-8").lower()
                self.assertNotIn("cookie", content)
                self.assertNotIn("ticket", content)
                self.assertNotIn("utk", content)
                self.assertNotIn("fake_secret_do_not_write", content)


if __name__ == "__main__":
    unittest.main()
