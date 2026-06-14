"""Tests for THS batch trader CLI."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.ths_batch_trader import main
from trading.ths.models import ExecutionRecord, PlannedOrder
from trading.ths.executor import ExecutionSummary


class ThsBatchTraderCliTests(unittest.TestCase):
    def make_order(self) -> PlannedOrder:
        return PlannedOrder(
            side="buy",
            action="买入",
            ts_code="600976.SH",
            stock_code="600976",
            name="健民集团",
            price=27.73,
            shares=1200,
            amount=33279.75,
            market="主板",
        )

    def make_summary(self, failed_count: int = 0) -> ExecutionSummary:
        return ExecutionSummary(
            records=[
                ExecutionRecord(
                    timestamp="2026-06-05T09:30:00",
                    stage="dry_run",
                    side="buy",
                    stock_code="600976",
                    name="健民集团",
                    price=27.73,
                    shares=1200,
                    amount=33279.75,
                    success=failed_count == 0,
                    error_code=None,
                    message="validated",
                )
            ],
            submitted_count=0,
            failed_count=failed_count,
        )

    @patch("scripts.ths_batch_trader.write_execution_records")
    @patch("scripts.ths_batch_trader.execute_orders")
    @patch("scripts.ths_batch_trader.ThsWebClient")
    @patch("scripts.ths_batch_trader.load_config")
    @patch("scripts.ths_batch_trader.load_order_plan")
    def test_default_mode_is_dry_run(self, load_orders, load_config, client_cls, execute_orders, write_records):
        with tempfile.TemporaryDirectory() as temp_dir:
            load_orders.return_value = [self.make_order()]
            load_config.return_value = Mock(name="config")
            client = Mock(name="client")
            client_cls.return_value = client
            execute_orders.return_value = self.make_summary()

            code = main([
                "--orders", "orders.csv",
                "--config", "config.json",
                "--date", "20260605",
                "--output-dir", temp_dir,
            ])

        self.assertEqual(code, 0)
        execute_orders.assert_called_once_with(client, load_orders.return_value, execute=False, cash_buffer=1000.0)
        write_records.assert_called_once()

    @patch("scripts.ths_batch_trader.write_execution_records")
    @patch("scripts.ths_batch_trader.execute_orders")
    @patch("scripts.ths_batch_trader.ThsWebClient")
    @patch("scripts.ths_batch_trader.load_config")
    @patch("scripts.ths_batch_trader.load_order_plan")
    def test_execute_flag_passes_execute_true(self, load_orders, load_config, client_cls, execute_orders, write_records):
        with tempfile.TemporaryDirectory() as temp_dir:
            load_orders.return_value = [self.make_order()]
            load_config.return_value = Mock(name="config")
            client = Mock(name="client")
            client_cls.return_value = client
            execute_orders.return_value = self.make_summary()

            code = main([
                "--orders", "orders.csv",
                "--config", "config.json",
                "--date", "20260605",
                "--execute",
                "--cash-buffer", "2000",
                "--output-dir", temp_dir,
            ])

        self.assertEqual(code, 0)
        execute_orders.assert_called_once_with(client, load_orders.return_value, execute=True, cash_buffer=2000.0)
        write_records.assert_called_once()

    @patch("scripts.ths_batch_trader.write_execution_records")
    @patch("scripts.ths_batch_trader.execute_orders")
    @patch("scripts.ths_batch_trader.ThsWebClient")
    @patch("scripts.ths_batch_trader.load_config")
    @patch("scripts.ths_batch_trader.load_order_plan")
    def test_failed_summary_returns_nonzero(self, load_orders, load_config, client_cls, execute_orders, write_records):
        with tempfile.TemporaryDirectory() as temp_dir:
            load_orders.return_value = [self.make_order()]
            load_config.return_value = Mock(name="config")
            client_cls.return_value = Mock(name="client")
            execute_orders.return_value = self.make_summary(failed_count=1)

            code = main([
                "--orders", "orders.csv",
                "--config", "config.json",
                "--date", "20260605",
                "--output-dir", temp_dir,
            ])

        self.assertEqual(code, 1)
        write_records.assert_called_once()


if __name__ == "__main__":
    unittest.main()
