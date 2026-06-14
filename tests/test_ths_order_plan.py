"""Tests for THS rebalance order plan loading."""

import csv
import tempfile
import unittest
from pathlib import Path

from trading.ths import PlannedOrder, load_order_plan


class TestThsOrderPlan(unittest.TestCase):
    def write_plan(self, rows, fieldnames=None):
        if fieldnames is None:
            fieldnames = [
                "action",
                "ts_code",
                "name",
                "order_price",
                "trade_shares",
                "trade_amount",
                "market",
                "rank_in_plan",
                "score_rank",
            ]
        temp_dir = tempfile.TemporaryDirectory()
        path = Path(temp_dir.name) / "order_plan.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        self.addCleanup(temp_dir.cleanup)
        return path

    def test_load_order_plan_maps_actions_and_formats_orders(self):
        path = self.write_plan(
            [
                {
                    "action": "买入",
                    "ts_code": "600976.SH",
                    "name": "健民集团",
                    "order_price": "18.126",
                    "trade_shares": "100",
                    "trade_amount": "1812.6",
                    "market": "SH",
                    "rank_in_plan": "7",
                    "score_rank": "3",
                },
                {
                    "action": "减仓",
                    "ts_code": "000001.SZ",
                    "name": "平安银行",
                    "order_price": "10.224",
                    "trade_shares": "-200",
                    "trade_amount": "-2044.8",
                    "market": "SZ",
                    "rank_in_plan": "",
                    "score_rank": "",
                },
                {
                    "action": "保持",
                    "ts_code": "300001.SZ",
                    "name": "特锐德",
                    "order_price": "20.00",
                    "trade_shares": "100",
                    "trade_amount": "2000",
                    "market": "SZ",
                    "rank_in_plan": "1",
                    "score_rank": "1",
                },
            ]
        )

        orders = load_order_plan(path)

        self.assertEqual(2, len(orders))
        self.assertIsInstance(orders[0], PlannedOrder)
        self.assertEqual("buy", orders[0].side)
        self.assertEqual("买入", orders[0].action)
        self.assertEqual("600976.SH", orders[0].ts_code)
        self.assertEqual("600976", orders[0].stock_code)
        self.assertEqual("健民集团", orders[0].name)
        self.assertEqual(18.13, orders[0].price)
        self.assertEqual("18.13", orders[0].price_text)
        self.assertEqual(100, orders[0].shares)
        self.assertEqual(1812.6, orders[0].amount)
        self.assertEqual("SH", orders[0].market)
        self.assertEqual(7, orders[0].rank)
        self.assertEqual(3, orders[0].score_rank)

        self.assertEqual("sell", orders[1].side)
        self.assertEqual("减仓", orders[1].action)
        self.assertEqual("000001", orders[1].stock_code)
        self.assertEqual(200, orders[1].shares)
        self.assertEqual(10.22, orders[1].price)
        self.assertIsNone(orders[1].rank)
        self.assertIsNone(orders[1].score_rank)

    def test_load_order_plan_zero_pads_short_ts_code_prefix_to_six_digits(self):
        path = self.write_plan(
            [
                {
                    "action": "买入",
                    "ts_code": "1.SZ",
                    "name": "平安银行",
                    "order_price": "10.224",
                    "trade_shares": "100",
                    "trade_amount": "1022.4",
                    "market": "SZ",
                    "rank_in_plan": "1",
                    "score_rank": "1",
                }
            ]
        )

        orders = load_order_plan(path)

        self.assertEqual("000001", orders[0].stock_code)

    def test_load_order_plan_rejects_malformed_trade_shares_with_source_column_context(self):
        path = self.write_plan(
            [
                {
                    "action": "买入",
                    "ts_code": "600976.SH",
                    "name": "健民集团",
                    "order_price": "18.12",
                    "trade_shares": "not-shares",
                    "trade_amount": "1812.6",
                    "market": "SH",
                    "rank_in_plan": "7",
                    "score_rank": "3",
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "trade_shares"):
            load_order_plan(path)

    def test_load_order_plan_rejects_malformed_order_price_with_column_context(self):
        path = self.write_plan(
            [
                {
                    "action": "买入",
                    "ts_code": "600976.SH",
                    "name": "健民集团",
                    "order_price": "not-a-price",
                    "trade_shares": "100",
                    "trade_amount": "1812.6",
                    "market": "SH",
                    "rank_in_plan": "7",
                    "score_rank": "3",
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "order_price") as context:
            load_order_plan(path)
        self.assertRegex(str(context.exception), r"row[ =]2")

    def test_load_order_plan_rejects_zero_buy_shares(self):
        path = self.write_plan(
            [
                {
                    "action": "买入",
                    "ts_code": "600976.SH",
                    "name": "健民集团",
                    "order_price": "18.12",
                    "trade_shares": "0",
                    "trade_amount": "0",
                    "market": "SH",
                    "rank_in_plan": "7",
                    "score_rank": "3",
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "shares"):
            load_order_plan(path)

    def test_load_order_plan_rejects_malformed_rank_with_column_context(self):
        path = self.write_plan(
            [
                {
                    "action": "买入",
                    "ts_code": "600976.SH",
                    "name": "健民集团",
                    "order_price": "18.12",
                    "trade_shares": "100",
                    "trade_amount": "1812",
                    "market": "SH",
                    "rank_in_plan": "not-a-rank",
                    "score_rank": "3",
                }
            ]
        )

        with self.assertRaisesRegex(ValueError, "rank_in_plan"):
            load_order_plan(path)

    def test_load_order_plan_rejects_missing_required_columns(self):
        path = self.write_plan(
            [
                {
                    "action": "买入",
                    "ts_code": "600976.SH",
                    "name": "健民集团",
                    "order_price": "18.12",
                    "trade_shares": "100",
                    "market": "SH",
                }
            ],
            fieldnames=[
                "action",
                "ts_code",
                "name",
                "order_price",
                "trade_shares",
                "market",
            ],
        )

        with self.assertRaisesRegex(ValueError, "Missing order columns"):
            load_order_plan(path)


if __name__ == "__main__":
    unittest.main()
