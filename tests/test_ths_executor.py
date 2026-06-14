"""Tests for THS executor orchestration."""

import unittest

from trading.ths.executor import ExecutionSummary, execute_orders
from trading.ths.models import ApiResult, ExecutionRecord, PlannedOrder, WebPosition


class FakeClient:
    def __init__(self, *, cancel_results=None, sell_results=None, buy_results=None, cash=100_000.0):
        self.calls = []
        self.cancel_results = cancel_results if cancel_results is not None else [ApiResult(True, "0", "cancelled", {})]
        self.sell_results = list(sell_results or [])
        self.buy_results = list(buy_results or [])
        self.cash = cash
        self.positions = [
            WebPosition("000001", "卖出一", 1000, 1000, "主板", "SZACC"),
            WebPosition("000002", "卖出二", 500, 500, "主板", "SZACC"),
        ]

    def query_fund(self):
        self.calls.append(("query_fund",))
        return self.cash

    def query_positions(self):
        self.calls.append(("query_positions",))
        return list(self.positions)

    def cancel_all_open_orders(self):
        self.calls.append(("cancel_all_open_orders",))
        return list(self.cancel_results)

    def submit_sell(self, order, position):
        self.calls.append(("submit_sell", order.stock_code, position.stock_code))
        if self.sell_results:
            return self.sell_results.pop(0)
        return ApiResult(True, "0", f"sold {order.stock_code}", {})

    def submit_buy(self, order):
        self.calls.append(("submit_buy", order.stock_code))
        if self.buy_results:
            return self.buy_results.pop(0)
        return ApiResult(True, "0", f"bought {order.stock_code}", {})


def make_order(stock_code: str, side: str, shares: int = 100, price: float = 10.0) -> PlannedOrder:
    return PlannedOrder(
        side=side,
        action="卖出" if side == "sell" else "买入",
        ts_code=f"{stock_code}.SZ",
        stock_code=stock_code,
        name="测试股票",
        price=price,
        shares=shares,
        amount=shares * price,
        market="主板",
    )


class TestThsExecutor(unittest.TestCase):
    def test_dry_run_validates_and_returns_records_without_cancel_or_submit(self):
        client = FakeClient()
        orders = [make_order("000001", "sell"), make_order("000003", "buy")]

        summary = execute_orders(client, orders, execute=False)

        self.assertIsInstance(summary, ExecutionSummary)
        self.assertEqual([record.stage for record in summary.records], ["dry_run", "dry_run"])
        self.assertTrue(all(record.success for record in summary.records))
        self.assertEqual(summary.submitted_count, 0)
        self.assertEqual(summary.failed_count, 0)
        self.assertNotIn(("cancel_all_open_orders",), client.calls)
        self.assertFalse(any(call[0].startswith("submit_") for call in client.calls))

    def test_execute_calls_cancel_before_sells_and_buys(self):
        client = FakeClient()
        orders = [make_order("000001", "sell"), make_order("000003", "buy")]

        summary = execute_orders(client, orders, execute=True)

        operation_names = [call[0] for call in client.calls]
        self.assertLess(operation_names.index("cancel_all_open_orders"), operation_names.index("submit_sell"))
        self.assertLess(operation_names.index("cancel_all_open_orders"), operation_names.index("submit_buy"))
        self.assertEqual([record.stage for record in summary.records], ["cancel", "sell", "buy"])
        self.assertEqual(summary.submitted_count, 2)
        self.assertEqual(summary.failed_count, 0)

    def test_execute_submits_sells_before_buys_in_original_order(self):
        client = FakeClient()
        orders = [
            make_order("000001", "sell"),
            make_order("000003", "buy"),
            make_order("000002", "sell"),
            make_order("000004", "buy"),
        ]

        execute_orders(client, orders, execute=True)

        submissions = [call for call in client.calls if call[0].startswith("submit_")]
        self.assertEqual(
            [(call[0], call[1]) for call in submissions],
            [("submit_sell", "000001"), ("submit_sell", "000002"), ("submit_buy", "000003"), ("submit_buy", "000004")],
        )

    def test_failed_cancel_stops_without_submits(self):
        client = FakeClient(cancel_results=[ApiResult(False, "E", "cancel failed", {})])
        orders = [make_order("000001", "sell"), make_order("000003", "buy")]

        summary = execute_orders(client, orders, execute=True)

        self.assertEqual([record.stage for record in summary.records], ["cancel"])
        self.assertEqual(summary.submitted_count, 0)
        self.assertEqual(summary.failed_count, 1)
        self.assertFalse(any(call[0].startswith("submit_") for call in client.calls))

    def test_failed_sell_stops_before_buy_phase(self):
        client = FakeClient(sell_results=[ApiResult(False, "E", "sell failed", {})])
        orders = [make_order("000001", "sell"), make_order("000003", "buy")]

        summary = execute_orders(client, orders, execute=True)

        self.assertEqual([record.stage for record in summary.records], ["cancel", "sell"])
        self.assertEqual(summary.submitted_count, 0)
        self.assertEqual(summary.failed_count, 1)
        self.assertFalse(any(call[0] == "submit_buy" for call in client.calls))

    def test_failed_buy_stops_remaining_buys(self):
        client = FakeClient(buy_results=[ApiResult(False, "E", "buy failed", {})])
        orders = [make_order("000003", "buy"), make_order("000004", "buy")]

        summary = execute_orders(client, orders, execute=True)

        submissions = [call for call in client.calls if call[0].startswith("submit_")]
        self.assertEqual([(call[0], call[1]) for call in submissions], [("submit_buy", "000003")])
        self.assertEqual([record.stage for record in summary.records], ["cancel", "buy"])
        self.assertEqual(summary.submitted_count, 0)
        self.assertEqual(summary.failed_count, 1)

    def test_execute_sell_only_orders_does_not_validate_empty_buy_phase(self):
        client = FakeClient(cash=500.0)
        orders = [make_order("000001", "sell")]

        summary = execute_orders(client, orders, execute=True, cash_buffer=1000.0)

        self.assertEqual([record.stage for record in summary.records], ["cancel", "sell"])
        self.assertEqual(summary.submitted_count, 1)
        self.assertEqual(summary.failed_count, 0)
        self.assertFalse(any(call[0] == "submit_buy" for call in client.calls))

    def test_records_are_execution_records_and_have_expected_stages(self):
        client = FakeClient()
        orders = [make_order("000001", "sell"), make_order("000003", "buy")]

        summary = execute_orders(client, orders, execute=True)

        self.assertTrue(all(isinstance(record, ExecutionRecord) for record in summary.records))
        self.assertEqual({record.stage for record in summary.records}, {"cancel", "sell", "buy"})


if __name__ == "__main__":
    unittest.main()
