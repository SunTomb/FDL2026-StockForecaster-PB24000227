"""Tests for simulated trading assistant order queues."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.trading_assistant import Order, fill_order, load_orders, mark_done, read_progress, replace_control_text


class TradingAssistantTest(unittest.TestCase):
    def test_loads_buy_orders_from_dashboard_profile(self) -> None:
        data = {
            "profiles": {
                "composite": {
                    "rows": [
                        {
                            "action": "买入",
                            "rank": 1,
                            "ts_code": "000636.SZ",
                            "name": "风华高科",
                            "reference_price": 41.38,
                            "target_shares": 800,
                            "rounded_amount": 33104.0,
                        },
                        {
                            "action": "保持",
                            "rank": 2,
                            "ts_code": "000001.SZ",
                            "name": "平安银行",
                            "reference_price": 10.7,
                            "target_shares": 0,
                            "rounded_amount": 0.0,
                        },
                    ]
                }
            }
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            dashboard_path = Path(temp_dir) / "dashboard_data.json"
            dashboard_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

            orders = load_orders(dashboard_path, profile="composite")

        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].symbol, "000636")
        self.assertEqual(orders[0].side, "买入")
        self.assertEqual(orders[0].name, "风华高科")
        self.assertEqual(orders[0].price, 41.38)
        self.assertEqual(orders[0].shares, 800)
        self.assertEqual(orders[0].amount, 33104.0)

    def test_mark_done_records_completed_order_keys(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            progress_path = Path(temp_dir) / "progress.json"

            mark_done(progress_path, "composite", 1, "000636")
            progress = read_progress(progress_path)

        self.assertEqual(progress["completed"], ["composite:1:000636"])
    def test_fill_order_only_sets_fields_without_submit(self) -> None:
        class Recorder:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str | float | int]] = []

            def select_side(self, side: str) -> None:
                self.calls.append(("side", side))

            def set_symbol(self, symbol: str) -> None:
                self.calls.append(("symbol", symbol))

            def set_price(self, price: float) -> None:
                self.calls.append(("price", price))

            def set_shares(self, shares: int) -> None:
                self.calls.append(("shares", shares))

        adapter = Recorder()
        order = Order(profile="composite", rank=1, symbol="000636", side="买入", name="风华高科", price=41.38, shares=800, amount=33104.0)

        fill_order(adapter, order)

        self.assertEqual(adapter.calls, [("side", "买入"), ("symbol", "000636"), ("price", 41.38), ("shares", 800)])
    def test_replace_control_text_clicks_and_types_value(self) -> None:
        class Control:
            def __init__(self) -> None:
                self.clicked = False

            def click_input(self) -> None:
                self.clicked = True

        class Keyboard:
            def __init__(self) -> None:
                self.sent: list[str] = []

            def send_keys(self, keys: str, with_spaces: bool = False) -> None:
                self.sent.append(keys)

        control = Control()
        keyboard = Keyboard()

        replace_control_text(control, "000636", keyboard=keyboard)

        self.assertTrue(control.clicked)
        self.assertEqual(keyboard.sent, ["^a", "000636"])


if __name__ == "__main__":
    unittest.main()
