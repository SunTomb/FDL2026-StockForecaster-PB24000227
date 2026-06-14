"""Tests for the THS web client using a fake session only."""

from __future__ import annotations

import unittest

from trading.ths import PlannedOrder, ThsWebClient, WebPosition
from trading.ths.config import ThsConfig


class FakeResponse:
    def __init__(self, payload=None, json_error: Exception | None = None):
        self.payload = payload
        self.json_error = json_error

    def json(self):
        if self.json_error is not None:
            raise self.json_error
        return self.payload


class FakeSession:
    def __init__(self):
        self.calls = []
        self.responses = []
        self.error: Exception | None = None

    def queue(self, payload):
        self.responses.append(FakeResponse(payload))

    def queue_json_error(self, exc: Exception):
        self.responses.append(FakeResponse(json_error=exc))

    def post(self, url, *, headers, data, timeout):
        self.calls.append({"url": url, "headers": headers, "data": data, "timeout": timeout})
        if self.error is not None:
            raise self.error
        if not self.responses:
            raise AssertionError("No fake response queued")
        return self.responses.pop(0)


class TestThsWebClient(unittest.TestCase):
    def config(self) -> ThsConfig:
        return ThsConfig(
            base_url="https://mock.ths.com",
            cookie="cid=fake-cookie",
            user_agent="FakeBrowser/1.0",
            shareholder_accounts={"SH": "A123456789", "SZ": "0123456789"},
        )

    def client(self, session: FakeSession) -> ThsWebClient:
        return ThsWebClient(self.config(), session=session)

    def buy_order(self) -> PlannedOrder:
        return PlannedOrder(
            side="buy",
            action="买入",
            ts_code="600976.SH",
            stock_code="600976",
            name="健民集团",
            price=18.126,
            shares=200,
            amount=3625.2,
            market="SH",
        )

    def test_post_uses_configured_headers_timeout_and_returns_json(self) -> None:
        session = FakeSession()
        session.queue({"errorcode": "0", "errormsg": "ok"})
        client = self.client(session)

        payload = client._post("/cgiwt/delegate/updateclass", {"type": "cmd_wt_mairu"})

        self.assertEqual({"errorcode": "0", "errormsg": "ok"}, payload)
        self.assertEqual("https://mock.ths.com/cgiwt/delegate/updateclass", session.calls[0]["url"])
        self.assertEqual(10, session.calls[0]["timeout"])
        headers = session.calls[0]["headers"]
        self.assertEqual("mock.ths.com", headers["Host"])
        self.assertEqual("https://mock.ths.com", headers["Origin"])
        self.assertEqual("https://mock.ths.com/", headers["Referer"])
        self.assertEqual("cid=fake-cookie", headers["Cookie"])
        self.assertEqual("FakeBrowser/1.0", headers["User-Agent"])

    def test_post_wraps_request_and_json_failures(self) -> None:
        session = FakeSession()
        session.error = RuntimeError("boom")
        with self.assertRaisesRegex(RuntimeError, "THS POST failed.*qrystock"):
            self.client(session)._post("/cgiwt/delegate/qrystock/", {})

        json_session = FakeSession()
        json_session.queue_json_error(ValueError("not json"))
        with self.assertRaisesRegex(ValueError, "THS JSON parse failed.*qrystock"):
            self.client(json_session)._post("/cgiwt/delegate/qrystock/", {})

    def test_api_result_success_uses_string_errorcode_zero_and_message(self) -> None:
        session = FakeSession()
        session.queue({"errorcode": 0, "errormsg": "已报", "htbh": "H1"})
        client = self.client(session)

        result = client.cancel_order({"contract_id": "H1", "order_date": "20260605"})

        self.assertTrue(result.success)
        self.assertEqual("0", result.error_code)
        self.assertEqual("已报", result.message)
        self.assertEqual("H1", result.payload["htbh"])

    def test_query_fund_posts_updateclass_and_parses_available_cash(self) -> None:
        session = FakeSession()
        session.queue({"errorcode": "0", "d": [{"kyje": "12345.67"}]})

        cash = self.client(session).query_fund()

        self.assertEqual(12345.67, cash)
        call = session.calls[0]
        self.assertTrue(call["url"].endswith("/cgiwt/delegate/updateclass"))
        self.assertEqual({"type": "cmd_wt_mairu", "updateClass": "qryzijin|"}, call["data"])

    def test_query_fund_parses_nested_qryzijin_result(self) -> None:
        session = FakeSession()
        session.queue({"errorcode": 0, "result": {"qryzijin": {"result": {"data": {"kyje": "54321.09"}}}}})

        cash = self.client(session).query_fund()

        self.assertEqual(54321.09, cash)

    def test_query_fund_surfaces_nested_ths_error(self) -> None:
        session = FakeSession()
        session.queue(
            {
                "errorcode": 0,
                "result": {
                    "qryzijin": {"errorcode": -1011, "errormsg": "资金账号不存在。   ", "result": None},
                    "qryChicang": {"errorcode": -1011, "errormsg": "资金账号不存在。   ", "result": None},
                },
            }
        )

        with self.assertRaisesRegex(ValueError, "qryzijin.*-1011.*资金账号不存在"):
            self.client(session).query_fund()

        session = FakeSession()
        session.queue(
            {
                "errorcode": 0,
                "result": {
                    "qryChicang": {
                        "result": {
                            "list": [
                                {
                                    "d_2102": "600976",
                                    "d_2103": "健民集团",
                                    "d_2117": "2200",
                                    "d_2121": "2100",
                                    "d_2108": "上海A股",
                                    "d_2106": "A542564438",
                                    "d_2167": "1",
                                }
                            ]
                        }
                    }
                },
            }
        )

        positions = self.client(session).query_positions()

        self.assertEqual(1, len(positions))
        self.assertEqual("600976", positions[0].stock_code)
        self.assertEqual("健民集团", positions[0].name)
        self.assertEqual(2200, positions[0].balance)
        self.assertEqual(2100, positions[0].available)

    def test_query_orders_parses_nested_qrychedan_result(self) -> None:
        session = FakeSession()
        session.queue(
            {
                "errorcode": 0,
                "result": {
                    "qryChedan": {
                        "result": {
                            "list": [
                                {
                                    "d_2135": "H999",
                                    "d_2139": "20260605",
                                    "d_2102": "002328",
                                    "d_2103": "新朋股份",
                                    "d_2109": "卖出",
                                    "d_2127": "9.08",
                                    "d_2126": "100",
                                    "d_2105": "未成交",
                                    "d_2108": "深圳A股",
                                }
                            ]
                        }
                    }
                },
            }
        )

        orders = self.client(session).query_orders()

        self.assertEqual(1, len(orders))
        self.assertEqual("H999", orders[0].contract_id)
        self.assertEqual("002328", orders[0].stock_code)
        self.assertEqual("未成交", orders[0].status)

    def test_query_positions_posts_updateclass_and_parses_d_fields(self) -> None:
        session = FakeSession()
        session.queue(
            {
                "errorcode": "0",
                "d": [
                    {
                        "d_2102": "000001",
                        "d_2103": "平安银行",
                        "d_2117": "300",
                        "d_2121": "200",
                        "d_2108": "深圳A股",
                        "d_2106": "0123456789",
                        "d_2167": "0",
                    }
                ],
            }
        )

        positions = self.client(session).query_positions()

        self.assertEqual(1, len(positions))
        self.assertEqual(
            WebPosition(
                stock_code="000001",
                name="平安银行",
                balance=300,
                available=200,
                market="深圳A股",
                shareholder_account="0123456789",
                market_code="0",
            ),
            positions[0],
        )
        self.assertEqual(
            {"type": "cmd_wt_mairu", "updateClass": "qryzijin|qryChicang|"},
            session.calls[0]["data"],
        )

    def test_query_orders_posts_trailing_slash_updateclass_and_parses_d_fields(self) -> None:
        session = FakeSession()
        session.queue(
            {
                "errorcode": "0",
                "d": [
                    {
                        "d_2135": "H123",
                        "d_2139": "20260605",
                        "d_2102": "600976",
                        "d_2103": "健民集团",
                        "d_2109": "买入",
                        "d_2127": "18.13",
                        "d_2126": "200",
                        "d_2105": "已报",
                        "d_2108": "上海A股",
                    }
                ],
            }
        )

        orders = self.client(session).query_orders()

        self.assertEqual("H123", orders[0].contract_id)
        self.assertEqual("20260605", orders[0].order_date)
        self.assertEqual("600976", orders[0].stock_code)
        self.assertEqual("买入", orders[0].side)
        self.assertEqual(18.13, orders[0].price)
        self.assertEqual(200, orders[0].shares)
        self.assertEqual("已报", orders[0].status)
        self.assertTrue(session.calls[0]["url"].endswith("/cgiwt/delegate/updateclass/"))
        self.assertEqual(
            {"type": "cmd_qu_chedan", "updateClass": "qryzijin|qryChedan|"},
            session.calls[0]["data"],
        )

    def test_query_stock_maps_buy_sell_commands_and_parses_stock_info(self) -> None:
        session = FakeSession()
        session.queue({"errorcode": "0", "st_price": "18.13", "canbuy": "300", "mkcode": "1"})
        session.queue({"errorcode": "0", "st_price": "18.10", "canbuy": "100", "mkcode": "1"})
        client = self.client(session)

        buy_info = client.query_stock("600976", "buy")
        sell_info = client.query_stock("600976", "sell")

        self.assertEqual("600976", buy_info.stock_code)
        self.assertEqual(18.13, buy_info.current_price)
        self.assertEqual(300, buy_info.can_buy)
        self.assertEqual("1", buy_info.market_code)
        self.assertEqual("cmd_wt_mairu", session.calls[0]["data"]["type"])
        self.assertEqual("cmd_wt_maichu", session.calls[1]["data"]["type"])
        self.assertTrue(session.calls[0]["url"].endswith("/cgiwt/delegate/qrystock/"))

    def test_query_stock_parses_nested_result_data(self) -> None:
        session = FakeSession()
        session.queue(
            {
                "errorcode": 0,
                "errormsg": "查询成功",
                "result": {
                    "data": {
                        "st_price": "9.220",
                        "canbuy": "6800",
                        "mkcode": 2,
                    }
                },
            }
        )

        stock_info = self.client(session).query_stock("603136", "sell")

        self.assertEqual("603136", stock_info.stock_code)
        self.assertEqual(9.22, stock_info.current_price)
        self.assertEqual(6800, stock_info.can_buy)
        self.assertEqual("2", stock_info.market_code)

    def test_query_stock_allows_missing_price_when_trade_metadata_exists(self) -> None:
        session = FakeSession()
        session.queue(
            {
                "errorcode": -99,
                "errormsg": "暂时不提供后台查询证券行情服务",
                "result": {
                    "data": {
                        "canbuy": "6300",
                        "mkcode": 1,
                    }
                },
            }
        )

        stock_info = self.client(session).query_stock("603177", "sell")

        self.assertEqual("603177", stock_info.stock_code)
        self.assertEqual(0.0, stock_info.current_price)
        self.assertEqual(6300, stock_info.can_buy)
        self.assertEqual("1", stock_info.market_code)

    def test_submit_buy_queries_stock_and_posts_formatted_order_with_suffix_shareholder(self) -> None:
        session = FakeSession()
        session.queue({"errorcode": "0", "st_price": "18.13", "canbuy": "1000", "mkcode": "1"})
        session.queue({"errorcode": "0", "errormsg": "委托成功", "htbh": "B1"})

        result = self.client(session).submit_buy(self.buy_order())

        self.assertTrue(result.success)
        self.assertEqual("委托成功", result.message)
        trade_call = session.calls[1]
        self.assertTrue(trade_call["url"].endswith("/cgiwt/delegate/tradestock/"))
        self.assertEqual(
            {
                "type": "cmd_wt_mairu",
                "mkcode": "1",
                "gdzh": "A123456789",
                "stockcode": "600976",
                "price": "18.13",
                "amount": "200",
            },
            trade_call["data"],
        )

    def test_submit_sell_uses_position_shareholder_account(self) -> None:
        session = FakeSession()
        session.queue({"errorcode": "0", "st_price": "10.01", "canbuy": "0", "mkcode": "0"})
        session.queue({"errorcode": "0", "errormsg": "卖出成功"})
        order = PlannedOrder(
            side="sell",
            action="减仓",
            ts_code="000001.SZ",
            stock_code="000001",
            name="平安银行",
            price=10.006,
            shares=100,
            amount=1000.6,
            market="SZ",
        )
        position = WebPosition(
            stock_code="000001",
            name="平安银行",
            balance=300,
            available=200,
            market="深圳A股",
            shareholder_account="POSITION-GDZH",
            market_code="0",
        )

        result = self.client(session).submit_sell(order, position)

        self.assertTrue(result.success)
        self.assertEqual(
            {
                "type": "cmd_wt_maichu",
                "mkcode": "0",
                "gdzh": "POSITION-GDZH",
                "stockcode": "000001",
                "price": "10.01",
                "amount": "100",
            },
            session.calls[1]["data"],
        )

    def test_submit_sell_prefers_position_market_code(self) -> None:
        session = FakeSession()
        session.queue({"errorcode": -99, "errormsg": "行情服务不可用", "result": {"data": {"canbuy": "6800", "mkcode": 1}}})
        session.queue({"errorcode": "0", "errormsg": "卖出成功"})
        order = PlannedOrder(
            side="sell",
            action="卖出",
            ts_code="603136.SH",
            stock_code="603136",
            name="天目湖",
            price=9.23,
            shares=6800,
            amount=-62764.0,
            market="上海A股",
        )
        position = WebPosition(
            stock_code="603136",
            name="天目湖",
            balance=6800,
            available=6800,
            market="上海A股",
            shareholder_account="A542564438",
            market_code="2",
        )

        result = self.client(session).submit_sell(order, position)

        self.assertTrue(result.success)
        self.assertEqual("2", session.calls[1]["data"]["mkcode"])
        self.assertEqual("A542564438", session.calls[1]["data"]["gdzh"])


        session = FakeSession()
        session.queue(
            {
                "errorcode": "0",
                "d": [
                    {"d_2135": "H1", "d_2139": "20260605", "d_2102": "1", "d_2103": "A", "d_2109": "买入", "d_2127": "1", "d_2126": "100", "d_2105": "未成交", "d_2108": "SZ"},
                    {"d_2135": "H2", "d_2139": "20260605", "d_2102": "2", "d_2103": "B", "d_2109": "买入", "d_2127": "2", "d_2126": "100", "d_2105": "已报", "d_2108": "SZ"},
                    {"d_2135": "H3", "d_2139": "20260605", "d_2102": "3", "d_2103": "C", "d_2109": "买入", "d_2127": "3", "d_2126": "100", "d_2105": "已成交", "d_2108": "SZ"},
                ],
            }
        )
        session.queue({"errorcode": "0", "errormsg": "撤单1"})
        session.queue({"errorcode": "1", "errormsg": "撤单2失败"})

        results = self.client(session).cancel_all_open_orders()

        self.assertEqual(2, len(results))
        self.assertTrue(results[0].success)
        self.assertFalse(results[1].success)
        self.assertEqual(
            {"htbh": "H1", "wtrq": "20260605"},
            session.calls[1]["data"],
        )
        self.assertEqual(
            {"htbh": "H2", "wtrq": "20260605"},
            session.calls[2]["data"],
        )
        self.assertTrue(session.calls[1]["url"].endswith("/cgiwt/delegate/cancelDelegated/"))


if __name__ == "__main__":
    unittest.main()
