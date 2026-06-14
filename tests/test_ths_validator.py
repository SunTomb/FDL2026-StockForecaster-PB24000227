"""Tests for THS order validation before browser execution."""

import unittest

from trading.ths import PlannedOrder, WebPosition, validate_orders


class TestThsValidator(unittest.TestCase):
    def order(
        self,
        *,
        side: str = "buy",
        stock_code: str = "600976",
        name: str = "健民集团",
        price: float = 18.12,
        shares: int = 100,
        market: str = "SH",
    ) -> PlannedOrder:
        return PlannedOrder(
            side=side,
            action="买入" if side == "buy" else "卖出",
            ts_code=f"{stock_code}.{market}",
            stock_code=stock_code,
            name=name,
            price=price,
            shares=shares,
            amount=price * shares,
            market=market,
        )

    def position(
        self,
        *,
        stock_code: str = "000001",
        available: int = 200,
        market: str = "SZ",
    ) -> WebPosition:
        return WebPosition(
            stock_code=stock_code,
            name="平安银行",
            balance=available,
            available=available,
            market=market,
            shareholder_account="0123456789",
        )

    def test_valid_buy_and_sell_passes_when_sell_proceeds_cover_buy_cash_need(self) -> None:
        orders = [
            self.order(side="sell", stock_code="000001", price=10.00, shares=200, market="SZ"),
            self.order(side="buy", stock_code="600976", price=18.00, shares=100, market="SH"),
        ]
        positions = {"000001": self.position(stock_code="000001", available=200)}

        validate_orders(orders, available_cash=900.0, positions=positions, cash_buffer=1000.0)

    def test_rejects_non_100_lot_shares_with_stock_code(self) -> None:
        with self.assertRaisesRegex(ValueError, "600976"):
            validate_orders([self.order(shares=150)], available_cash=10000.0, positions={})

    def test_rejects_st_star_st_and_delisting_names_with_stock_code(self) -> None:
        for name in ("ST华英", "*ST商城", "退市园城"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "600976"):
                    validate_orders([self.order(name=name)], available_cash=10000.0, positions={})

    def test_rejects_beijing_stock_exchange_market_with_stock_code(self) -> None:
        with self.assertRaisesRegex(ValueError, "430047"):
            validate_orders(
                [self.order(stock_code="430047", market="北交所")],
                available_cash=10000.0,
                positions={},
            )

    def test_rejects_sell_more_than_available_with_stock_code(self) -> None:
        orders = [self.order(side="sell", stock_code="000001", price=10.00, shares=300, market="SZ")]
        positions = {"000001": self.position(stock_code="000001", available=200)}

        with self.assertRaisesRegex(ValueError, "000001"):
            validate_orders(orders, available_cash=10000.0, positions=positions)

    def test_rejects_sell_without_position_with_stock_code(self) -> None:
        orders = [self.order(side="sell", stock_code="000001", price=10.00, shares=100, market="SZ")]

        with self.assertRaisesRegex(ValueError, "000001"):
            validate_orders(orders, available_cash=10000.0, positions={})

    def test_rejects_net_buy_exceeding_cash_after_sells_with_stock_code(self) -> None:
        orders = [
            self.order(side="sell", stock_code="000001", price=10.00, shares=100, market="SZ"),
            self.order(side="buy", stock_code="600976", price=30.00, shares=100, market="SH"),
        ]
        positions = {"000001": self.position(stock_code="000001", available=100)}

        with self.assertRaisesRegex(ValueError, "600976"):
            validate_orders(orders, available_cash=2000.0, positions=positions, cash_buffer=1000.0)

    def test_rejects_invalid_side_with_stock_code(self) -> None:
        with self.assertRaisesRegex(ValueError, "600976"):
            validate_orders([self.order(side="hold")], available_cash=10000.0, positions={})

    def test_rejects_prices_with_more_than_two_decimals_with_stock_code(self) -> None:
        with self.assertRaisesRegex(ValueError, "600976.*at most two decimals"):
            validate_orders([self.order(price=10.123)], available_cash=10000.0, positions={})

    def test_accepts_prices_with_one_or_zero_decimal_places(self) -> None:
        for price in (10.1, 10.0):
            with self.subTest(price=price):
                validate_orders([self.order(price=price)], available_cash=10000.0, positions={})

    def test_rejects_non_positive_prices_with_stock_code(self) -> None:
        for price in (0.0, -1.0):
            with self.subTest(price=price):
                with self.assertRaisesRegex(ValueError, "600976"):
                    validate_orders([self.order(price=price)], available_cash=10000.0, positions={})


if __name__ == "__main__":
    unittest.main()
