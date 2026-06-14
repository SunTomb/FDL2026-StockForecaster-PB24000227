"""Pre-flight validation for THS planned orders."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math

from .models import PlannedOrder, WebPosition

_FORBIDDEN_NAME_MARKERS = ("*ST", "ST", "退市")
_VALID_SIDES = {"buy", "sell"}


def validate_orders(
    orders: list[PlannedOrder],
    available_cash: float,
    positions: dict[str, WebPosition],
    cash_buffer: float = 1000.0,
) -> None:
    """Validate planned THS orders before any browser/API execution."""

    total_buy = 0.0
    total_sell = 0.0
    buy_stock_codes: list[str] = []

    for order in orders:
        _validate_order_fields(order)
        amount = order.price * order.shares
        if order.side == "buy":
            total_buy += amount
            buy_stock_codes.append(order.stock_code)
        else:
            _validate_sell_position(order, positions)
            total_sell += amount

    if total_buy > available_cash + total_sell - cash_buffer:
        stock_code = buy_stock_codes[0] if buy_stock_codes else "<no-buy-order>"
        raise ValueError(
            f"Order validation failed for {stock_code}: total buy amount {total_buy:.2f} "
            f"exceeds available cash {available_cash:.2f} plus sell proceeds {total_sell:.2f} "
            f"minus cash buffer {cash_buffer:.2f}"
        )


def _validate_order_fields(order: PlannedOrder) -> None:
    if order.side not in _VALID_SIDES:
        raise ValueError(
            f"Order validation failed for {order.stock_code}: side must be buy or sell, got {order.side!r}"
        )
    if order.shares <= 0 or order.shares % 100 != 0:
        raise ValueError(
            f"Order validation failed for {order.stock_code}: shares must be positive 100-share lots, "
            f"got {order.shares}"
        )
    if not _is_two_decimal_positive_price(order.price):
        raise ValueError(
            f"Order validation failed for {order.stock_code}: price must be positive and have at most two decimals, "
            f"got {order.price!r}"
        )
    if any(marker in order.name for marker in _FORBIDDEN_NAME_MARKERS):
        raise ValueError(
            f"Order validation failed for {order.stock_code}: forbidden stock name {order.name!r}"
        )
    if order.market == "北交所":
        raise ValueError(
            f"Order validation failed for {order.stock_code}: 北交所 market is not supported"
        )


def _validate_sell_position(order: PlannedOrder, positions: dict[str, WebPosition]) -> None:
    position = positions.get(order.stock_code)
    if position is None:
        raise ValueError(
            f"Order validation failed for {order.stock_code}: sell order requires an existing position"
        )
    if order.shares > position.available:
        raise ValueError(
            f"Order validation failed for {order.stock_code}: sell shares {order.shares} exceed "
            f"available shares {position.available}"
        )


def _is_two_decimal_positive_price(price: float) -> bool:
    if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
        return False
    try:
        decimal_price = Decimal(str(price))
    except InvalidOperation:
        return False
    return decimal_price == decimal_price.quantize(Decimal("0.01"))
