"""Safe executor orchestration for THS simulated trading."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from trading.ths.models import ApiResult, ExecutionRecord, PlannedOrder, WebPosition
from trading.ths.validator import validate_orders


@dataclass(frozen=True)
class ExecutionSummary:
    records: list[ExecutionRecord]
    submitted_count: int
    failed_count: int


def _now() -> str:
    return datetime.now().isoformat()


def _result_success(result: ApiResult) -> bool:
    return bool(result.success)


def _result_error_code(result: ApiResult) -> str | None:
    return result.error_code


def _result_message(result: ApiResult) -> str:
    return result.message


def _record(stage: str, order: PlannedOrder | None, result: ApiResult | None = None, message: str = "") -> ExecutionRecord:
    success = True if result is None else _result_success(result)
    return ExecutionRecord(
        timestamp=_now(),
        stage=stage,
        side="" if order is None else order.side,
        stock_code="" if order is None else order.stock_code,
        name="" if order is None else order.name,
        price=0.0 if order is None else order.price,
        shares=0 if order is None else order.shares,
        amount=0.0 if order is None else order.amount,
        success=success,
        error_code=None if result is None else _result_error_code(result),
        message=message if result is None else _result_message(result),
    )


def _positions_by_stock(positions: list[WebPosition]) -> dict[str, WebPosition]:
    return {position.stock_code: position for position in positions}


def _summarize(records: list[ExecutionRecord]) -> ExecutionSummary:
    return ExecutionSummary(
        records=records,
        submitted_count=sum(1 for record in records if record.stage in {"sell", "buy"} and record.success),
        failed_count=sum(1 for record in records if not record.success),
    )


def execute_orders(
    client,
    orders: list[PlannedOrder],
    execute: bool = False,
    cash_buffer: float = 1_000.0,
) -> ExecutionSummary:
    fund = float(client.query_fund())
    positions = _positions_by_stock(client.query_positions())
    validate_orders(orders, fund, positions, cash_buffer=cash_buffer)

    records: list[ExecutionRecord] = []
    if not execute:
        for order in orders:
            records.append(_record("dry_run", order, message="validated"))
        return _summarize(records)

    for result in client.cancel_all_open_orders():
        records.append(_record("cancel", None, result))
    if any(record.stage == "cancel" and not record.success for record in records):
        return _summarize(records)

    fund = float(client.query_fund())
    positions = _positions_by_stock(client.query_positions())
    validate_orders(orders, fund, positions, cash_buffer=cash_buffer)

    sell_orders = [order for order in orders if order.side == "sell"]
    buy_orders = [order for order in orders if order.side == "buy"]

    for order in sell_orders:
        result = client.submit_sell(order, positions[order.stock_code])
        records.append(_record("sell", order, result))
        if not result.success:
            return _summarize(records)

    if not buy_orders:
        return _summarize(records)

    fund = float(client.query_fund())
    positions = _positions_by_stock(client.query_positions())
    validate_orders(buy_orders, fund, positions, cash_buffer=cash_buffer)

    for order in buy_orders:
        result = client.submit_buy(order)
        records.append(_record("buy", order, result))
        if not result.success:
            return _summarize(records)

    return _summarize(records)
