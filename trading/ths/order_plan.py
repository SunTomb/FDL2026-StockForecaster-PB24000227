"""Load THS rebalance order plans from CSV files."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable

from .models import PlannedOrder

REQUIRED_ORDER_COLUMNS = {
    "action",
    "ts_code",
    "name",
    "order_price",
    "trade_shares",
    "trade_amount",
    "market",
}

ACTION_SIDE = {
    "买入": "buy",
    "增仓": "buy",
    "卖出": "sell",
    "减仓": "sell",
}


def load_order_plan(path: str | Path) -> list[PlannedOrder]:
    """Load executable buy/sell orders from a rebalance CSV plan."""

    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        _validate_columns(reader.fieldnames)
        orders: list[PlannedOrder] = []
        for row_number, row in enumerate(reader, start=2):
            row["_row_number"] = str(row_number)
            if _should_load(row):
                orders.append(_row_to_order(row))
        return orders


def _validate_columns(fieldnames: Iterable[str] | None) -> None:
    actual = set(fieldnames or [])
    missing = sorted(REQUIRED_ORDER_COLUMNS - actual)
    if missing:
        raise ValueError(f"Missing order columns: {', '.join(missing)}")


def _should_load(row: dict[str, str]) -> bool:
    return row.get("action", "").strip() in ACTION_SIDE


def _row_to_order(row: dict[str, str]) -> PlannedOrder:
    action = row["action"].strip()
    ts_code = row["ts_code"].strip()
    side = ACTION_SIDE[action]
    price = round(_parse_float(row, "order_price"), 2)
    shares = abs(_parse_int(row, "trade_shares"))
    if shares == 0:
        raise _row_value_error(row, "shares", "executable buy/sell orders must have non-zero shares")

    return PlannedOrder(
        side=side,
        action=action,
        ts_code=ts_code,
        stock_code=_stock_code_from_ts_code(ts_code),
        name=row["name"].strip(),
        price=price,
        shares=shares,
        amount=_parse_float(row, "trade_amount"),
        market=row["market"].strip(),
        rank=_optional_int(row, "rank_in_plan"),
        score_rank=_optional_int(row, "score_rank"),
    )


def _stock_code_from_ts_code(ts_code: str) -> str:
    return ts_code.split(".", 1)[0].zfill(6)


def _optional_int(row: dict[str, str], column: str) -> int | None:
    value = row.get(column)
    if value is None or str(value).strip() == "":
        return None
    return _parse_int(row, column)


def _parse_float(row: dict[str, str], column: str) -> float:
    value = row.get(column, "")
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise _row_value_error(row, column, f"invalid numeric value {value!r}") from exc
    if not math.isfinite(parsed):
        raise _row_value_error(row, column, f"invalid numeric value {value!r}")
    return parsed


def _parse_int(row: dict[str, str], column: str) -> int:
    value = row.get(column, "")
    try:
        parsed_float = float(str(value).strip())
        if not math.isfinite(parsed_float):
            raise ValueError("non-finite numeric value")
        return int(parsed_float)
    except (TypeError, ValueError) as exc:
        raise _row_value_error(row, column, f"invalid integer value {value!r}") from exc


def _row_value_error(row: dict[str, str], column: str, reason: str) -> ValueError:
    action = row.get("action", "").strip() or "<missing>"
    ts_code = row.get("ts_code", "").strip() or "<missing>"
    row_number = row.get("_row_number", "<unknown>")
    return ValueError(
        f"Invalid order plan value for {column} ({reason}); "
        f"row {row_number}; ts_code={ts_code}, action={action}"
    )
