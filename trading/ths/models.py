"""Data models for THS batch trading support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PlannedOrder:
    """A planned rebalance order loaded from a CSV order plan."""

    side: str
    action: str
    ts_code: str
    stock_code: str
    name: str
    price: float
    shares: int
    amount: float
    market: str
    rank: int | None = None
    score_rank: int | None = None

    @property
    def price_text(self) -> str:
        """Return the order price formatted for THS input."""

        return f"{self.price:.2f}"


@dataclass(frozen=True)
class WebPosition:
    """A holding row parsed from the THS web interface."""

    stock_code: str
    name: str
    balance: int
    available: int
    market: str
    shareholder_account: str
    market_code: str | None = None


@dataclass(frozen=True)
class WebOrder:
    """An order row parsed from the THS web interface."""

    contract_id: str
    order_date: str
    stock_code: str
    name: str
    side: str
    price: float
    shares: int
    status: str
    market: str


@dataclass(frozen=True)
class StockInfo:
    """Live stock trading metadata returned by the THS page."""

    stock_code: str
    current_price: float
    can_buy: int
    market_code: str


@dataclass(frozen=True)
class ApiResult:
    """Normalized result from a THS browser/API operation."""

    success: bool
    error_code: str | None
    message: str
    payload: Any = None


@dataclass(frozen=True)
class ExecutionRecord:
    """Audit record for one execution step in the batch trading flow."""

    timestamp: str
    stage: str
    side: str
    stock_code: str
    name: str
    price: float
    shares: int
    amount: float
    success: bool
    error_code: str | None
    message: str
