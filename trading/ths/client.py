"""Requests-based THS simulated trading web client.

This module only wraps HTTP form calls and response parsing. Callers remain
responsible for pre-flight validation and for never auto-submitting real orders
without explicit human confirmation.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any
from urllib.parse import urlparse

try:  # pragma: no cover - exercised only when callers omit dependency injection
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

from .config import ThsConfig
from .models import ApiResult, PlannedOrder, StockInfo, WebOrder, WebPosition


QUERY_STOCK_PATH = "/cgiwt/delegate/qrystock/"
TRADE_STOCK_PATH = "/cgiwt/delegate/tradestock/"
UPDATECLASS_FUND_POSITIONS_PATH = "/cgiwt/delegate/updateclass"
UPDATECLASS_ORDERS_PATH = "/cgiwt/delegate/updateclass/"
CANCEL_PATH = "/cgiwt/delegate/cancelDelegated/"

_BUY_COMMAND = "cmd_wt_mairu"
_SELL_COMMAND = "cmd_wt_maichu"
_CANCEL_QUERY_COMMAND = "cmd_qu_chedan"
_OPEN_ORDER_STATUS_MARKERS = ("未成交", "已报")


class ThsWebClient:
    """Small requests-like client for THS web trading endpoints."""

    def __init__(self, config: ThsConfig, session: Any | None = None) -> None:
        self.config = config
        if session is None:
            if requests is None:
                raise RuntimeError("requests is required when no session is provided")
            session = requests.Session()
        self.session = session
        self.headers = self._build_headers(config)

    def _post(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        """POST form data to a THS path and return its JSON object payload."""

        url = self._url(path)
        try:
            response = self.session.post(url, headers=self.headers, data=data, timeout=10)
        except Exception as exc:  # requests-like objects may raise provider-specific errors
            raise RuntimeError(f"THS POST failed for {path}: {exc}") from exc

        try:
            payload = response.json()
        except Exception as exc:
            raise ValueError(f"THS JSON parse failed for {path}: {exc}") from exc

        if not isinstance(payload, dict):
            raise ValueError(f"THS JSON parse failed for {path}: expected object, got {type(payload).__name__}")
        return payload

    def query_fund(self) -> float:
        """Query available fund balance and return available cash (kyje)."""

        payload = self._post(
            UPDATECLASS_FUND_POSITIONS_PATH,
            {"type": _BUY_COMMAND, "updateClass": "qryzijin|"},
        )
        row = _fund_row(payload)
        return _parse_float(row.get("kyje"), "kyje")

    def query_positions(self) -> list[WebPosition]:
        """Query current holdings from THS and parse them into WebPosition rows."""

        payload = self._post(
            UPDATECLASS_FUND_POSITIONS_PATH,
            {"type": _BUY_COMMAND, "updateClass": "qryzijin|qryChicang|"},
        )
        return [
            WebPosition(
                stock_code=str(row.get("d_2102", "")).zfill(6),
                name=str(row.get("d_2103", "")),
                balance=_parse_int(row.get("d_2117"), "d_2117"),
                available=_parse_int(row.get("d_2121"), "d_2121"),
                market=str(row.get("d_2108", "")),
                shareholder_account=str(row.get("d_2106", "")),
                market_code=_optional_str(row.get("d_2167")),
            )
            for row in _data_rows(payload, "qryChicang")
        ]

    def query_orders(self) -> list[WebOrder]:
        """Query cancellable/current orders from THS."""

        payload = self._post(
            UPDATECLASS_ORDERS_PATH,
            {"type": _CANCEL_QUERY_COMMAND, "updateClass": "qryzijin|qryChedan|"},
        )
        return [
            WebOrder(
                contract_id=str(row.get("d_2135", "")),
                order_date=str(row.get("d_2139", "")),
                stock_code=str(row.get("d_2102", "")).zfill(6),
                name=str(row.get("d_2103", "")),
                side=str(row.get("d_2109", "")),
                price=_parse_float(row.get("d_2127"), "d_2127"),
                shares=_parse_int(row.get("d_2126"), "d_2126"),
                status=str(row.get("d_2105", "")),
                market=str(row.get("d_2108", "")),
            )
            for row in _data_rows(payload, "qryChedan")
        ]

    def query_stock(self, stock_code: str, side: str) -> StockInfo:
        """Query trade metadata for a stock before buy or sell submission."""

        command = _side_to_command(side)
        payload = self._post(
            QUERY_STOCK_PATH,
            {"type": command, "stockcode": stock_code},
        )
        data = _stock_data(payload)
        return StockInfo(
            stock_code=stock_code,
            current_price=_parse_optional_float(data.get("st_price")),
            can_buy=_parse_int(data.get("canbuy", 0), "canbuy"),
            market_code=str(data.get("mkcode", "")),
        )

    def submit_buy(self, order: PlannedOrder) -> ApiResult:
        """Submit a buy order form to THS."""

        stock_info = self.query_stock(order.stock_code, "buy")
        shareholder_account = self._shareholder_account_for_ts_code(order.ts_code)
        payload = self._post(
            TRADE_STOCK_PATH,
            {
                "type": _BUY_COMMAND,
                "mkcode": stock_info.market_code,
                "gdzh": shareholder_account,
                "stockcode": order.stock_code,
                "price": f"{order.price:.2f}",
                "amount": str(order.shares),
            },
        )
        return _api_result(payload)

    def submit_sell(self, order: PlannedOrder, position: WebPosition) -> ApiResult:
        """Submit a sell order form to THS using the holding shareholder account."""

        stock_info = self.query_stock(order.stock_code, "sell")
        payload = self._post(
            TRADE_STOCK_PATH,
            {
                "type": _SELL_COMMAND,
                "mkcode": position.market_code or stock_info.market_code,
                "gdzh": position.shareholder_account,
                "stockcode": order.stock_code,
                "price": f"{order.price:.2f}",
                "amount": str(order.shares),
            },
        )
        return _api_result(payload)

    def cancel_order(self, order: WebOrder | dict[str, Any]) -> ApiResult:
        """Cancel a single THS order by contract id and order date."""

        order_data = _order_mapping(order)
        payload = self._post(
            CANCEL_PATH,
            {"htbh": str(order_data["contract_id"]), "wtrq": str(order_data["order_date"])},
        )
        return _api_result(payload)

    def cancel_all_open_orders(self) -> list[ApiResult]:
        """Cancel all queried orders whose status indicates open/unfilled state."""

        results: list[ApiResult] = []
        for order in self.query_orders():
            if any(marker in order.status for marker in _OPEN_ORDER_STATUS_MARKERS):
                results.append(self.cancel_order(order))
        return results

    def _shareholder_account_for_ts_code(self, ts_code: str) -> str:
        suffix = ts_code.rsplit(".", 1)[-1].upper()
        try:
            return self.config.shareholder_accounts[suffix]
        except KeyError as exc:
            raise ValueError(f"No shareholder account configured for ts_code suffix {suffix!r}") from exc

    def _url(self, path: str) -> str:
        return f"{self.config.base_url}{path if path.startswith('/') else '/' + path}"

    @staticmethod
    def _build_headers(config: ThsConfig) -> dict[str, str]:
        parsed = urlparse(config.base_url)
        host = parsed.netloc or parsed.path
        origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else config.base_url
        return {
            "Host": host,
            "Origin": origin,
            "Referer": f"{config.base_url}/",
            "Cookie": config.cookie,
            "User-Agent": config.user_agent,
        }


def _side_to_command(side: str) -> str:
    if side == "buy":
        return _BUY_COMMAND
    if side == "sell":
        return _SELL_COMMAND
    raise ValueError(f"side must be buy or sell, got {side!r}")


def _api_result(payload: dict[str, Any]) -> ApiResult:
    error_code = payload.get("errorcode")
    error_code_text = None if error_code is None else str(error_code)
    return ApiResult(
        success=error_code_text == "0",
        error_code=error_code_text,
        message=str(payload.get("errormsg", "")),
        payload=payload,
    )


def _stock_data(payload: dict[str, Any]) -> dict[str, Any]:
    result = payload.get("result")
    if isinstance(result, dict):
        data = result.get("data")
        if isinstance(data, dict):
            return data
    return payload


def _nested_section(payload: dict[str, Any], section: str) -> dict[str, Any] | None:
    result = payload.get("result", {})
    if not isinstance(result, dict):
        return None
    section_payload = result.get(section)
    if not isinstance(section_payload, dict):
        return None
    error_code = section_payload.get("errorcode")
    if error_code not in (None, 0, "0"):
        message = str(section_payload.get("errormsg", ""))
        raise ValueError(f"THS {section} failed with {error_code}: {message.strip()}")
    return section_payload


def _data_rows(payload: dict[str, Any], section: str | None = None) -> list[dict[str, Any]]:
    rows = payload.get("d")
    if rows is None and section is not None:
        section_payload = _nested_section(payload, section)
        if section_payload is not None:
            section_result = section_payload.get("result", {})
            if isinstance(section_result, dict):
                rows = section_result.get("list")
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise ValueError("THS payload rows must be a list")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("THS payload rows must contain objects")
    return rows


def _fund_row(payload: dict[str, Any]) -> dict[str, Any]:
    rows = _data_rows(payload)
    if rows:
        return rows[0]
    result = payload.get("result", {})
    if isinstance(result, dict):
        section_payload = _nested_section(payload, "qryzijin")
        if section_payload is not None:
            section_result = section_payload.get("result", {})
            if isinstance(section_result, dict):
                data = section_result.get("data")
                if isinstance(data, dict):
                    return data
    raise ValueError("THS fund payload has no available cash row")


def _first_data_row(payload: dict[str, Any]) -> dict[str, Any]:
    rows = _data_rows(payload)
    if not rows:
        raise ValueError("THS payload field d has no rows")
    return rows[0]


def _parse_optional_float(value: Any) -> float:
    if value in (None, "", "None"):
        return 0.0
    return _parse_float(value, "st_price")


def _parse_float(value: Any, field_name: str) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid THS numeric field {field_name}: {value!r}") from exc


def _parse_int(value: Any, field_name: str) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid THS integer field {field_name}: {value!r}") from exc


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


def _order_mapping(order: WebOrder | dict[str, Any]) -> dict[str, Any]:
    if isinstance(order, dict):
        return order
    if is_dataclass(order):
        return asdict(order)
    raise TypeError(f"Unsupported order type for cancellation: {type(order).__name__}")
