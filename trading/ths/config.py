"""Configuration loading for safe THS simulated trading clients."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


_REQUIRED_FIELDS = ("base_url", "cookie", "user_agent", "shareholder_accounts")
_REQUIRED_MARKETS = ("SZ", "SH")


@dataclass(frozen=True)
class ThsConfig:
    """Local THS simulated trading client configuration."""

    base_url: str
    cookie: str
    user_agent: str
    shareholder_accounts: dict[str, str]

    def __repr__(self) -> str:
        return (
            "ThsConfig("
            f"base_url={self.base_url!r}, "
            "cookie=<redacted>, "
            f"user_agent={self.user_agent!r}, "
            f"shareholder_accounts={self.shareholder_accounts!r}"
            ")"
        )


def load_config(path: str | Path) -> ThsConfig:
    """Load and validate a local THS simulated trading JSON config file."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("THS config must be a JSON object")

    for field_name in _REQUIRED_FIELDS:
        if field_name not in data:
            raise ValueError(f"Missing required THS config field: {field_name}")

    shareholder_accounts = data["shareholder_accounts"]
    if not isinstance(shareholder_accounts, dict):
        raise ValueError("THS config field shareholder_accounts must be an object")

    for market in _REQUIRED_MARKETS:
        if market not in shareholder_accounts:
            raise ValueError(f"Missing required shareholder account: {market}")

    base_url = _require_string(data, "base_url").rstrip("/")

    return ThsConfig(
        base_url=base_url,
        cookie=_require_string(data, "cookie"),
        user_agent=_require_string(data, "user_agent"),
        shareholder_accounts={
            market: _require_shareholder_account(shareholder_accounts, market)
            for market in _REQUIRED_MARKETS
        },
    )


def _require_string(data: dict[str, Any], field_name: str) -> str:
    value = data[field_name]
    if not isinstance(value, str) or not value:
        raise ValueError(f"THS config field {field_name} must be a non-empty string")
    return value


def _require_shareholder_account(accounts: dict[str, Any], market: str) -> str:
    value = accounts[market]
    if not isinstance(value, str) or not value:
        raise ValueError(f"Shareholder account {market} must be a non-empty string")
    return value
