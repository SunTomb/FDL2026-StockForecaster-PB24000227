"""Execution recording helpers for THS simulated trading."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from trading.ths.models import ExecutionRecord

OUTPUT_FIELDS = [
    "timestamp",
    "stage",
    "side",
    "stock_code",
    "name",
    "price",
    "shares",
    "amount",
    "success",
    "error_code",
    "message",
]

SENSITIVE_PATTERN = re.compile(r"\b(cookie|ticket|utk)\b|fake_secret[^\s,;]*", re.IGNORECASE)


def _timestamp_value(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _safe_text(value: object) -> str:
    text = "" if value is None else str(value)
    sanitized = SENSITIVE_PATTERN.sub("", text)
    return " ".join(sanitized.split())


def record_to_dict(record: ExecutionRecord) -> dict[str, Any]:
    data = asdict(record)
    return {
        "timestamp": _timestamp_value(data.get("timestamp")),
        "stage": _safe_text(data.get("stage")),
        "side": _safe_text(data.get("side")),
        "stock_code": _safe_text(data.get("stock_code")),
        "name": _safe_text(data.get("name")),
        "price": float(data.get("price") or 0.0),
        "shares": int(data.get("shares") or 0),
        "amount": float(data.get("amount") or 0.0),
        "success": bool(data.get("success")),
        "error_code": _safe_text(data.get("error_code")),
        "message": _safe_text(data.get("message")),
    }


def write_execution_records(
    records: list[ExecutionRecord], csv_path: str | Path, json_path: str | Path
) -> None:
    csv_file = Path(csv_path)
    json_file = Path(json_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    json_file.parent.mkdir(parents=True, exist_ok=True)

    rows = [record_to_dict(record) for record in records]
    rows = [{field: row[field] for field in OUTPUT_FIELDS} for row in rows]
    pd.DataFrame(rows, columns=OUTPUT_FIELDS).to_csv(csv_file, index=False, encoding="utf-8-sig")
    json_file.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
