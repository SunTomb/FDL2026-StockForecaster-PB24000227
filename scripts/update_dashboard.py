"""Generate static dashboard data for daily trading decisions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(number) else number


def _format_date(value: str | pd.Timestamp) -> str:
    return pd.to_datetime(str(value), format="%Y%m%d", errors="coerce").strftime("%Y-%m-%d")


def _action(delta: float, tolerance: float = 1.0) -> str:
    if delta > tolerance:
        return "买入"
    if delta < -tolerance:
        return "卖出"
    return "保持"


def _rebalance_action(current_amount: float, target_amount: float) -> str:
    if current_amount <= 1.0 and target_amount > 1.0:
        return "买入"
    if current_amount > 1.0 and target_amount <= 1.0:
        return "卖出"
    delta = target_amount - current_amount
    if delta > 1.0:
        return "增仓"
    if delta < -1.0:
        return "减仓"
    return "保持"


def make_stock_reference(basic: pd.DataFrame, daily: pd.DataFrame) -> dict[str, dict[str, Any]]:
    names = basic[["ts_code", "name"]].copy()
    names["ts_code"] = names["ts_code"].astype(str)

    prices = daily[["ts_code", "close", "vwap"]].copy()
    prices["ts_code"] = prices["ts_code"].astype(str)
    prices["reference_price"] = prices[["close", "vwap"]].max(axis=1)

    reference = names.merge(prices[["ts_code", "reference_price"]], on="ts_code", how="left")
    return {
        str(row["ts_code"]): {
            "name": str(row.get("name", "")),
            "reference_price": _to_float(row.get("reference_price")),
        }
        for row in reference.to_dict("records")
    }


def _lot_sizing(target_amount: float, reference_price: float) -> dict[str, float]:
    if reference_price <= 0.0:
        return {"target_shares": 0, "rounded_amount": 0.0, "cash_buffer": target_amount}
    target_shares = math.floor(target_amount / reference_price / 100.0) * 100
    rounded_amount = target_shares * reference_price
    return {
        "target_shares": int(target_shares),
        "rounded_amount": rounded_amount,
        "cash_buffer": target_amount - rounded_amount,
    }


def _positions_map(positions: pd.DataFrame | None) -> dict[str, dict[str, float]]:
    if positions is None or positions.empty:
        return {}
    data = positions.copy()
    if "market_value" not in data.columns:
        data["market_value"] = 0.0
    if "shares" not in data.columns:
        data["shares"] = 0.0
    result: dict[str, dict[str, float]] = {}
    for row in data.to_dict("records"):
        code = str(row["ts_code"])
        result[code] = {
            "shares": _to_float(row.get("shares")),
            "market_value": _to_float(row.get("market_value")),
        }
    return result


def _profile_payload(
    profile: str,
    recommendations: pd.DataFrame,
    positions: pd.DataFrame | None,
    capital: float,
    stock_reference: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    position_map = _positions_map(positions)
    rec = recommendations.copy()
    rec["ts_code"] = rec["ts_code"].astype(str)
    rec_codes = set(rec["ts_code"])
    rows: list[dict[str, Any]] = []

    for item in rec.to_dict("records"):
        code = str(item["ts_code"])
        current = position_map.get(code, {"shares": 0.0, "market_value": 0.0})
        target_amount = _to_float(item.get("target_amount"))
        current_amount = current["market_value"]
        delta = target_amount - current_amount
        reference = (stock_reference or {}).get(code, {})
        reference_price = _to_float(reference.get("reference_price"))
        lot_sizing = _lot_sizing(target_amount, reference_price)
        rows.append(
            {
                "profile": profile,
                "trade_date": str(pd.to_datetime(item["trade_date"]).date()),
                "rank": int(item.get("rank", 0)),
                "ts_code": code,
                "name": str(reference.get("name", "")),
                "score": _to_float(item.get("score")),
                "target_weight": _to_float(item.get("weight")),
                "reference_price": reference_price,
                "target_shares": lot_sizing["target_shares"],
                "rounded_amount": lot_sizing["rounded_amount"],
                "cash_buffer": lot_sizing["cash_buffer"],
                "target_amount": target_amount,
                "current_shares": current["shares"],
                "current_amount": current_amount,
                "trade_amount": delta,
                "action": _rebalance_action(current_amount, target_amount),
            }
        )

    for code, current in position_map.items():
        if code in rec_codes:
            continue
        rows.append(
            {
                "profile": profile,
                "trade_date": str(pd.to_datetime(rec["trade_date"].iloc[0]).date()) if not rec.empty else "",
                "rank": None,
                "ts_code": code,
                "name": str((stock_reference or {}).get(code, {}).get("name", "")),
                "score": None,
                "target_weight": 0.0,
                "reference_price": _to_float((stock_reference or {}).get(code, {}).get("reference_price")),
                "target_shares": 0,
                "rounded_amount": 0.0,
                "cash_buffer": 0.0,
                "target_amount": 0.0,
                "current_shares": current["shares"],
                "current_amount": current["market_value"],
                "trade_amount": -current["market_value"],
                "action": "卖出",
            }
        )

    target_total = sum(row["target_amount"] for row in rows)
    current_total = sum(row["current_amount"] for row in rows)
    turnover = sum(abs(row["trade_amount"]) for row in rows) / capital if capital else 0.0
    return {
        "summary": {
            "holding_count": int(len(rec)),
            "target_amount": target_total,
            "current_amount": current_total,
            "target_exposure": target_total / capital if capital else 0.0,
            "cash_weight": max(0.0, 1.0 - target_total / capital) if capital else 0.0,
            "turnover": turnover,
            "buy_count": sum(1 for row in rows if row["action"] in {"买入", "增仓"}),
            "sell_count": sum(1 for row in rows if row["action"] in {"卖出", "减仓"}),
        },
        "rows": rows,
    }


def build_dashboard_data(
    recommendations: dict[str, pd.DataFrame],
    positions: pd.DataFrame | None,
    signal_date: str,
    model_name: str,
    capital: float,
    stock_reference: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "summary": {
            "signal_date": _format_date(signal_date),
            "model_name": model_name,
            "capital": float(capital),
            "profiles": list(recommendations.keys()),
        },
        "profiles": {
            profile: _profile_payload(profile, frame, positions=positions, capital=capital, stock_reference=stock_reference)
            for profile, frame in recommendations.items()
        },
    }


def export_dashboard_data(data: dict[str, Any], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_recommendations(input_dir: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(input_dir)
    recommendations: dict[str, pd.DataFrame] = {}
    for path in sorted(root.glob("*_recommendations.csv")):
        profile = path.name.replace("_recommendations.csv", "")
        recommendations[profile] = pd.read_csv(path)
    if not recommendations:
        raise ValueError(f"No *_recommendations.csv files found in {root}")
    return recommendations


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate JSON data for the static trading dashboard")
    parser.add_argument("--recommendation_dir", required=True)
    parser.add_argument("--positions", default=None)
    parser.add_argument("--date", required=True)
    parser.add_argument("--model", default="ensemble_plus_lstm")
    parser.add_argument("--capital", type=float, default=1_000_000.0)
    parser.add_argument("--basic", default=None)
    parser.add_argument("--daily", default=None)
    parser.add_argument("--output", default="dashboard/data/dashboard_data.json")
    args = parser.parse_args()

    positions = pd.read_csv(args.positions) if args.positions else None
    stock_reference = None
    if args.basic and args.daily:
        stock_reference = make_stock_reference(pd.read_csv(args.basic), pd.read_csv(args.daily))
    data = build_dashboard_data(
        _read_recommendations(args.recommendation_dir),
        positions=positions,
        signal_date=args.date,
        model_name=args.model,
        capital=args.capital,
        stock_reference=stock_reference,
    )
    export_dashboard_data(data, args.output)


if __name__ == "__main__":
    main()
