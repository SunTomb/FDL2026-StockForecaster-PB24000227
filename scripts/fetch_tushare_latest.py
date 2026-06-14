"""Fetch latest TuShare data without enabling the TuShare MCP server."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TuShareResponse:
    api_name: str
    fields: list[str]
    rows: list[list[Any]]


def load_token(token: str | None, token_file: str | None) -> str:
    if token:
        return token.strip()
    if token_file:
        value = Path(token_file).read_text(encoding="utf-8").strip()
        if value:
            return value
    mcp_path = PROJECT_ROOT / ".mcp.json"
    if not mcp_path.exists():
        raise FileNotFoundError("TuShare token not provided and .mcp.json does not exist")
    config = json.loads(mcp_path.read_text(encoding="utf-8"))
    server = config.get("mcpServers", {}).get("tushareMcp", {})
    url = server.get("url", "")
    match = re.search(r"token=([^/?&#]+)", url)
    if not match:
        raise ValueError("Could not extract TuShare token from .mcp.json")
    return match.group(1)


def call_tushare(token: str, api_name: str, params: dict[str, Any] | None = None, fields: str | None = None) -> TuShareResponse:
    payload: dict[str, Any] = {
        "api_name": api_name,
        "token": token,
        "params": params or {},
    }
    if fields:
        payload["fields"] = fields
    request = urllib.request.Request(
        "https://api.tushare.pro/",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"TuShare HTTP error for {api_name}: {exc.code} {detail[:300]}") from exc
    result = json.loads(body)
    if result.get("code") != 0:
        raise RuntimeError(f"TuShare API error for {api_name}: {result.get('code')} {result.get('msg')}")
    data = result.get("data") or {}
    return TuShareResponse(api_name=api_name, fields=list(data.get("fields") or []), rows=list(data.get("items") or []))


def response_to_frame(response: TuShareResponse) -> pd.DataFrame:
    return pd.DataFrame(response.rows, columns=response.fields)


def write_csv(frame: pd.DataFrame, path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def chunk_codes(codes: list[str], batch_size: int) -> list[str]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [",".join(codes[index : index + batch_size]) for index in range(0, len(codes), batch_size)]


def load_stock_codes(data_dir: Path, limit: int | None = None) -> list[str]:
    basic_path = data_dir / "basic.csv"
    basic = pd.read_csv(basic_path, dtype={"ts_code": str})
    codes = basic["ts_code"].dropna().astype(str).tolist()
    if limit is not None:
        return codes[:limit]
    return codes


def fetch_realtime_snapshot(token: str, codes: list[str], batch_size: int = 200) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    for code_batch in chunk_codes(codes, batch_size):
        try:
            response = call_tushare(token, "rt_min", params={"freq": "1MIN", "ts_code": code_batch})
            frame = response_to_frame(response)
            if not frame.empty:
                frames.append(frame)
        except Exception as exc:
            errors.append(f"{code_batch[:80]}: {exc}")
        time.sleep(0.1)
    if frames:
        realtime = pd.concat(frames, ignore_index=True)
        realtime.insert(0, "source_api", "rt_min")
        return realtime
    raise RuntimeError("Realtime snapshot failed; " + " | ".join(errors[:5]))


def fetch_eod_tables(token: str, trade_date: str) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    endpoint_map = {
        "daily": ("daily", {"trade_date": trade_date}),
        "metric": ("daily_basic", {"trade_date": trade_date}),
        "moneyflow": ("moneyflow", {"trade_date": trade_date}),
        "stock_st": ("namechange", {"start_date": trade_date, "end_date": trade_date}),
    }
    for table, (api_name, params) in endpoint_map.items():
        try:
            tables[table] = response_to_frame(call_tushare(token, api_name, params=params))
        except Exception as exc:
            print(f"WARNING: failed to fetch {table} via {api_name}: {exc}", file=sys.stderr)
            tables[table] = pd.DataFrame()
        time.sleep(0.25)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch latest TuShare data directly via HTTP API")
    parser.add_argument("--date", required=True, help="Trade date in YYYYMMDD format")
    parser.add_argument("--data_dir", default="A股数据")
    parser.add_argument("--mode", choices=["realtime-first", "eod-only"], default="realtime-first")
    parser.add_argument("--token", default=None)
    parser.add_argument("--token_file", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--stock_limit", type=int, default=None, help="Limit stock count for realtime probing")
    parser.add_argument("--batch_size", type=int, default=200, help="Realtime ts_code batch size")
    args = parser.parse_args()

    token = load_token(args.token, args.token_file)
    data_dir = Path(args.data_dir)
    summary: dict[str, Any] = {"date": args.date, "mode": args.mode, "outputs": {}}

    if args.mode == "realtime-first":
        codes = load_stock_codes(data_dir, args.stock_limit)
        realtime = fetch_realtime_snapshot(token, codes, batch_size=args.batch_size)
        realtime.insert(0, "snapshot_date", args.date)
        realtime.insert(1, "fetched_at", pd.Timestamp.now().isoformat(timespec="seconds"))
        realtime_path = data_dir / "realtime" / f"{args.date}_noon.csv"
        summary["realtime_rows"] = int(len(realtime))
        summary["realtime_columns"] = list(realtime.columns)
        summary["stock_codes_requested"] = int(len(codes))
        summary["outputs"]["realtime"] = str(realtime_path)
        if not args.dry_run:
            write_csv(realtime, realtime_path, args.overwrite)

    eod_tables = fetch_eod_tables(token, args.date)
    for table, frame in eod_tables.items():
        summary[f"{table}_rows"] = int(len(frame))
        if frame.empty:
            continue
        output_path = data_dir / table / f"{args.date}.csv"
        summary["outputs"][table] = str(output_path)
        if not args.dry_run:
            write_csv(frame, output_path, args.overwrite)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
