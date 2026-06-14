"""CLI for safe THS simulated batch trading."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from trading.ths import (
    ThsWebClient,
    execute_orders,
    load_config,
    load_order_plan,
    write_execution_records,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Execute THS simulated trading rebalance orders")
    parser.add_argument("--orders", required=True, help="Path to rebalance orders CSV")
    parser.add_argument("--config", default=".claude/ths_simulated_trading.local.json", help="Local THS config JSON")
    parser.add_argument("--date", required=True, help="Execution date in YYYYMMDD format")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate and log planned orders without submitting")
    mode.add_argument("--execute", action="store_true", help="Submit simulated orders through THS web APIs")
    parser.add_argument("--cash-buffer", type=float, default=1000.0, help="Cash buffer reserved during validation")
    parser.add_argument("--output-dir", default="dashboard", help="Directory for execution logs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    execute = bool(args.execute)
    mode = "execute" if execute else "dry-run"
    orders = load_order_plan(args.orders)
    config = load_config(args.config)
    client = ThsWebClient(config)
    summary = execute_orders(client, orders, execute=execute, cash_buffer=args.cash_buffer)

    output_dir = Path(args.output_dir)
    csv_path = output_dir / f"trading_execution_{args.date}.csv"
    json_path = output_dir / f"trading_execution_{args.date}.json"
    write_execution_records(summary.records, csv_path, json_path)

    print(f"mode={mode}")
    print(f"orders={len(orders)}")
    print(f"submitted={summary.submitted_count}")
    print(f"failed={summary.failed_count}")
    print(f"csv={csv_path}")
    print(f"json={json_path}")
    if not execute:
        print("DRY RUN: no orders were submitted")
    return 1 if summary.failed_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
