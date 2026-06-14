"""Safe simulated-trading order queue helper."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

TRADABLE_ACTIONS = {"买入", "增仓", "卖出", "减仓"}


class TradingWindowAdapter(Protocol):
    def select_side(self, side: str) -> None: ...
    def set_symbol(self, symbol: str) -> None: ...
    def set_price(self, price: float) -> None: ...
    def set_shares(self, shares: int) -> None: ...


@dataclass(frozen=True)
class Order:
    profile: str
    rank: int
    symbol: str
    side: str
    name: str
    price: float
    shares: int
    amount: float

    @property
    def key(self) -> str:
        return f"{self.profile}:{self.rank}:{self.symbol}"


def _symbol(ts_code: str) -> str:
    return str(ts_code).split(".", maxsplit=1)[0]


def _side(action: str) -> str:
    return "买入" if action in {"买入", "增仓"} else "卖出"


def load_orders(dashboard_path: str | Path, profile: str = "composite") -> list[Order]:
    data = json.loads(Path(dashboard_path).read_text(encoding="utf-8"))
    rows = data["profiles"][profile]["rows"]
    orders: list[Order] = []
    for row in rows:
        action = str(row.get("action", ""))
        shares = int(row.get("target_shares") or 0)
        if action not in TRADABLE_ACTIONS or shares <= 0:
            continue
        orders.append(
            Order(
                profile=profile,
                rank=int(row.get("rank") or 0),
                symbol=_symbol(str(row.get("ts_code", ""))),
                side=_side(action),
                name=str(row.get("name", "")),
                price=float(row.get("reference_price") or 0.0),
                shares=shares,
                amount=float(row.get("rounded_amount") or 0.0),
            )
        )
    return orders


def read_progress(progress_path: str | Path) -> dict[str, list[str]]:
    path = Path(progress_path)
    if not path.exists():
        return {"completed": []}
    return json.loads(path.read_text(encoding="utf-8"))


def write_progress(progress_path: str | Path, progress: dict[str, list[str]]) -> None:
    path = Path(progress_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")


def mark_done(progress_path: str | Path, profile: str, rank: int, symbol: str) -> None:
    progress = read_progress(progress_path)
    key = f"{profile}:{rank}:{symbol}"
    if key not in progress["completed"]:
        progress["completed"].append(key)
    write_progress(progress_path, progress)


def next_order(orders: list[Order], progress: dict[str, list[str]]) -> Order | None:
    completed = set(progress.get("completed", []))
    for order in orders:
        if order.key not in completed:
            return order
    return None


def fill_order(adapter: TradingWindowAdapter, order: Order) -> None:
    adapter.select_side(order.side)
    adapter.set_symbol(order.symbol)
    adapter.set_price(order.price)
    adapter.set_shares(order.shares)


def replace_control_text(control: Any, value: str, keyboard: Any | None = None) -> None:
    if keyboard is None:
        from pywinauto import keyboard as keyboard_module

        keyboard = keyboard_module
    control.click_input()
    keyboard.send_keys("^a")
    keyboard.send_keys(value, with_spaces=True)


class ThsWindowAdapter:
    def __init__(self, title_re: str = ".*股票交易系统5\\.0.*") -> None:
        from pywinauto import Desktop

        self.window = Desktop(backend="uia").window(title_re=title_re)
        self.window.set_focus()

    def select_side(self, side: str) -> None:
        label = "买入[F1]" if side == "买入" else "卖出[F2]"
        self.window.child_window(title=label, control_type="TreeItem").select()

    def _edits(self):
        return self.window.descendants(control_type="Edit")

    def set_symbol(self, symbol: str) -> None:
        edits = self._edits()
        replace_control_text(edits[0], symbol)

    def set_price(self, price: float) -> None:
        edits = self._edits()
        replace_control_text(edits[1], f"{price:.2f}")

    def set_shares(self, shares: int) -> None:
        edits = self._edits()
        replace_control_text(edits[2], str(shares))

def _print_order(order: Order) -> None:
    print(f"{order.side} {order.symbol} {order.name} price={order.price:.2f} shares={order.shares} amount={order.amount:.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare safe manual-confirmation orders for 同花顺模拟盘")
    parser.add_argument("command", choices=["list", "next", "mark-done", "fill-next"])
    parser.add_argument("--dashboard", default="dashboard/data/dashboard_data.json")
    parser.add_argument("--profile", default="composite")
    parser.add_argument("--progress", default="dashboard/trading_progress.json")
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--symbol", default=None)
    args = parser.parse_args()

    if args.command == "mark-done":
        if args.rank is None or not args.symbol:
            raise SystemExit("mark-done requires --rank and --symbol")
        mark_done(args.progress, args.profile, args.rank, args.symbol)
        return

    orders = load_orders(args.dashboard, profile=args.profile)
    progress = read_progress(args.progress)
    if args.command == "list":
        completed = set(progress.get("completed", []))
        for order in orders:
            status = "done" if order.key in completed else "pending"
            print(f"[{status}] rank={order.rank} ", end="")
            _print_order(order)
        return

    order = next_order(orders, progress)
    if order is None:
        print("No pending orders.")
        return
    _print_order(order)
    if args.command == "fill-next":
        fill_order(ThsWindowAdapter(), order)
        print("Fields filled. Please review in 同花顺 and click final submit manually if correct.")


if __name__ == "__main__":
    main()
